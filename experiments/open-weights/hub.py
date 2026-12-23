"""Read small pieces of published model files from Hugging Face without downloading them whole."""
import json, os, struct, urllib.request, time
import numpy as np
CACHE = os.environ.get("HUB_CACHE", "/tmp/hubcache"); os.makedirs(CACHE, exist_ok=True)
BYTES = [0]
def get(repo, path, a=None, b=None, rev="main"):
    key = f"{repo}/{path}@{rev}:{a}-{b}".replace("/", "_"); f = os.path.join(CACHE, key)
    if os.path.exists(f): return open(f, "rb").read()
    h = {"User-Agent": "weight-reader"}
    if a is not None: h["Range"] = f"bytes={a}-{b-1}"
    for t in range(6):
        try:
            d = urllib.request.urlopen(urllib.request.Request(f"https://huggingface.co/{repo}/resolve/{rev}/{path}", headers=h), timeout=180).read()
            if a is not None and len(d) != b - a: raise IOError(f"short read {len(d)} of {b-a}")
            break
        except Exception as e:
            if t == 5: raise
            time.sleep(5 * (t + 1))
    BYTES[0] += len(d); open(f, "wb").write(d); return d

class Safe:
    """A safetensors model, one file or many."""
    def __init__(s, repo):
        s.repo, s.h = repo, {}
        try: s.map = json.loads(get(repo, "model.safetensors.index.json"))["weight_map"]
        except Exception:
            s.map = {k: "model.safetensors" for k in s.head("model.safetensors")[0]}
    def head(s, f):
        if f not in s.h:
            n = struct.unpack("<Q", get(s.repo, f, 0, 8))[0]
            j = json.loads(get(s.repo, f, 8, 8 + n)); j.pop("__metadata__", None); s.h[f] = (j, 8 + n)
        return s.h[f]
    def info(s, name): return s.head(s.map[name])[0][name]
    def rows(s, name, r0=0, r1=None):
        j, base = s.head(s.map[name]); t = j[name]; a, b = t["data_offsets"]; sh = t["shape"]
        n = sh[0] if sh else 1; r1 = n if r1 is None else min(r1, n); w = (b - a) // n
        raw = get(s.repo, s.map[name], base + a + r0 * w, base + a + r1 * w); d = t["dtype"]
        if d == "BF16": x = (np.frombuffer(raw, "<u2").astype("<u4") << 16).view("<f4")
        else: x = np.frombuffer(raw, {"F16": "<f2", "F32": "<f4", "U8": "u1", "I8": "i1", "I32": "<i4", "I64": "<i8"}[d])
        return x.reshape([r1 - r0] + sh[1:])

class Gguf:
    """Header and raw rows of a GGUF file."""
    T = {0:"<u1",1:"<i1",2:"<u2",3:"<i2",4:"<u4",5:"<i4",6:"<f4",7:"<u1",10:"<u8",11:"<i8",12:"<f8"}
    BLK = {0:(1,4), 1:(1,2), 30:(1,2), 42:(64,18), 8:(32,34)}
    def __init__(s, repo, f, head=48_000_000):
        s.repo, s.f = repo, f; s.b = get(repo, f, 0, head); s.p = 4
        s.u("<u4"); nt, nk = s.u("<u8"), s.u("<u8"); s.kv = {}
        for _ in range(nk): k = s.st(); s.kv[k] = s.val(s.u("<u4"))
        s.t = {}
        for _ in range(nt):
            k = s.st(); nd = s.u("<u4"); dims = [s.u("<u8") for _ in range(nd)]; ty = s.u("<u4"); s.t[k] = (dims, ty, s.u("<u8"))
        al = s.kv.get("general.alignment", 32); s.base = (s.p + al - 1) // al * al
    def u(s, d):
        n = np.dtype(d).itemsize; x = np.frombuffer(s.b, d, 1, s.p)[0]; s.p += n; return x.item()
    def st(s): n = s.u("<u8"); x = s.b[s.p:s.p+n].decode("utf8", "replace"); s.p += n; return x
    def val(s, t):
        if t == 8: return s.st()
        if t == 9:
            et, n = s.u("<u4"), s.u("<u8")
            if et == 8: return [s.st() for _ in range(n)]
            x = np.frombuffer(s.b, s.T[et], n, s.p); s.p += x.nbytes; return x
        return s.u(s.T[t])
    def raw(s, name, r0, r1):
        dims, ty, off = s.t[name]; bn, bs = s.BLK[ty]; w = dims[0] // bn * bs
        return np.frombuffer(get(s.repo, s.f, s.base + off + r0 * w, s.base + off + r1 * w), "u1").reshape(r1 - r0, w)
    def q2_0(s, name, r0, r1):
        """returns values in -1..2 and the scale of each block of 64"""
        x = s.raw(name, r0, r1).reshape(r1 - r0, -1, 18)
        d = x[:, :, :2].copy().view("<f2")[:, :, 0].astype("f4"); q = x[:, :, 2:]
        v = np.stack([(q >> (2 * i)) & 3 for i in range(4)], -1).reshape(r1 - r0, -1).astype("i1") - 1
        return v, d

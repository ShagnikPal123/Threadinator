"""Shared pieces: read a GGUF, run it in PyTorch, collect input statistics, quantize in llama.cpp's own formats, patch a GGUF.
Environment: LLAMA_LIB = folder with libggml-base.so, REFINE = librefine.so (see README.md)."""
import ctypes, os, subprocess, numpy as np, torch, torch.nn.functional as F, gguf
from gguf import GGMLQuantizationType as T
torch.set_grad_enabled(False)
PARTS = ["attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down"]
SITE = dict(attn_q="attn_in", attn_k="attn_in", attn_v="attn_in", attn_output="attn_out", ffn_gate="ffn_in", ffn_up="ffn_in", ffn_down="ffn_mid")
FP = ctypes.POINTER(ctypes.c_float)
G = ctypes.CDLL(os.environ["LLAMA_LIB"] + "/libggml-base.so")
G.ggml_quantize_chunk.restype = ctypes.c_size_t
G.ggml_quantize_chunk.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p]
R = ctypes.CDLL(os.environ["REFINE"]); R.refine.restype = ctypes.c_double
R.refine.argtypes = [ctypes.c_int] * 4 + [ctypes.c_void_p] * 4 + [ctypes.c_int] * 2
R.set_grid.argtypes = [ctypes.c_int] * 3 + [ctypes.c_float, ctypes.c_void_p]
from concurrent.futures import ThreadPoolExecutor
POOL = ThreadPoolExecutor(os.cpu_count())
bpw = lambda t: 8 * gguf.GGML_QUANT_SIZES[t][1] / gguf.GGML_QUANT_SIZES[t][0]
rowbytes = lambda t, n: n // gguf.GGML_QUANT_SIZES[t][0] * gguf.GGML_QUANT_SIZES[t][1]
deq = lambda b, t: torch.from_numpy(gguf.dequantize(b, t).copy())

def ggml_quant(w, t, imp=None):
    """llama.cpp's own quantizer, rows of w spread over threads. imp = importance per column (what an imatrix holds)."""
    w = w.contiguous().numpy(); m, n = w.shape; rb = rowbytes(t, n); out = np.empty((m, rb), np.uint8); p = imp.float().contiguous().numpy() if imp is not None else None
    G.ggml_quantize_init(int(t))
    def job(a, b): G.ggml_quantize_chunk(int(t), w[a:b].ctypes.data, out[a:b].ctypes.data, 0, b - a, n, p.ctypes.data if p is not None else None)
    c = np.linspace(0, m, 33).astype(int); list(POOL.map(lambda i: job(c[i], c[i + 1]), range(32))); return out

def init_grids():
    """Read the two code tables by decoding hand-made blocks, so they always match the library."""
    for k, (t, half, ds) in enumerate([(T.IQ3_XXS, 4, .5), (T.IQ2_XXS, 8, .25)]):
        g = np.zeros((256, half), np.float32)
        for i in range(256):
            b = np.zeros(rowbytes(t, 256), np.uint8); b[:2] = np.frombuffer(np.float16(1).tobytes(), np.uint8); b[2] = i
            g[i] = gguf.dequantize(b[None], t)[0, :half] / (0.5 * ds)
        assert np.allclose(g, g.round()) and g.min() > 0; R.set_grid(k, half, 256, ds, g.ctypes.data)
init_grids()

def upper(H):                                                        # inv(H) = U'U
    return torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(H.double())), upper=True).float()
def damped(H, d=0.01): return H + torch.eye(len(H)) * (d * H.diag().mean() + 1e-12)

def quant(w, t, H, method, sweeps=3):
    """plain | imatrix | feedback (error feedback between 256-wide blocks) | vec (feedback inside blocks too) | sweep (vec + clean-up sweeps)"""
    if method == "plain": return ggml_quant(w, t)
    imp = H.diag()
    if method == "imatrix": return ggml_quant(w, t, imp)
    H = damped(H); U = upper(H); k = {T.IQ3_XXS: 0, T.IQ2_XXS: 1}.get(t); m, n = w.shape; v = w.clone(); out = []
    for c in range(0, n, 256):                                       # the scales of each block are chosen on the already corrected weights
        e = c + 256; b = ggml_quant(v[:, c:e], t, imp[c:e]); u = U[c:e, c:e].contiguous()
        if method != "feedback" and k is not None:
            b = np.ascontiguousarray(b); x = v[:, c:e].contiguous(); I = torch.eye(256)
            R.refine(k, 0, m, 256, x.numpy().ctypes.data, I.numpy().ctypes.data, u.numpy().ctypes.data, b.ctypes.data, 0, 0)
        E = v[:, c:e] - deq(b, t); out.append(b)
        if e < n: v[:, e:] -= torch.linalg.solve_triangular(u, E, upper=True, left=False) @ U[c:e, e:]
    b = np.ascontiguousarray(np.concatenate(out, 1))
    if method == "sweep" and k is not None: b = sweep(w, t, H, b, sweeps)
    return b
def sweep(w, t, H, b, sweeps=3, iters=2):
    b = np.ascontiguousarray(b).copy(); w = w.contiguous(); H = H.contiguous()
    R.refine({T.IQ3_XXS: 0, T.IQ2_XXS: 1}[t], 1, *w.shape, w.numpy().ctypes.data, H.numpy().ctypes.data, None, b.ctypes.data, sweeps, iters); return b
def err(w, q, H): e = w - q; return float(((e @ H) * e).sum() / ((w @ H) * w).sum())

class Model:
    def __init__(s, path):
        r = gguf.GGUFReader(path); f = lambda k: r.fields[f"{s.arch}.{k}"].contents(); s.arch = r.fields["general.architecture"].contents(); s.path = path
        s.L, s.h, s.kv, s.dim = f("block_count"), f("attention.head_count"), f("attention.head_count_kv"), f("embedding_length")
        s.d = f("attention.key_length") if f"{s.arch}.attention.key_length" in r.fields else s.dim // s.h
        s.eps = f("attention.layer_norm_rms_epsilon"); base = f("rope.freq_base"); s.neox = s.arch != "llama"
        s.w = {t.name.removesuffix(".weight"): (deq(t.data, t.tensor_type).bfloat16() if len(t.shape) > 1 else deq(t.data, t.tensor_type).float()) for t in r.tensors}
        a = torch.outer(torch.arange(8192).double(), base ** (-torch.arange(0, s.d, 2).double() / s.d)); s.cos, s.sin = a.cos().float(), a.sin().float()
    def norm(s, x, k, w): return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + s.eps) * w[k]
    def rope(s, x):
        c, i = s.cos[:x.shape[-2]], s.sin[:x.shape[-2]]
        if s.neox: a, b = x.chunk(2, -1); return torch.cat([a * c - b * i, b * c + a * i], -1)
        a, b = x[..., ::2], x[..., 1::2]; return torch.stack([a * c - b * i, b * c + a * i], -1).flatten(-2)
    def block(s, i, x, w, tap=None):
        p = f"blk.{i}."; B, S, _ = x.shape; tap = tap or (lambda *_: None)
        y = s.norm(x, p + "attn_norm", w); tap("attn_in", y)
        q, k, v = (F.linear(y, w[p + n]).view(B, S, -1, s.d) for n in ("attn_q", "attn_k", "attn_v"))
        if p + "attn_q_norm" in w: q, k = s.norm(q, p + "attn_q_norm", w), s.norm(k, p + "attn_k_norm", w)
        q, k, v = s.rope(q.transpose(1, 2)), s.rope(k.transpose(1, 2)), v.transpose(1, 2); r = s.h // s.kv
        y = F.scaled_dot_product_attention(q, k.repeat_interleave(r, 1), v.repeat_interleave(r, 1), is_causal=True).transpose(1, 2).reshape(B, S, -1)
        tap("attn_out", y); x = x + F.linear(y, w[p + "attn_output"]); y = s.norm(x, p + "ffn_norm", w); tap("ffn_in", y)
        y = F.silu(F.linear(y, w[p + "ffn_gate"])) * F.linear(y, w[p + "ffn_up"]); tap("ffn_mid", y); return x + F.linear(y, w[p + "ffn_down"])
    def logits(s, ids, w=None):
        w = w or s.w; x = s.w["token_embd"][ids]
        for i in range(s.L): x = s.block(i, x, w)
        return F.linear(s.norm(x, "output_norm", w), w.get("output", w["token_embd"]))
    def stats(s, i, x, w, bs=8, cap=0):
        """Input second moments of layer i for inputs x, plus the layer's outputs. cap: no word may weigh more than cap x the median word
        (in Qwen3's early layers the first word of a text otherwise holds 99.9% of the energy, so everything is tuned for that one word)."""
        H, out = {}, []
        def tap(n, y):
            z = y.flatten(0, 1)
            if cap: e = z.pow(2).sum(-1, keepdim=True); z = z * (cap * e.median() / e).clamp_max(1).sqrt()
            H[n] = H.get(n, 0) + z.T @ z
        for b in x.split(bs): out.append(s.block(i, b, w, tap))
        return {k: v / x[..., 0].numel() for k, v in H.items()}, torch.cat(out)

def tokens(gguf_path, txt):
    c = txt + "." + os.path.basename(gguf_path) + ".npy"
    if not os.path.exists(c):
        o = subprocess.run([os.environ["LLAMA_LIB"] + "/llama-tokenize", "-m", gguf_path, "-f", txt, "--ids", "--no-bos", "--no-parse-special", "--log-disable"], capture_output=True, text=True).stdout
        np.save(c, np.array(eval(o[o.index("["):o.rindex("]") + 1]), np.int64))
    return torch.from_numpy(np.load(c))
def calib(path, tdir, n=128, t=512, mix=("cal_prose", "cal_code"), seed=1):
    s = [tokens(path, f"{tdir}/{m}.txt") for m in mix]; g = torch.Generator().manual_seed(seed)
    return torch.stack([a[(o := int(torch.randint(len(a) - t, (1,), generator=g))):o + t] for k in range(n) for a in [s[k % len(s)]]])

def patch(template, out, new):
    """Copy a GGUF that already has the wanted types and overwrite tensor bytes in place: same format, same size."""
    subprocess.run(["cp", template, out], check=True); r = gguf.GGUFReader(out, "r+"); left = dict(new)
    for t in r.tensors:
        if t.name in left: b = left.pop(t.name); assert b.nbytes == t.data.nbytes, (t.name, b.shape, t.data.shape); t.data[...] = np.frombuffer(b.tobytes(), t.data.dtype).reshape(t.data.shape)
    assert not left, list(left)[:3]; r.data.flush()

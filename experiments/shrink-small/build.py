"""Build a GGUF. usage: python build.py MODEL.gguf HESS_DIR CACHE_DIR OUT.gguf METHOD PLAN
METHOD: plain imatrix feedback vec sweep, or best = sweep for IQ2_XXS tensors and feedback for the rest.  PLAN: a type for everything, then exceptions, last match wins:
  IQ2_XXS            IQ2_XXS,attn_v=IQ3_XXS            BF16,ffn_down=IQ2_XXS            @plan.json  ({"blk.0.attn_q": "IQ3_XXS", ...})
Finished tensors are cached, so plans that share tensors are quick. OUT may be - to only fill the cache."""
import json, sys, time; from lab import *

def write(src, out, new):
    r = gguf.GGUFReader(src); w = gguf.GGUFWriter(out, r.fields["general.architecture"].contents())
    for f in r.fields.values():
        if f.name.startswith("GGUF.") or f.name in ("general.architecture", "general.file_type"): continue
        w.add_key_value(f.name, f.contents(), f.types[0], f.types[-1] if f.types[0] == gguf.GGUFValueType.ARRAY else None)
    for t in r.tensors:
        n = t.name.removesuffix(".weight")
        if n in new: b, ty = new[n]; w.add_tensor(t.name, b, raw_dtype=ty)
        else: w.add_tensor(t.name, np.array(t.data), raw_dtype=t.tensor_type)
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()

def plan_of(M, spec):
    names = [f"blk.{i}.{p}" for i in range(M.L) for p in PARTS]
    if spec.startswith("@"): p = json.load(open(spec[1:])); return {n: T[p[n]] for n in names} | ({"token_embd": T[p["token_embd"]]} if "token_embd" in p else {})
    base, *ex = spec.split(","); d = {n: T[base] for n in names}
    for e in ex:
        k, t = e.split("=")
        for n in names:
            if n.endswith("." + k) or n.startswith(k + ".") or n == k: d[n] = T[t]
    return d

def tensor(M, hd, cache, n, t, method, H={}):
    if method == "best": method = "sweep" if t == T.IQ2_XXS else "feedback"
    f = f"{cache}/{method}.{t.name}.{n}.npy"
    if os.path.exists(f): return np.load(f)
    i, p = n.split(".")[1:]
    if H.get("i") != (hd, i): H.clear(); H.update(torch.load(f"{hd}/{i}.pt")); H["i"] = (hd, i)
    h = H[SITE[p]]
    if method == "sweep" and t in (T.IQ2_XXS, T.IQ3_XXS): b = sweep(M.w[n], t, damped(h), tensor(M, hd, cache, n, t, "vec"))
    else: b = quant(M.w[n], t, h, method)
    np.save(f, b); return b

def table(M, hd, cache, t, method):
    """The word table is also the output layer, so with error feedback it is rounded against what the last layer sends it (hess.py saves that)."""
    f = f"{cache}/{method}.{t.name}.token_embd.npy"
    if os.path.exists(f): return np.load(f)
    if method in ("plain", "imatrix") or t == T.Q8_0: b = ggml_quant(M.w["token_embd"], t)
    else: H = torch.load(f"{hd}/out.pt")["h"]; b = quant(M.w["token_embd"], t, H / H.trace() + torch.eye(len(H)) / len(H) * 0.05, "feedback")
    np.save(f, b); return b

def bits(M, plan): c = sum(M.w[n].numel() for n in plan); return sum(M.w[n].numel() * bpw(t) for n, t in plan.items()) / c

if __name__ == "__main__":
    src, hd, cache, out, method, spec = sys.argv[1:]; os.makedirs(cache, exist_ok=True); M = Model(src); t0 = time.time(); plan = plan_of(M, spec); new = {}
    for n, t in plan.items():
        if t in (T.BF16, T.F16): continue
        b = (tensor if n != "token_embd" else table)(M, hd, cache, *((n,) if n != "token_embd" else ()), t, method)
        if out != "-": new[n] = (b, t)
        if time.time() - t0 > 560: print("time slice over at", n, "- run again to continue"); sys.exit(3)
    if out != "-":
        if "token_embd" not in new: new["token_embd"] = (ggml_quant(M.w["token_embd"], T.Q8_0), T.Q8_0)
        write(src, out, new)
    print(f"{out} {method} {spec}: {bits(M, plan):.4f} bits per weight in the planned tensors, {time.time() - t0:.0f}s")

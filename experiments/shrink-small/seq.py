"""Layer-by-layer build: each layer is rounded on the inputs it will really get, coming out of the already shrunk layers.
usage: python seq.py MODEL.gguf TEXT_DIR OUT.gguf METHOD PLAN ALPHA [n] [mix]
ALPHA 0 = keep the original weights as the target (plain sequential GPTQ).
ALPHA > 0 = also move the target so the layer repairs drift from earlier layers (idea of GPTAQ, arXiv 2504.02692): W x is matched from the drifted input."""
import sys, time; from lab import *; from build import plan_of, write, bits
src, tdir, out, method, spec, alpha = sys.argv[1:7]; alpha = float(alpha); n = int(sys.argv[7]) if len(sys.argv) > 7 else 128
mix = (sys.argv[8] if len(sys.argv) > 8 else "cal_prose,cal_code").split(",")
M = Model(src); plan = plan_of(M, spec);  x = M.w["token_embd"][calib(src, tdir, n, mix=mix)]; y = x.clone(); w = dict(M.w); new = {}; t0 = time.time()
def second(i, sites, keep=None):
    """Second moments of the drifted inputs and cross moments with the original ones: every word capped at 4x the median, plus the plain sum (README, "first word").
    The plain sum equals the capped one plus the few words above the cap, so it costs almost nothing extra."""
    A, B, CA, CB = {}, {}, {}, {}
    for a, b in zip(x.split(8), y.split(8)):
        o = {}
        if alpha: r = M.block(i, a, M.w, lambda k, v: o.__setitem__(k, v) if k in sites else None); keep is not None and keep.append(r)
        def tap(k, v):
            if k not in sites: return
            z = v.flatten(0, 1); e = z.pow(2).sum(-1, keepdim=True); c = (4 * e.median() / e).clamp_max(1); big = (c < 1)[:, 0]; zc = z * c; zb = z[big] * (1 - c[big])
            A[k] = A.get(k, 0) + zc.T @ z; B[k] = B.get(k, 0) + zb.T @ z[big]
            if alpha: q = o[k].flatten(0, 1); CA[k] = CA.get(k, 0) + zc.T @ q; CB[k] = CB.get(k, 0) + zb.T @ q[big]
        M.block(i, b, w, tap)
    r = {}
    for k in sites:
        raw = A[k] + B[k]; p, q = 1 / raw.trace(), 1 / A[k].trace(); r[k] = (raw * p + A[k] * q, (CA[k] + CB[k]) * p + CA[k] * q if alpha else None)
    return r
for i in range(M.L):
    keep = []
    for parts in (PARTS[:4], PARTS[4:]):
        parts = [p for p in parts if plan[f"blk.{i}.{p}"] not in (T.BF16, T.F16)]
        if not parts: continue
        keep = []; S = second(i, {SITE[p] for p in parts}, keep)
        for p in parts:
            k = f"blk.{i}.{p}"; H, C = S[SITE[p]]; W0 = M.w[k]; W = W0
            if alpha: L = torch.linalg.cholesky(damped(H)); W = W0 + alpha * torch.cholesky_solve((C - H) @ W0.T, L).T
            b = quant(W, plan[k], H, method if method != 'best' else ('sweep' if plan[k] == T.IQ2_XXS else 'feedback')); new[k] = (b, plan[k]); w[k] = deq(b, plan[k])
    x = (torch.cat(keep) if keep else torch.cat([M.block(i, b, M.w) for b in x.split(8)])) if alpha else x; y = torch.cat([M.block(i, b, w) for b in y.split(8)])
    d = float((x - y).pow(2).flatten(0, 1).sum(-1).median() / x.pow(2).flatten(0, 1).sum(-1).median()) if alpha else 0
    print(i, f"{time.time() - t0:.0f}s", f"median drift {d:.4f}" if alpha else "", flush=True)
from build import table
tt = plan.pop("token_embd", T.Q8_0); h = M.norm(y, "output_norm", M.w).flatten(0, 1); hd = out + ".tmp"; os.makedirs(hd, exist_ok=True); torch.save({"h": h.T @ h / len(h)}, hd + "/out.pt"); new["token_embd"] = (table(M, hd, hd, tt, method), tt); __import__("shutil").rmtree(hd); write(src, out, new); print(out, method, spec, f"{bits(M, plan):.4f} bits, alpha {alpha}, {time.time() - t0:.0f}s")

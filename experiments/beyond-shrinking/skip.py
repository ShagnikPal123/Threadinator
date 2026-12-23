"""Test 1: read only the columns of each weight table that the current words need (activation skipping), alone and with a drafter's block of k words.
A column can be skipped only if NONE of the k words in the pass needs it. Compare with plain shrinking at the same number of bits read per weight.
usage: skip.py prep MODEL TEXT CACHE | run MODEL TEXTDIR CACHE OUT.jsonl base:f:k ...      (base = orig, Q8_0, Q4_K, Q3_K, IQ3_XXS, Q2_K, IQ2_XXS; f = share read, 1 = everything)"""
import sys, os, json, time, numpy as np, torch, torch.nn.functional as F
from lab import *
NAMES = ["news", "rust", "hamlet"]; N, S = int(os.environ.get("N", 12)), 512

class Skip(Model):
    """k words share one pass. lam: one threshold for the whole model. A column j of table W stays if x_j^2 |W_j|^2 / (E|Wx|^2 * rows) >= lam, for any word of the block."""
    lam = None; k = 1; rec = None; en = None
    def prep(s, w, scale):
        s.cn = {p: w[p].float().pow(2).sum(0) / (scale[p] * w[p].shape[0]) for p in scale}
    def lin(s, x, p, w):
        y = lambda x: F.linear(x.bfloat16(), w[p]).float()               # 16-bit arithmetic for speed; its own error is the orig:1:1 row
        if s.en is not None: o = y(x); s.en[p] = o[:, S // 2:].pow(2).sum(-1).mean().item(); return o
        if s.lam is None and s.rec is None: return y(x)
        a, x = x[:, :S // 2], x[:, S // 2:]                             # first half = the prompt, read with everything on; second half = words being written
        z = x.pow(2) * s.cn[p]; B, L, n = z.shape; k = s.k
        zb = z.view(B, -1, k, n).amax(2)
        if s.rec is not None: s.rec.append((p, zb[:, ::4 if k == 1 else 1].flatten().clone())); return y(torch.cat([a, x], 1))
        m = zb >= (s.lam[p] if isinstance(s.lam, dict) else s.lam); s.read[p] = s.read.get(p, 0) + m.float().mean().item(); return y(torch.cat([a, x * m.repeat_interleave(k, 1)], 1))
    def block(s, i, x, w, tap=None):
        p = f"blk.{i}."; B, L, _ = x.shape; y = s.norm(x, p + "attn_norm", w)
        q, k, v = (s.lin(y, p + n, w).view(B, L, -1, s.d) for n in ("attn_q", "attn_k", "attn_v"))
        if p + "attn_q_norm" in w: q, k = s.norm(q, p + "attn_q_norm", w), s.norm(k, p + "attn_k_norm", w)
        q, k, v = s.rope(q.transpose(1, 2)), s.rope(k.transpose(1, 2)), v.transpose(1, 2); r = s.h // s.kv
        y = F.scaled_dot_product_attention(q, k.repeat_interleave(r, 1), v.repeat_interleave(r, 1), is_causal=True).transpose(1, 2).reshape(B, L, -1)
        x = x + s.lin(y, p + "attn_output", w); y = s.norm(x, p + "ffn_norm", w)
        return x + s.lin(F.silu(s.lin(y, p + "ffn_gate", w)) * s.lin(y, p + "ffn_up", w), p + "ffn_down", w)
    def hidden(s, ids, w):
        x = s.w["token_embd"][ids]
        for i in range(s.L): x = s.block(i, x, w)
        return s.norm(x, "output_norm", w)

def layers(M): return [f"blk.{i}.{p}" for i in range(M.L) for p in PARTS]
def weights(M, base, C):
    if base == "orig": return {k: v.bfloat16() if v.dim() == 2 else v for k, v in M.w.items()}
    if base == "MIX":                                                  # the shrinking experiment's best mixed-bits file, its layers only (word table left whole, as for every row here)
        o = {t.name.removesuffix(".weight"): t for t in gguf.GGUFReader(os.environ["MIXFILE"]).tensors}; M.mixbits = 8 * sum(o[p].data.nbytes for p in layers(M)) / sum(M.w[p].numel() for p in layers(M))
        return {**M.w, **{p: deq(o[p].data, o[p].tensor_type).bfloat16() for p in layers(M)}}
    f = f"{C}/{base}.pt"
    if not os.path.exists(f):
        H, t, o = torch.load(f"{C}/H.pt", mmap=True), getattr(T, base), {}
        for p in layers(M): i, n = p.rsplit(".", 1); o[p] = deq(quant(M.w[p], t, H[f"{i}.{SITE[n]}"].float(), "feedback"), t).bfloat16()
        torch.save(o, f)
    return {**M.w, **{k: v.bfloat16() for k, v in torch.load(f).items()}}

if __name__ == "__main__":
    mode, path, D, C, *a = sys.argv[1:]; os.makedirs(C, exist_ok=True); M = (Model if mode == "prep" else Skip)(path); P = layers(M)
    if mode == "prep":
        ids = calib(path, D, 48); x = M.w["token_embd"][ids]; H = {}; E = {}
        for i in range(M.L):
            h, x2 = Model.stats(M, i, x, M.w); x = x2
            for k, v in h.items(): H[f"blk.{i}.{k}"] = v
            for n in PARTS: w = M.w[f"blk.{i}.{n}"]; E[f"blk.{i}.{n}"] = float(((w @ h[SITE[n]]) * w).sum())
        torch.save(H, f"{C}/H.pt"); torch.save(E, f"{C}/E.pt"); sys.exit()
    out, *cfg = a; tag = os.path.basename(os.path.normpath(D)); head = M.w.get("output", M.w["token_embd"])
    text = {n: tokens(path, f"{D}/test_{n}.txt")[:N * S].view(N, S) for n in NAMES}; cal = calib(path, os.path.dirname(os.path.normpath(D)) + "/text", 4, seed=9)
    M.en = {}; M.hidden(cal, weights(M, "orig", C)); E, M.en = M.en, None; ref = {}
    for n in NAMES:
        f = f"{C}/ref-{tag}-{n}-{N}.pt"
        if not os.path.exists(f): 
            w0 = {k: v.bfloat16() if v.dim() == 2 else v for k, v in M.w.items()}; torch.save(M.hidden(text[n], w0)[:, S // 2:-1].clone(), f)
        ref[n] = torch.load(f)
    size = {p: M.w[p].numel() for p in P}; tot = sum(size.values())
    for c in cfg:
        t0 = time.time(); base, f, k, *u = c.split(":"); f, k = float(f), int(k); w = weights(M, base, C); M.k = k; M.lam = None; M.prep(w, E)
        if f < 1:                                                       # threshold found on calibration text only; two rounds, since skipping changes what later layers see
            M.rec = []; M.hidden(cal, w); r, M.rec = M.rec, None
            if not u:
                v = torch.cat([x for _, x in r]); q = torch.cat([torch.full((len(x),), size[p] / len(x)) for p, x in r]); o = v.argsort(); cs = q[o].cumsum(0) / q.sum(); M.lam = v[o[int((cs < 1 - f).sum())]].item()
            if u: M.lam = {p: torch.quantile(x[torch.randperm(len(x))[:200000]], 1 - f).item() if u[0] == "u" or "ffn" in p else -1. for p, x in r}      # u = same share in every table, F = only the feed-forward tables, the rest is read whole
            on = [p for p in P if not u or u[0] == 'u' or 'ffn' in p]
            for _ in range(3): M.read = {}; M.hidden(cal, w); got = sum(M.read[p] * size[p] for p in on) / sum(size[p] for p in on); M.lam = {p: l * (got / f) ** 3 for p, l in M.lam.items()} if u else M.lam * (got / f) ** 3
        res = dict(base=base, f=f, k=k, bits=16 if base == "orig" else M.mixbits if base == "MIX" else bpw(getattr(T, base)), texts=tag); keep = {}
        for n in NAMES:
            M.read = {}; h = M.hidden(text[n], w)[:, S // 2:-1]; kl = []; top = []
            for b in range(N):
                A, B = F.linear(ref[n][b], head).log_softmax(-1), F.linear(h[b], head).log_softmax(-1); kl.append((A.exp() * (A - B)).sum(-1)); top.append(A.argmax(-1) == B.argmax(-1))
                tb = B.topk(2).values; keep.setdefault(n, []).append(torch.stack([kl[-1], top[-1].float(), tb[:, 0] - tb[:, 1], A.topk(2).values @ torch.tensor([1., -1.])]))
            res[n] = dict(kl=torch.stack(kl).mean().item(), top=torch.stack(top).float().mean().item(), read=sum(M.read[p] * size[p] for p in P) / tot if f < 1 else 1.)
            if f < 1: res[n]["parts"] = {q: sum(M.read[p] * size[p] for p in P if p.endswith(q)) / sum(size[p] for p in P if p.endswith(q)) for q in PARTS}
        res["kl"] = sum(res[n]["kl"] for n in NAMES) / 3; res["top"] = sum(res[n]["top"] for n in NAMES) / 3; res["read"] = sum(res[n]["read"] for n in NAMES) / 3; res["bits_read"] = res["bits"] * res["read"]; res["sec"] = time.time() - t0
        torch.save({n: torch.stack(v) for n, v in keep.items()}, f"{C}/tok-{tag}-{c.replace(':', '_')}.pt"); open(out, "a").write(json.dumps(res) + "\n")
        print(c, {n: (round(res[n]["kl"], 4), round(res[n]["top"], 3), round(res[n]["read"], 3)) for n in NAMES}, f"KL {res['kl']:.4f} top {res['top']:.3f} bits read {res['bits_read']:.2f}  {res['sec']:.0f}s", flush=True)

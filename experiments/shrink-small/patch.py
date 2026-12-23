"""Add a small low-rank patch to the worst parts of a planned file, to compare with spending the same bytes on more bits.
The patch is the best possible one for the layer's output error: SVD of (W-Q) H^(1/2), factors rounded to 8 bits. It is merged into 16-bit weights
here, so this scores quality only: the real file would carry the patch beside it (llama.cpp --lora). usage: python patch.py MODEL HESS CACHE METHOD plan.json OUT_PREFIX RANK [RANK ...]"""
import sys; from lab import *; from build import plan_of, tensor, write
src, hd, cache, method, spec, pre, *ranks = sys.argv[1:]; M = Model(src); plan = plan_of(M, "@" + spec); tgt = ["ffn_gate", "ffn_up"]; q8 = lambda a: deq(ggml_quant(a.contiguous(), T.Q8_0), T.Q8_0)
pad = lambda a: F.pad(a, (0, -a.shape[1] % 32)); base = {n: deq(tensor(M, hd, cache, n, t, method), t) for n, t in plan.items()}; fac = {}; share = {int(r): [] for r in ranks}
for i in range(M.L):
    H = damped(torch.load(f"{hd}/{i}.pt")["ffn_in"]); e, V = torch.linalg.eigh(H.double()); S = ((V * e.clamp_min(0).sqrt()) @ V.T).float(); Si = ((V / e.sqrt()) @ V.T).float()
    for p in tgt:
        n = f"blk.{i}.{p}"; U, s, Vt = torch.linalg.svd((M.w[n] - base[n]) @ S, full_matrices=False); fac[n] = (U, s, Vt @ Si)
        for r in share: share[r].append(float(s[:r].pow(2).sum() / s.pow(2).sum()))
for r in map(int, ranks):
    new, by = {"token_embd": (ggml_quant(M.w["token_embd"], T.Q8_0), T.Q8_0)}, 0
    for n, t in plan.items():
        if n in fac: U, s, B = fac[n]; a, b = q8((U[:, :r] * s[:r].sqrt()).T), q8(B[:r] * s[:r, None].sqrt()); w = base[n] + a.T @ b; by += r * sum(w.shape) * 34 / 32; new[n] = (gguf.quantize(w.numpy(), T.BF16), T.BF16)
        else: new[n] = (tensor(M, hd, cache, n, t, method), t)
    write(src, f"{pre}-r{r}.gguf", new); tot = sum(M.w[n].numel() for n in plan)
    print(f"rank {r}: patch {by/1e6:.2f} MB = {8*by/tot:.4f} bits per weight; removes {100*np.mean(share[r]):.1f}% of the local output error of {tgt}", flush=True)

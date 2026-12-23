"""SmolLM2-360M: same rounding methods, SIMULATED size. Its layers are 960 wide and llama.cpp's IQ formats need multiples of 256,
so rows are padded with zeros for rounding and the rounded weights are stored back at 16 bits. Bits are counted without the padding.
usage: python smol.py MODEL.gguf HESS_DIR OUT_PREFIX TYPE METHOD [METHOD ...]"""
import sys, time; from lab import *; from build import write
src, hd, pre, ty, *methods = sys.argv[1:]; t = T[ty]; M = Model(src); t0 = time.time(); new = {m: {} for m in methods}
for i in range(M.L):
    S = torch.load(f"{hd}/{i}.pt")
    for p in PARTS:
        n = f"blk.{i}.{p}"; w, H = M.w[n], S[SITE[p]]; k = -w.shape[1] % 256; wp = F.pad(w, (0, k)); Hp = F.pad(H, (0, k, 0, k))
        if k: Hp += torch.diag(F.pad(torch.zeros(w.shape[1]), (0, k), value=float(H.diag().mean()) * 1e-3))
        for m in methods: new[m][n] = (gguf.quantize(deq(quant(wp, t, Hp, m), t)[:, :w.shape[1]].contiguous().numpy(), T.BF16), T.BF16)
for m in methods: write(src, f"{pre}-{m}.gguf", new[m] | {"token_embd": (ggml_quant(M.w["token_embd"], T.Q8_0), T.Q8_0)})
print(ty, methods, f"{bpw(t):.4f} bits (counted), {time.time() - t0:.0f}s")

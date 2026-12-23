"""Keep every stored code and fine-tune only what is cheap to store: the 16-bit scales (one or two per 256 weights) and the tiny norm vectors,
so that the whole model's next-word odds copy the original's. The file format and size do not change.
usage: python tune.py ORIGINAL.gguf SHRUNK.gguf TEXT_DIR OUT.gguf STEPS LR [seq_len] [batch] [mix]   (saves OUT.ck, continues from it)"""
import sys, time; from lab import *; from torch.utils.checkpoint import checkpoint
src, q, tdir, out, steps, lr = sys.argv[1:7]; steps, lr = int(steps), float(lr); S = int(sys.argv[7]) if len(sys.argv) > 7 else 256; B = int(sys.argv[8]) if len(sys.argv) > 8 else 4
mix = (sys.argv[9] if len(sys.argv) > 9 else "cal_prose,cal_code").split(","); M = Model(src); BS = {T.IQ3_XXS: (98, 0), T.IQ2_XXS: (66, 0), T.Q4_K: (144, 0), T.Q5_K: (176, 0), T.Q6_K: (210, 208)}   # block bytes, where its 16-bit scale sits
two = (T.Q4_K, T.Q5_K)                                             # these also store a 16-bit offset scale right after it: w = d * a - dmin * b
rd = gguf.GGUFReader(q); raw = {t.name.removesuffix(".weight"): (np.array(t.data), t.tensor_type) for t in rd.tensors}; w = {}; P = {}
for n, (b, t) in raw.items():
    v = deq(b, t).float()
    if t in BS and n != "token_embd":
        P[n] = torch.ones(v.shape[0], v.shape[1] // 256, 2 if t in two else 1)     # multiplier on each 16-bit scale
        if t in two: z = b.reshape(len(b), -1, BS[t][0]).copy(); z[..., 2:4] = 0; a = deq(z.reshape(b.shape), t); w[n] = (a, v - a)
        else: w[n] = (v,)
    elif "norm" in n: P[n] = v.clone(); w[n] = v
    else: w[n] = v
for p in P.values(): p.requires_grad_()
opt = torch.optim.Adam([{"params": [p], "lr": lr * (1 if P[n].dim() > 1 else float(P[n].detach().abs().mean()))} for n, p in P.items()], betas=(0.9, 0.99)); base = [g["lr"] for g in opt.param_groups]
def full(n): return P[n] if P[n].dim() == 1 else sum((c.view(len(c), -1, 256) * P[n][..., j, None]).flatten(1) for j, c in enumerate(w[n]))
def pack(dst):
    """Write the tuned scales into a copy of the file, then read it back: it must hold exactly the weights that were tuned."""
    new = {}
    for t in rd.tensors:
        n = t.name.removesuffix(".weight")
        if n not in P: continue
        b, ty = raw[n]
        if ty in BS:
            z, o = BS[ty]; b = b.reshape(len(b), -1, z).copy(); k = 2 * P[n].shape[-1]; d = b[..., o:o+k].copy().view(np.float16); b[..., o:o+k] = (d * P[n].detach().numpy()).astype(np.float16).view(np.uint8); b = b.reshape(raw[n][0].shape)
        else: b = P[n].detach().numpy().astype(np.float32)
        new[t.name] = b
    patch(q, out, new); chk = Model(out); worst = max(float((chk.w[n] - full(n).detach()).abs().max() / full(n).detach().abs().max()) for n in P); print("file against tuned model, worst relative gap", f"{worst:.1e}"); assert worst < 2e-3
with torch.no_grad():                                             # test the packing with random scales BEFORE spending an hour on training
    keep = {n: p.clone() for n, p in P.items()}; [p.mul_(1 + 0.05 * torch.randn_like(p)) for p in P.values()]; pack(out); [P[n].copy_(v) for n, v in keep.items()]
ids = calib(src, tdir, steps * B, S, mix, seed=11); held = calib(src, tdir, 8, S, mix, seed=99); t0 = time.time(); s0 = 0; avg = None
def top(x, norm, emb): return F.linear(M.norm(x, "n", {"n": norm}), emb).log_softmax(-1)
def fwd(b, grad):
    x = M.w["token_embd"][b]
    def lay(x, i):
        with torch.autocast("cpu", torch.bfloat16, enabled=grad): return M.block(i, x, {n: full(n) if n in P else w[n] for n in w if n.startswith(f"blk.{i}.")})
    for i in range(M.L): x = checkpoint(lay, x, i, use_reentrant=False) if grad else lay(x, i)
    x = x.float()
    return top(x, full("output_norm"), w["token_embd"])
def loss_of(b, grad):
    x = M.w["token_embd"][b]
    for i in range(M.L): x = M.block(i, x, M.w)
    p = top(x, M.w["output_norm"], M.w["token_embd"]); q = fwd(b, grad); return (p.exp() * (p - q)).sum(-1).mean()
check = lambda: float(np.mean([loss_of(b, False).item() for b in held.split(4)]))
if os.path.exists(out + ".ck"): c = torch.load(out + ".ck", weights_only=False); s0, avg = c["s"], c["avg"]; opt.load_state_dict(c["opt"]); [P[n].data.copy_(v) for n, v in c["P"].items()]
else: print("held-out KL before", round(check(), 4), flush=True)
for s in range(s0, steps):
    f = min(1, (s + 1) / 10) * 0.5 * (1 + np.cos(np.pi * s / steps))
    for g, l in zip(opt.param_groups, base): g["lr"] = float(l * f)
    with torch.enable_grad(): loss = loss_of(ids[s * B:(s + 1) * B], True)
    loss.backward(); torch.nn.utils.clip_grad_norm_(P.values(), 1.0); opt.step(); opt.zero_grad(); avg = loss.item() if avg is None else .9 * avg + .1 * loss.item()
    if s % 10 == 9: print(f"step {s + 1} KL {avg:.4f} {time.time() - t0:.0f}s", flush=True)
    if s % 20 == 19: torch.save(dict(s=s + 1, avg=avg, opt=opt.state_dict(), P={n: p.detach() for n, p in P.items()}), out + ".ck")
print("held-out KL after", round(check(), 4)); pack(out)

"""Choose a type for every tensor, the word table included, under one FILE size limit, using the damage of the real rounded weights.
Damage = mean of (change in log-probability of a word sampled from the original)^2; to second order that is twice the KL drift the tensor adds.
Only words in the second half of each 512-token piece count, which is also what the scorer counts. The first version averaged every position,
and one odd first word then made two tensors of the last layer look like 73% of all damage.
usage: python plan.py MODEL.gguf TEXT_DIR HESS_DIR CACHE_DIR METHOD TYPES TABLE_TYPES SCRATCH OUT_PREFIX MB [MB ...]"""
import heapq, json, sys, time; from lab import *; from build import tensor, table
src, tdir, hd, cache, method, types, ttypes, tmp, pre, *targets = sys.argv[1:]
types, ttypes = (sorted((T[t] for t in s.split(",")), key=bpw) for s in (types, ttypes)); M = Model(src); E = M.w["token_embd"]; t0 = time.time()
sf = f"{pre}.damage.json"; D = json.load(open(sf)) if os.path.exists(sf) else {}; nseq, S = 16, 512; os.makedirs(tmp, exist_ok=True)
names = [f"blk.{i}.{p}" for i in range(M.L) for p in PARTS]; opts = {n: types for n in names} | {"token_embd": ttypes}
need = [n for n in names if any(f"{n}:{t.name}" not in D for t in types)]; needt = [t for t in ttypes if f"token_embd:{t.name}" not in D]
save = lambda n, y: np.save(f"{tmp}/{n}.npy", y.detach().flatten(0, 1).half().numpy())
if (need or needt) and not os.path.exists(f"{tmp}/done"):
    ids = calib(src, tdir, nseq, S, seed=7); torch.manual_seed(0); np.save(f"{tmp}/ids.npy", ids.numpy())
    for j, b in enumerate(ids.split(2)):
        with torch.enable_grad():
            x = e = E[b].clone().requires_grad_(); outs = {}; real = F.linear
            for i in range(M.L):
                who = {id(M.w[f"blk.{i}.{p}"]): p for p in PARTS}
                def lin(y, W, *a):
                    r = real(y, W, *a); p = who.get(id(W))
                    if p: r.retain_grad(); outs[f"{i}.{p}"] = r; save(f"{j}.{i}.{SITE[p]}", y)
                    return r
                F.linear = lin
                try: x = M.block(i, x, M.w)
                finally: F.linear = real
            h = M.norm(x, "output_norm", M.w)[:, S // 2:]; save(f"{j}.h", h); lp = F.linear(h, E).log_softmax(-1)
            lab = torch.multinomial(lp.detach().exp().flatten(0, 1), 1).view(len(b), -1, 1); lp.gather(-1, lab).sum().backward()
        for n, r in outs.items(): np.save(f"{tmp}/{j}.{n}.g.npy", (r.grad.flatten(0, 1) * 64).half().numpy())
        np.save(f"{tmp}/{j}.e.npy", e.grad.flatten(0, 1).numpy()); print(f"slopes batch {j} {time.time() - t0:.0f}s", flush=True)
    open(f"{tmp}/done", "w").close()
B = nseq // 2; N = nseq * S // 2; ld = lambda k: torch.from_numpy(np.concatenate([np.load(f"{tmp}/{j}.{k}.npy") for j in range(B)])).float()
for n in need:
    i, p = n.split(".")[1:]; x, g = ld(f"{i}.{SITE[p]}"), ld(f"{i}.{p}.g") / 64
    for t in types: D[f"{n}:{t.name}"] = float((F.linear(x, M.w[n] - deq(tensor(M, hd, cache, n, t, method), t)) * g).sum(-1).pow(2).sum()) / N
    if p == PARTS[-1]: json.dump(D, open(sf, "w")); print(n, f"{time.time() - t0:.0f}s", flush=True)
for t in needt:                                                     # the table is used twice: to read words in, and to score words out
    d = E - deq(table(M, hd, cache, t, method), t); ids = torch.from_numpy(np.load(f"{tmp}/ids.npy")).flatten(); a = float((d[ids] * ld("e")).sum(-1).pow(2).sum()) / N; v = 0
    for h in ld("h").split(256): p = F.linear(h, E).softmax(-1); z = F.linear(h, d); m = (p * z).sum(-1, keepdim=True); v += float((p * (z - m) ** 2).sum())
    D[f"token_embd:{t.name}"] = a + v / N; print("table", t.name, f"in {a:.4f} out {v / N:.4f}", flush=True)
json.dump(D, open(sf, "w")); size = {n: M.w[n].numel() for n in opts}; by = lambda n, c: size[n] * bpw(opts[n][c]) / 8
other = os.path.getsize(src) - sum(size.values()) * 2               # header, words list, norms: the same in every file
for tg in targets:
    cur = {n: 0 for n in opts}; used = other + sum(by(n, 0) for n in opts); lim = float(tg) * 1e6; h = []
    def push(n):
        c = cur[n]; d = lambda k: D[f"{n}:{opts[n][k].name}"]; o = [((d(c) - d(k)) / (by(n, k) - by(n, c)), k) for k in range(c + 1, len(opts[n]))]
        if o and max(o)[0] > 0: v, k = max(o); heapq.heappush(h, (-v, n, c, k))
    for n in opts: push(n)
    while h:
        v, n, c, k = heapq.heappop(h)
        if c != cur[n]: continue
        if used + by(n, k) - by(n, c) <= lim: used += by(n, k) - by(n, c); cur[n] = k; push(n)
    p = {n: opts[n][c].name for n, c in cur.items()}; json.dump(p, open(f"{pre}.{tg}.json", "w")); C = __import__("collections").Counter
    print(f"{tg} MB -> {used / 1e6:.2f} MB, damage {sum(D[f'{n}:{t}'] for n, t in p.items()):.4f}, table {p['token_embd']}", {q: dict(C(t for n, t in p.items() if n.endswith(q))) for q in PARTS})
for t in types: print("all layers at", t.name, round(sum(D[f"{n}:{t.name}"] for n in names), 4), {q: round(sum(D[f"blk.{i}.{q}:{t.name}"] for i in range(M.L)), 4) for q in PARTS})

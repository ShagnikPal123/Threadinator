"""Can a small navigator beat llama.cpp's own expert cache? Real routing, SIMULATED time. No GPU is used.
usage: python nav.py trace.bin moe-cache-tune.py [out.json] [processes]
trace.bin comes from trace.cpp, or is a comma-separated list of .trace files written by llama.cpp itself. moe-cache-tune.py is llama.cpp's own script (MIT): its ClassLRU is a copy of the real cache logic.
"""
import importlib.util, json, multiprocessing as mp, sys
import numpy as np

# ---- the PC (change these when measured) ----
GPU_LAYER = 275e-6        # s per layer with everything on the GPU, PREDICTED (11 ms per word over 40 layers)
EXPERT_PART = 0.5         # share of that spent in experts, ASSUMED
RAM = 70.9e9 * 0.6        # bytes/s at which the CPU works through experts: laptop RAM read (measured) x 0.6 (ASSUMED)
COPY_START = 10e-6        # s to start one copy: laptop, 82 us for 1 MiB against 154 us for 2 MiB (measured)
SYNC = 20e-6              # s lost per layer when the CPU helps, ASSUMED
WORD_BYTES = 409e6        # expert bytes touched per word: Qwen4 at 3.25 bits (40 layers x 8 x 1.28 MB)
LINKS = {"laptop 14.4 GB/s": 14.36e9, "25 GB/s": 25e9, "50 GB/s": 50e9}
SHARES = [0.0, 0.5, 0.8, 0.9, 0.95, 0.98]
CACHE = [0.25, 0.60, 0.85, 0.95]          # low, medium and high dial, and near max
WEIGHTS, MARGINS = (.3, .6, .9), (.003, .02)


def load(path):
    a = np.fromfile(path, np.int32); K = int(a[4]); r = a.reshape(-1, 5 + K)
    layers = sorted(set(r[:, 3].tolist())); L = len(layers); E = int(r[:, 5:].max()) + 1
    E = 1 << (E - 1).bit_length()
    assert (r[:, 3].reshape(-1, L) == layers).all() and (r[:, 4] == K).all()
    r = r.reshape(-1, L, 5 + K); chats = []
    for q in np.unique(r[:, 0, 0]):
        x = r[r[:, 0, 0] == q]; chats.append((x[:, 0, 2].copy(), x[:, :, 5:].copy()))     # words, experts [T, L, K]
    return chats, L, E, K


def load_llama(paths, read_trace, part=400):
    """Traces written by the real engine (LLAMA_MOE_CACHE_TRACE, or moe-cache-tune.py's run folder). They hold no words, so the
    navigator works from expert choices only. Each run is cut into parts of 400 words."""
    chats = []
    for p in paths:
        _, K, (g,), rec = read_trace(p); L, E = len(g.layers), g.n_expert
        one = [r for r in rec if len(r[2]) == r[1] == K]; one = one[next(i for i, r in enumerate(one) if r[0] == g.layers[0]):]
        one = one[:len(one) // L * L]; assert [r[0] for r in one] == g.layers * (len(one) // L), "layers out of order"
        ids = np.array([r[2] for r in one], np.int32).reshape(-1, L, K)
        chats += [(np.zeros(len(x), np.int32), x) for x in np.split(ids, range(part, len(ids), part)) if len(x) > 20]
    return chats, L, E, K, g.expert_bytes


def hot(ids, L, E):
    h = np.zeros((len(ids), L, E), np.float32); np.put_along_axis(h, ids, 1, 2); return h


class Navigator:
    """One hidden layer. In: the word, and which experts the last word used. Out: chance of each expert for this word."""
    WORDS, H = 2048, 128

    def __init__(s, L, E, seed=0):
        g = np.random.default_rng(seed); n = L * E; s.L, s.E = L, E
        s.p = {"W": g.normal(0, .05, (s.WORDS, s.H)), "A": g.normal(0, .02, (n, s.H)), "B": g.normal(0, .02, (s.H, n)), "b": np.zeros(n), "d": np.zeros(n)}
        s.p = {k: v.astype(np.float32) for k, v in s.p.items()}

    def size(s): return sum(v.size for v in s.p.values())

    def forward(s, w, prev):
        p = s.p; h = p["W"][w % s.WORDS] + prev @ p["A"]; a = np.maximum(h, 0)
        return h, a, 1 / (1 + np.exp(-np.clip(a @ p["B"] + p["b"] + prev * p["d"], -30, 30)))

    def fit(s, w, prev, y, epochs=12, lr=2e-3, bs=64, seed=0):
        g = np.random.default_rng(seed); f = y.mean(0).clip(1e-4, .99); s.p["b"][:] = np.log(f / (1 - f))
        m = {k: np.zeros_like(v) for k, v in s.p.items()}; v2 = {k: np.zeros_like(v) for k, v in s.p.items()}; t = 0
        for ep in range(epochs):
            order = g.permutation(len(w)); rate = lr * .5 * (1 + np.cos(np.pi * ep / epochs))
            for i in range(0, len(w), bs):
                j = order[i:i + bs]; P = prev[j] * (g.random(prev[j].shape) > .1); h, a, o = s.forward(w[j], P)
                e = (o - y[j]) / len(j); da = (e @ s.p["B"].T) * (h > 0)
                gr = {"B": a.T @ e, "b": e.sum(0), "d": (e * P).sum(0), "A": P.T @ da, "W": np.zeros_like(s.p["W"])}
                np.add.at(gr["W"], w[j] % s.WORDS, da); t += 1
                for k in s.p:
                    m[k] += .1 * (gr[k] - m[k]); v2[k] += .001 * (gr[k] ** 2 - v2[k])
                    s.p[k] -= rate * (m[k] / (1 - .9 ** t)) / (np.sqrt(v2[k] / (1 - .999 ** t)) + 1e-8)


def copy_time(e, bw): return e / bw + COPY_START


def layer_time(n_up, n_cpu, e, bw):
    """As docs/moe-cache.md describes it: the GPU must wait for its copies before it computes them, while the CPU works beside it."""
    return GPU_LAYER * (1 - EXPERT_PART) + max(GPU_LAYER * EXPERT_PART + n_up * copy_time(e, bw), n_cpu * e / RAM + (SYNC if n_cpu else 0))


def llama(chats, L, E, K, cap, share, e, bw, ClassLRU, f32, warm):
    """llama.cpp's cache: a miss is uploaded, or a share of the misses is computed on the CPU."""
    c = ClassLRU(range(L), E, cap); q = int(round(f32(share) * 65536)); acc = [0] * L; T = n = miss = up = 0; nz = K if share else 0
    for ci, (_, ids) in enumerate(chats):
        for tok in ids.tolist():
            dt = 0
            for l in range(L):
                def n_cpu(k, l=l):
                    v = k * (q if c.n_filled == c.n_slots else 0) + acc[l]; acc[l] = v & 0xFFFF; return v >> 16
                a, b = c.plan(l, tok[l], K, nz, n_cpu); dt += layer_time(a, b, e, bw)
                if ci >= warm: miss += a + b; up += a
            if ci >= warm: T += dt; n += 1
    return dict(ms=T / n * 1e3, miss=miss / (n * L * K), moved=up / (n * L * K))


def navigated(chats, probs, L, E, K, cap, e, bw, w, warm, repeat, margin=.01, half=128):
    """Misses are split between the CPU and the link so that the layer ends soonest. Whatever link time is left over
    copies, in the background, the expert worth most. worth = w x guessed chance for the coming visit + (1-w) x habit.
    habit = how often it was used lately, plus how often an expert is used twice in a row (repeat, from the training chats).
    w=0 means no guessing at all: the same tricks with habit only."""
    inside = np.zeros((L, E), bool); rate = np.zeros((L, E), np.float32); habit = rate.copy(); inside.flat[:cap] = True
    decay = 2 ** (-1 / half); credit = 0.0; load = None; T = n = miss = up = 0; c = copy_time(e, bw)       # credit: link time not used yet, in s
    plan = [min(range(m + 1), key=lambda u: (layer_time(u, m - u, e, bw), -u)) for m in range(K + 1)]     # copies on demand for m misses
    for ci, (_, ids) in enumerate(chats):
        for t, tok in enumerate(ids):
            now = probs[ci][t]; dt = 0; count = ci >= warm
            worth = w * now + (1 - w) * habit
            for l in range(L):
                rate[l] *= decay; rate[l, tok[l]] += 1 - decay
                habit[l] = (1 - repeat) * rate[l]; habit[l, tok[l]] += repeat; worth[l] = habit[l]     # visited: only habit counts until the next word
                gone = [x for x in tok[l].tolist() if not inside[l, x]]; m = len(gone); u = min(plan[m], cap)
                d = layer_time(u, m - u, e, bw); dt += d; credit += d - u * c
                for x in sorted(gone, key=lambda x: -rate[l, x])[:u]:             # copied now, so they stay
                    if load == l * E + x: load, credit = None, 0.0                 # was on its way: finish it as an on-demand copy
                    if inside.sum() + (load is not None) >= cap:
                        keep = np.where(inside, worth, np.inf); keep[l, tok[l]] = np.inf; inside.flat[int(keep.argmin())] = False
                    inside[l, x] = True
                if count: miss += m; up += u
                while True:
                    if load is None:
                        out = np.where(inside, -np.inf, worth); i = int(out.argmax()); vic = int(np.where(inside, worth, np.inf).argmin())
                        if out.flat[i] - worth.flat[vic] < margin: credit = 0.0; break
                        inside.flat[vic] = False                                  # its place is taken while the copy runs
                        load = i
                    if credit < c: break
                    credit -= c; inside.flat[load] = True; load = None; up += count
            assert inside.sum() <= cap
            if count: T += dt; n += 1
    return dict(ms=T / n * 1e3, miss=miss / (n * L * K), moved=up / (n * L * K))


_row = None
def _set(f): global _row; _row = f
def _call(job): return _row(job)


if __name__ == "__main__":
    spec = importlib.util.spec_from_file_location("tune", sys.argv[2]); tune = importlib.util.module_from_spec(spec); spec.loader.exec_module(tune)
    paths = sys.argv[1].split(",")
    if open(paths[0], "rb").read(4) == b"MCT1": chats, L, E, K, e = load_llama(paths, tune.read_trace)
    else: chats, L, E, K = load(paths[0]); e = WORD_BYTES / (L * K)
    n = len(chats)
    test, val, train = chats[-8:], chats[-12:-8], chats[:-12]
    print(f"{n} chats, {sum(len(c[0]) for c in chats)} words, {L} layers x {E} experts, {K} used. Train {len(train)}, tune {len(val)}, test {len(test)}")

    def xy(cs):
        W = np.concatenate([c[0][1:] for c in cs]); H = [hot(c[1], L, E).reshape(len(c[0]), -1) for c in cs]
        return W, np.concatenate([h[:-1] for h in H]), np.concatenate([h[1:] for h in H])
    nav = Navigator(L, E); X = xy(train); nav.fit(*X); freq = X[2].mean(0); repeat = float((X[1] * X[2]).sum() / X[1].sum())

    def probs(cs):
        out = []
        for w, ids in cs:
            h = hot(ids, L, E).reshape(len(w), -1); prev = np.vstack([freq[None], h[:-1]]); out.append(nav.forward(w, prev)[2].reshape(-1, L, E))
        return out

    def recall(p, y): return float((np.take_along_axis(y.reshape(-1, L, E), np.argsort(-p.reshape(-1, L, E), 2)[:, :, :K], 2).sum(2) / K).mean())
    w, prev, y = xy(test)
    rec = {"always the popular ones": recall(np.broadcast_to(freq, y.shape), y), "same as last word": recall(prev + freq * .01, y), "navigator": recall(nav.forward(w, prev)[2], y)}
    print(f"navigator: {nav.size():,} numbers. Share of needed experts guessed:", {k: round(v, 3) for k, v in rec.items()})
    # the first chats only warm the caches up; the settings are picked on the tuning chats, then scored once on the test chats
    pv, pt = probs(train[-1:] + val), probs(val[-2:] + test); cv, ct = train[-1:] + val, val[-2:] + test
    exact = [hot(c[1], L, E) for c in ct]

    def row(job):
        """One line of the table. Everything is picked on the tuning chats, then scored once on the test chats."""
        global RAM, GPU_LAYER, EXPERT_PART
        name, bw, s, RAM, GPU_LAYER, EXPERT_PART = job; cap = int(s * L * E)
        lru = lambda c, sh, k: llama(c, L, E, K, cap, sh, e, bw, tune.ClassLRU, tune.f32, k)
        run = lambda c, p, x, k: navigated(c, p, L, E, K, cap, e, bw, x[0], k, repeat, x[1])
        pick = lambda options: min(options, key=lambda x: run(cv, pv, x, 1)["ms"])
        best = min(SHARES, key=lambda sh: lru(cv, sh, 1)["ms"]); zz = pick([(0, m) for m in MARGINS]); ww = pick([(w, m) for w in WEIGHTS for m in MARGINS])
        a, z, b, o = lru(ct, best, 2), run(ct, pt, zz, 2), run(ct, pt, ww, 2), run(ct, exact, ww, 2)
        return dict(case=name, gpu=s, llama=a, share=best, no_guess=z, navigator=b, weight=ww, perfect=o,
                    gain=a["ms"] / b["ms"] - 1, gain_from_guessing=z["ms"] / b["ms"] - 1, ceiling=a["ms"] / o["ms"] - 1)

    ram, gpu, part = RAM, GPU_LAYER, EXPERT_PART; lap = LINKS["laptop 14.4 GB/s"]
    jobs = [(name, bw, s, ram, gpu, part) for name, bw in LINKS.items() for s in CACHE]
    for s in (.25, .60):                                                        # how much do the assumed numbers matter?
        jobs += [("laptop, CPU half as fast", lap, s, ram / 2, gpu, part), ("laptop, CPU 1.6x as fast", lap, s, ram * 1.6, gpu, part),
                 ("laptop, GPU 2x as fast", lap, s, ram, gpu / 2, part), ("laptop, CPU never overlaps", lap, s, ram, gpu, 0.0)]
    print(f"{'case':>25} {'on GPU':>6} | {'llama.cpp ms':>12} {'share':>5} {'missing':>7} | {'no guess':>8} | {'navigator':>9} {'missing':>7} | {'against llama.cpp':>17} {'from guessing':>13} | {'perfect guess':>13}")
    rows = []
    with mp.get_context("fork").Pool(int(sys.argv[4]) if len(sys.argv) > 4 else None, initializer=_set, initargs=(row,)) as pool:
        for r in pool.imap(_call, jobs):
            rows.append(r); a, z, b, o = (r[k] for k in ("llama", "no_guess", "navigator", "perfect"))
            print(f"{r['case']:>25} {r['gpu']:6.0%} | {a['ms']:12.2f} {r['share']:5.2f} {a['miss']:7.1%} | {z['ms']:8.2f} | {b['ms']:9.2f} {b['miss']:7.1%} | {r['gain']:+17.1%} {r['gain_from_guessing']:+13.1%} | {r['ceiling']:+13.1%}", flush=True)
    if len(sys.argv) > 3: json.dump({"recall": rec, "navigator_numbers": nav.size(), "layers": L, "experts": E, "used": K, "rows": rows}, open(sys.argv[3], "w"), indent=1)

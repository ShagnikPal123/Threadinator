"""SUPERSEDED for the replay part: it stops the helper as soon as a guess is wrong, which a real helper cannot know. Use skeptic-check/roll2.py then replay2.py. The score part is fine."""
"""Test 2: a small helper (Qwen3-0.6B) beside a big model (Qwen3-4B). Replay on the big model's own greedy answers, so every accepted word is exactly the big model's word.
Counts big-model passes; time uses a stated cost model. usage: helper.py score SMALL.gguf GEN.json OUT.npz | replay GEN.json OUT.npz"""
import sys, json, numpy as np
mode = sys.argv[1]
if mode == "score":
    import torch, torch.nn.functional as F; from skip import Skip, weights
    M = Skip(sys.argv[2]); W = weights(M, "orig", ""); R = json.load(open(sys.argv[3])); o = {}
    for i, r in enumerate(R):
        ids = torch.tensor([r["prompt"] + r["out"]]); h = M.hidden(ids, W)[0, len(r["prompt"]) - 1:-1]; p = F.linear(h, M.w.get("output", M.w["token_embd"])).softmax(-1); v, j = p.max(-1)
        o[f"g{i}"], o[f"p{i}"] = j.numpy(), v.numpy(); print(i, r["kind"], (j.numpy() == np.array(r["out"])).mean().round(3), flush=True)
    np.savez(sys.argv[4], **o); sys.exit()
R = json.load(open(sys.argv[2])); Z = np.load(sys.argv[3])
def look(seq, k, lo=3, hi=6):                                           # copy what followed the last earlier use of the same 3 to 6 words
    for n in range(hi, lo - 1, -1):
        key = seq[-n:]
        for s in range(len(seq) - n - 1, -1, -1):
            if seq[s:s + n] == key: return seq[s + n:s + n + k]
    return []
def run(r, g, p, k, tau, lookup, kl=24):
    """k: most words the helper guesses, tau: it stops after a guess it is less sure of, lookup: try copying first. Returns words, passes, helper words, wasted big-model words, copied passes."""
    out, pr = r["out"], r["prompt"]; t = P = d = waste = c = 0; n = len(out)
    while t < n:
        P += 1; a = 0; q = look(pr + out[:t], kl) if lookup else []
        if q:
            c += 1
            while a < len(q) and t + a < n and q[a] == out[t + a]: a += 1
            m = len(q)
        else:
            m = 0; ok = True
            while m < k:
                if ok and t + m >= n: break
                sure = p[t + m] if ok else 0.0                          # after a wrong guess the real helper goes on; its later words are all thrown away. Counted as one more guess, then stop, when tau is on
                if m and tau and conf < tau: break
                m += 1; conf = sure
                if ok and g[t + m - 1] == out[t + m - 1]: a += 1
                else: ok = False
                if tau and not ok: 
                    break
            d += m
        waste += m - a; t += a + 1
    return np.array([n, P, d, waste, c])
kinds = ["code", "edit", "talk"]
pol = {"no helper": (0, 0, 0), "guess 4": (4, 0, 0), "guess 8": (8, 0, 0), "guess 15": (15, 0, 0), "guess up to 15, stop when unsure (.4)": (15, .4, 0), "stop when unsure (.6)": (15, .6, 0), "stop when unsure (.8)": (15, .8, 0),
       "copy only": (0, 0, 1), "copy, else guess 8": (8, 0, 1), "copy, else stop when unsure (.6)": (15, .6, 1)}
T, D = 20.0, 1.0                                                          # assumed ms: one big pass, one helper word (Glimmer-like sizes on a 5070 Ti; predicted, not measured)
print("words per big pass | modelled speedup over no helper (big pass 20 ms, helper word 1 ms, checking extra words free)")
for name, a in pol.items():
    row = []
    for kd in kinds:
        s = sum(run(r, Z[f"g{i}"], Z[f"p{i}"], *a) for i, r in enumerate(R) if r["kind"] == kd); row.append(f"{s[0]/s[1]:5.2f} | {s[0]*T/(s[1]*T+s[2]*D):4.2f}x")
    print(f"{name:40s}", "   ".join(f"{k}: {x}" for k, x in zip(kinds, row)))
print("\nmodelled speedup with checking at 0.43 ms a word:  A = helper that writes word by word (1 ms each)   B = drafter that writes its whole block at once (1.84 ms a pass, like Glimmer's), big pass 16.7 ms")
for name, a in pol.items():
    row = []
    for kd in kinds:
        n, P, d, waste, c = sum(run(r, Z[f"g{i}"], Z[f"p{i}"], *a) for i, r in enumerate(R) if r["kind"] == kd); ch = (n - P + waste) * .43; hp = (P - c) * 1.84 if a[0] else 0
        row.append(f"{kd}: A {n*T/(P*T+d*D+ch):4.2f}x B {n*16.7/(P*16.7+hp+ch):4.2f}x")
    print(f"{name:40s}", "   ".join(row))
print("\nTrust the helper alone when it is sure (NOT exact: the big model never sees these words)")
for th in (.5, .8, .9, .95, .99):
    row = []
    for kd in kinds:
        g, p, o = (np.concatenate(x) for x in zip(*[(Z[f"g{i}"], Z[f"p{i}"], np.array(r["out"])) for i, r in enumerate(R) if r["kind"] == kd])); m = p >= th; row.append(f"{kd}: {m.mean():.0%} of words, {(g != o)[m].mean():.1%} of them wrong = {((g != o) & m).mean()*100:.1f} per 100 words")
    print(f"sure >= {th}:", " | ".join(row))

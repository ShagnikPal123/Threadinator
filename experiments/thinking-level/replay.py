"""Works out every rule from the saved scores. usage: python replay.py scores.json choose | report "none,none,short,top"
A rule is a list of levels. Try them in order, stop when the example tests pass, pay for every try. The hidden tests give the score."""
import itertools, json, random, sys
from math import comb
S = json.load(open(sys.argv[1])); A = {(r["id"], r["level"], r["k"]): r for r in S}; IDS = sorted({r["id"] for r in S}); KIND = {r["id"]: r["kind"] for r in S}
def play(rule, i):
    out = n = 0; seen = {}
    for lv in rule:
        r = A[i, lv, seen.get(lv, 0)]; seen[lv] = seen.get(lv, 0) + 1; out += r["out"]; n += 1
        if r["shown"]: break
    return dict(right=r["right"], out=out, tries=n, fooled=r["shown"] and not r["right"])
def total(rule, ids=IDS):
    P = [play(rule, i) for i in ids]; return sum(p["right"] for p in P), sum(p["out"] for p in P), sum(p["fooled"] for p in P)
def ladders():
    for n in range(1, 4):
        for c in itertools.combinations(("none", "short", "medium"), n):
            for twice in (0, 1):
                if twice and any((i, c[0], 1) not in A for i in IDS): continue
                yield (c[0],) * (1 + twice) + c[1:] + ("top",)
def exact(a, b): n = a + b; return min(1, 2 * sum(comb(n, k) for k in range(min(a, b) + 1)) / 2 ** n) if n else 1
def saving(rule, base, reps=10000):
    x = [play(rule, i)["out"] for i in IDS]; y = [play(base, i)["out"] for i in IDS]; R = random.Random(1); v = []
    for _ in range(reps): j = R.choices(range(len(IDS)), k=len(IDS)); v.append(1 - sum(x[k] for k in j) / sum(y[k] for k in j))
    v.sort(); return 1 - sum(x) / sum(y), v[int(.025 * reps)], v[int(.975 * reps)]
if __name__ == "__main__":
    if sys.argv[2] == "choose":
        b = total(("top",)); print("always top", b); ok = []
        for l in ladders():
            t = total(l); print(",".join(l), t, f"{1 - t[1] / b[1]:.0%} fewer"); ok += [(t[1], l)] if t[0] >= b[0] else []
        print("CHOSEN", ",".join(min(ok)[1]) if ok else "none")
    else:
        rule = tuple(sys.argv[2 + 1].split(",")); top = ("top",)
        rows = {"always none": ("none",), "always short": ("short",), "always medium": ("medium",), "always top": top, "chosen rule": rule}
        if all((i, "top", 1) in A or A[i, "top", 0]["shown"] for i in IDS): rows["top, second top try if the check fails"] = ("top", "top")
        print(f"| Way | Right, of {len(IDS)} | Written tokens | Per right answer | Wrong but passed the check |\n|---|---|---|---|---|")
        for n, r in rows.items(): a, o, f = total(r); print(f"| {n} | {a} | {o:,} | {o / max(a, 1):,.0f} | {f} |")
        for n, r in list(rows.items())[3:]:
            if r == rule: continue
            w = sum(play(rule, i)["right"] and not play(r, i)["right"] for i in IDS); l = sum(play(r, i)["right"] and not play(rule, i)["right"] for i in IDS)
            print(f"\nchosen rule against {n}: wins {w}, loses {l}, exact p = {exact(w, l):.3f}; tokens saved %.0f%% (95%% range %.0f to %.0f%%)" % tuple(100 * x for x in saving(rule, r)))
        print()
        for k in sorted(set(KIND.values())):
            ids = [i for i in IDS if KIND[i] == k]; print(k, len(ids), {n: total(r, ids)[:2] for n, r in rows.items()})
        T = [A[i, "top", 0] for i in IDS]; print("top answers cut off:", sum(r["cut"] for r in T), " over 8,192 tokens:", sum(r["out"] > 8192 for r in T))
        print("stopped at try:", {n: sum(play(rule, i)["tries"] == n for i in IDS) for n in range(1, len(rule) + 1)})

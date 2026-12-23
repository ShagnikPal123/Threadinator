"""Final scores with the settings locked in PLAN.md. usage: final.py ANSWERS_DIR"""
import collections, json, random, sys
from cascade import BIG, cascade, load, score, top
D = sys.argv[1]; res = {}
for f in ("test", "fresh"):
    pre = f"{D}/{f}"; bg, sm, ru, la = (load(pre, n) for n in (BIG, "q35-0.8b-q8_0-p1", "rules", "laya-0.4b-q8_0-d")); gold = [x["gold"] for x in bg]; ses = [x["s"] for x in bg]
    M = {"keyword rules": (list(map(top, ru)), [0] * len(ru)), "Laya 0.4B": (list(map(top, la)), [x["ms"] for x in la]), "0.8B alone": (list(map(top, sm)), [x["ms"] for x in sm]), "4B alone": (list(map(top, bg)), [x["ms"] for x in bg])}
    for name, cut, r in (("cascade A: sure enough", 0.811, None), ("cascade B: rules agree", 0.0, ru)):
        lab, ms, share = cascade(sm, bg, cut, r); M[name] = (lab, ms); print(f, name, f"small answers {share:.0%}")
    ids = sorted(set(ses)); idx = {s: [i for i, x in enumerate(ses) if x == s] for s in ids}; rnd = random.Random(7); draws = [[i for s in rnd.choices(ids, k=len(ids)) for i in idx[s]] for _ in range(4000)]
    big = M["4B alone"][0]
    for name, (lab, ms) in M.items():
        r = score(gold, lab, ms); d = sorted(100 * sum((lab[i] == gold[i]) - (big[i] == gold[i]) for i in b) / len(b) for b in draws)
        later = [i for i, g in enumerate(gold) if g == "N" and i and ses[i] == ses[i - 1]]
        r.update(percent=round(100 * r["right"] / r["n"], 1), vs_4b=[round(d[100], 1), round(d[3899], 1)], later_new=f"{sum(lab[i] == 'N' for i in later)}/{len(later)}", per_label={g: f"{sum(a == g == b for a, b in zip(gold, lab))}/{gold.count(g)}" for g in "NCTX"})
        res[f"{f} | {name}"] = r; print(f"{f:6}{name:24}", {k: v for k, v in r.items()})
    print("4B mistakes", collections.Counter(g + ">" + l for g, l in zip(gold, big) if g != l))
    for x, l in zip(bg, big):
        if x["gold"] != l: print("  ", x["gold"], ">", l, round(max(x["p"].values()), 2), x["s"], x["text"])
json.dump(res, open(f"{D}/final.json", "w"), indent=1)

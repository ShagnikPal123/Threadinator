"""Keep-rule v1 (run by root, reads the judge's per-item results).
A candidate is kept only if, item by item, it beats the AVERAGE of the control builds by >= MIN points
and the paired gain is >= Z standard errors. Fixes v0, which compared against the luckiest control."""
import json, math, sys
MIN, Z = 1.0, 2.0
def load(split, name): return json.load(open(f"/srv/judge/items/{split}/{name}.json"))
def compare(split, cand, controls):
    c = load(split, cand); ctl = [load(split, x) for x in controls]
    d = [ci - sum(x[i] for x in ctl) / len(ctl) for i, ci in enumerate(c)]
    m = sum(d) / len(d); se = math.sqrt(sum((x - m) ** 2 for x in d) / (len(d) - 1) / len(d))
    return {"cand": cand, "acc": round(100 * sum(c) / len(c), 2), "gain_pts": round(100 * m, 2), "se_pts": round(100 * se, 2),
            "z": round(m / se, 2) if se else 0, "keep": 100 * m >= MIN and (m / se if se else 0) >= Z}
if __name__ == "__main__":
    split, controls, cands = sys.argv[1], sys.argv[2].split(","), sys.argv[3].split(",")
    for c in cands: print(json.dumps(compare(split, c, controls)))

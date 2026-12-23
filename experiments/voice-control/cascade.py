"""Join saved answers into small-then-big cascades. usage: cascade.py DEV_DIR/dev TEST_DIR/test   (settings come from dev only)"""
import json, sys
BIG = "qwen3.5-4b-p2"; SMALL = ["q35-0.8b-q8_0-p1", "q35-0.8b-q8_0-p2", "laya-0.4b-q8_0-d", "kev-0.8b-q8_0-e", "julia1-0.1b-q8_0-e"]
load = lambda pre, n: json.load(open(f"{pre}-{n}.json"))
top = lambda o: max(o["p"], key=o["p"].get); conf = lambda o: max(o["p"].values())
def score(gold, lab, ms):
    d = sorted(ms); n = len(gold)
    return {"right": sum(a == b for a, b in zip(gold, lab)), "n": n, "wrong_actions": sum(g in "TX" and l in "NC" for g, l in zip(gold, lab)),
            "missed": sum(g in "NC" and l in "TX" for g, l in zip(gold, lab)), "ms_mid": round(d[n // 2]), "ms_slow5": round(d[int(n * .95)])}
def cascade(sm, bg, cut, ru=None):
    """accept the small answer above the cut-off (and, with rules, only if they agree); otherwise pay for both"""
    ok = [conf(s) >= cut and (ru is None or top(s) == top(r)) for s, r in zip(sm, ru or sm)]
    return [top(s) if k else top(b) for s, b, k in zip(sm, bg, ok)], [s["ms"] + (0 if k else b["ms"]) for s, b, k in zip(sm, bg, ok)], sum(ok) / len(ok)
def pick(pre, name, rules):
    sm, bg = load(pre, name), load(pre, BIG); ru = load(pre, "rules") if rules else None; gold = [x["gold"] for x in bg]
    need = score(gold, map(top, bg), [0] * len(bg))["right"] - 0.01 * len(bg)
    for cut in sorted({0.0} | {conf(s) for s in sm}) + [1.01]:
        lab, ms, share = cascade(sm, bg, cut, ru); r = score(gold, lab, ms)
        if r["right"] >= need: return cut, share, r
if __name__ == "__main__":
    pre = sys.argv[1]; bg = load(pre, BIG); gold = [x["gold"] for x in bg]
    for n in ["rules"] + SMALL + [BIG]: o = load(pre, n); print(f"{n:22}", score(gold, list(map(top, o)), [x["ms"] for x in o]))
    for n in SMALL:
        for rules in (False, True):
            cut, share, r = pick(pre, n, rules); print(f"{n:22} rules={rules!s:5} cut {cut:.3f} small answers {share:.0%}", r)

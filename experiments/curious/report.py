"""usage: python report.py results.jsonl"""
import json, math, sys
from collections import defaultdict
BAD = json.load(open(__file__.replace("report.py", "unscorable.json")))   # tasks whose reference answer cannot be compared fairly (unordered or special objects)
R = [r for r in (json.loads(l) for l in open(sys.argv[1])) if r["id"] not in BAD]; D = defaultdict(dict)
for r in R: D[r["arm"]][r["id"]] = r
def sign(b, c): n = b + c; return min(1, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n) if n else 1
for k in ("rule", "code", "all"):
    print(f"\n{k}: arm, right, of, tokens written per task, tokens read, tries, right if a random try were used, a right one was among the tries")
    for a, rs in D.items():
        q = [r for r in rs.values() if k in ("all", r["kind"])]; n = len(q)
        if not n: continue
        m = lambda f: sum(map(f, q)) / n
        print(f"  {a:8} {sum(r['win'] for r in q):3} {n:3}  {m(lambda r: r['used']):6.0f} {m(lambda r: r['read']):6.0f} {m(lambda r: len(r['tries'])):5.1f}  {sum(sum(t['hidden'] for t in r['tries'])/len(r['tries']) for r in q):5.1f} {sum(r['anywin'] for r in q):3}")
    q = [r for r in D["retry"].values() if k in ("all", r["kind"])]; print(f"  one normal answer {sum(r['first'] for r in q)}")
    for a, b in [("full", "retry"), ("ideas", "retry"), ("curious", "retry"), ("edit", "retry"), ("think", "retry"), ("full", "think"), ("full", "ideas")]:
        if a not in D or b not in D: continue
        i = [x for x in D[a] if x in D[b] and k in ("all", D[a][x]["kind"])]; w = sum(D[a][x]["win"] and not D[b][x]["win"] for x in i); l = sum(D[b][x]["win"] and not D[a][x]["win"] for x in i)
        print(f"  {a} vs {b}: only {a} right {w}, only {b} right {l}, p={sign(w, l):.3f}")
    w = sum(r["win"] and not r["first"] for r in q); l = sum(r["first"] and not r["win"] for r in q); print(f"  retry vs one normal answer: {w} / {l}, p={sign(w, l):.4f}")

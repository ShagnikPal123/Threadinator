"""Blind judging. usage: judge.py list|mark|score answers.jsonl verdicts.json ["numbers of the right answers"]
list prints every different answer once, shuffled, without its method: question | right answer | given answer."""
import os, sys, json, random, collections, math
R = [json.loads(l) for l in open(sys.argv[2])]
no = lambda a: "not mentioned" in a.lower()
items = sorted({(r["id"], r["out"]) for r in R if r["cat"] != 5 and not no(r["out"])}); random.Random(1).shuffle(items)
Q = {r["id"]: r for r in R}
J = sys.argv[3]; old = {tuple(k): v for k, v in json.load(open(J))} if os.path.exists(J) else {}
todo = [x for x in items if x not in old]
if sys.argv[1] == "list":
    for i, (q, a) in enumerate(todo): print(f"{i} {Q[q]['q']} | {Q[q]['a']} | {a}".replace("\n", " "))
    sys.exit()
if sys.argv[1] == "mark":                              # numbers of the right ones; everything else listed is wrong
    y = {int(x) for x in sys.argv[4].split()}; assert max(y) < len(todo)
    json.dump([[k, v] for k, v in old.items()] + [[k, i in y] for i, k in enumerate(todo)], open(J, "w"), indent=0); sys.exit()
assert not todo, f"{len(todo)} answers not judged yet"; ok = old
S = collections.defaultdict(dict)
for r in R: S[r["m"]][r["id"]] = no(r["out"]) if r["cat"] == 5 else ok.get((r["id"], r["out"]), False)
cat = {q: r["cat"] for q, r in Q.items()}; name = {4: "one fact", 1: "several facts", 2: "dates", 5: "trick"}
real = [q for q in cat if cat[q] != 5]
for m, s in S.items():
    if len(s) < 160: print(m, "incomplete", len(s)); continue
    rr = [r for r in R if r["m"] == m]
    print(f"{m:9s} right {sum(s[q] for q in real):3d}/120 | " + ", ".join(f"{n} {sum(s[q] for q in cat if cat[q] == c)}/40" for c, n in name.items()) +
          f" | prompt tokens, median {sorted(r['prompt'] for r in rr)[80]}, max {max(r['prompt'] for r in rr)}")
def p(a, b):                                           # exact paired (McNemar) test
    x = sum(S[a][q] and not S[b][q] for q in real); y = sum(S[b][q] and not S[a][q] for q in real); n = x + y
    return x, y, min(1, 2 * sum(math.comb(n, k) for k in range(min(x, y) + 1)) / 2 ** n) if n else 1
M = [m for m in S if len(S[m]) == 160]
for i, a in enumerate(M):
    for b in M[i + 1:]: x, y, z = p(a, b); print(f"{a} only right {x}, {b} only right {y}, p = {z:.2g}")

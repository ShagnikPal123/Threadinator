"""The table in README.md. A win = every hidden test AND the task's three original examples pass, the same for every method. usage: python final.py"""
import json, math, os
from sandbox import run
os.chdir(os.path.dirname(os.path.abspath(__file__)))
T = {t["id"]: t for t in json.load(open("tasks-test.json"))}; A = {}
for f in ("results-coding.jsonl", "results-retry3.jsonl"):
    for r in map(json.loads, open(f)):
        if r["id"] in T: A.setdefault(r["arm"], {})[r["id"]] = r
good = {}
def ok(i, x):
    k = (i, x["code"])
    if k not in good: good[k] = x["hidden"] and run(x["code"], None, [], T[i]["shown_assert"]) is True
    return good[k]
pick = lambda r: next((x for x in r["tries"] if x["shown"]), r["tries"][-1])
W = {a: {i: ok(i, pick(r)) for i, r in d.items()} for a, d in A.items() if a != "ideas"}
F = {a: {i: r["shown"] and not W[a][i] for i, r in A[a].items()} for a in W}
W["one"] = {i: ok(i, r["tries"][0]) for i, r in A["retry"].items()}; F["one"] = {i: not w for i, w in W["one"].items()}
def pair(X, a, b):
    ids = [i for i in X[a] if i in X[b]]; w = sum(X[a][i] and not X[b][i] for i in ids); l = sum(X[b][i] and not X[a][i] for i in ids); n = w + l
    return w, l, round(min(1, 2 * sum(math.comb(n, k) for k in range(min(w, l) + 1)) / 2 ** n), 4) if n else 1
common = set(W["think"]) & set(W["curious"]) & set(W["full"])
for a in ("one", "retry", "edit", "full", "retry3", "curious", "think"):
    d = A.get(a, {}); print(f"{a:8} right {sum(W[a].values()):3} of {len(W[a]):3} | wrong but passed the checker {sum(F[a].values()) if a != 'one' else '-':>3} | tokens {sum(r['used'] for r in d.values()) / max(1, len(d)):4.0f} | on the {len(common)} tasks every method ran: {sum(W[a][i] for i in common)}")
for a, b in [("retry", "one"), ("full", "retry"), ("edit", "retry"), ("retry3", "retry"), ("curious", "retry"), ("think", "retry"), ("think", "one"), ("full", "one"), ("edit", "one")]: print(f"{a} vs {b}: only {a} right, only {b} right, p =", *pair(W, a, b))
print("fooled checker, retry vs retry3:", *pair(F, "retry", "retry3"))

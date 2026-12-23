"""When recall was wrong: was the needed message missing, or there but misread? usage: why.py locomo10.json vec.npz answers.jsonl verdicts.json"""
import sys, json, collections, numpy as np, data, recall
Z = np.load(sys.argv[2]); V = {tuple(k): v for k, v in json.load(open(sys.argv[4]))}; R = [json.loads(l) for l in open(sys.argv[3])]
C = {s: recall.Chat(t, Z[s + "/t"]) for s, t, _ in data.locomo(sys.argv[1])}; T = collections.Counter()
for r in R:
    if r["m"] != "recall" or r["cat"] == 5: continue
    s, k = r["id"].split("/"); ch = C[s]; b = ch.recent(1024); g = set(ch.pick(r["q"], 1024, b, 2, Z[s + "/q"][int(k)]))
    T[{4: "one", 1: "several", 2: "dates"}[r["cat"]], "found" if all(e >= b or e in g for e in r["ev"]) else "missing", "right" if V.get((r["id"], r["out"])) else "wrong"] += 1
for k, v in sorted(T.items()): print(*k, v)

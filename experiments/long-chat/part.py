"""Same scores on the chats that every method finished. usage: part.py answers.jsonl verdicts.json"""
import sys, json, collections
R = [json.loads(l) for l in open(sys.argv[1])]; V = {tuple(k): v for k, v in json.load(open(sys.argv[2]))}
no = lambda a: "not mentioned" in a.lower(); T = collections.defaultdict(lambda: [0, 0, 0, 0])
for r in R:
    t = T[r["id"].split("/")[0], r["m"]]
    if r["cat"] == 5: t[2] += no(r["out"]); t[3] += 1
    else: t[0] += V.get((r["id"], r["out"]), False); t[1] += 1
for k, t in sorted(T.items()): print(*k, f"right {t[0]}/{t[1]}, trick {t[2]}/{t[3]}")

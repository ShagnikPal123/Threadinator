"""Words only, meaning only, or both? Share of questions whose needed messages are all in the budget. usage: choose.py locomo10.json vec.npz"""
import sys, numpy as np, collections, data, recall
Z = np.load(sys.argv[2]); r = collections.defaultdict(list)
for sid, turns, qa in data.locomo(sys.argv[1]):
    ch = recall.Chat(turns, Z[sid + "/t"]); b = ch.recent(1024); w = "dev" if sid in ("conv-26", "conv-30") else "rest"
    for q, v in zip(qa, Z[sid + "/q"]):
        if not q["ev"] or q["cat"] == 5: continue
        for near in (0, 1, 2):
            for m in ("words", "meaning", "both"):
                if m == "meaning": k, ch.rank = ch.rank, lambda q, qv: ch.meaning(qv)
                g = set(ch.pick(q["q"], 1024, b, near, None if m == "words" else v))
                if m == "meaning": del ch.rank
                r[w, m, near].append(all(e >= b or e in g for e in q["ev"]))
for k, v in sorted(r.items()): print(k, f"{100*np.mean(v):.1f}% n={len(v)}")

"""No AI model: how often do the right old messages end up in the budget? usage: python find.py locomo10.json longmemeval_s.json"""
import sys, collections, data, recall
def row(name, r): print(f"{name:46s}" + "  ".join(f"{k}:{100*sum(v)/len(v):5.1f}% (n={len(v)})" for k, v in sorted(r.items())))
L = list(data.locomo(sys.argv[1]))
for total in (1024, 2048, 4096):
    for near in (0, 1, 2):
        r = collections.defaultdict(list); c = collections.defaultdict(list)
        for sid, turns, qa in L:
            ch = recall.Chat(turns); b = ch.recent(total // 2); b2 = ch.recent(total)
            for q in qa:
                if not q["ev"] or q["cat"] == 5: continue
                g = set(ch.pick(q["q"], total // 2, b, near)); k = "dev" if sid in ("conv-26", "conv-30") else "test"
                r[k].append(all(e >= b or e in g for e in q["ev"])); c[k].append(all(e >= b2 for e in q["ev"]))
        if near == 0: row(f"LoCoMo {total} cut-off only", c)
        row(f"LoCoMo {total} recall, neighbours {near}", r)

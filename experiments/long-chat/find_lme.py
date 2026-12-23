"""Same check on LongMemEval-S (about 120,000 tokens per chat). usage: python find_lme.py longmemeval_s.json [start step]
Long messages are cut into passages of about 120 tokens first, so one long answer cannot eat the budget."""
import sys, re, collections, data, recall
def split(turns, ev, size=480):
    out, e2, ev = [], [], set(ev)
    for i, (d, s, x) in enumerate(turns):
        buf = ""; parts = []
        for p in re.split(r"(?<=[.!?\n])\s+", x):
            if buf and len(buf) + len(p) > size: parts.append(buf); buf = ""
            buf = (buf + " " + p).strip()
        parts.append(buf); first = len(out)
        out += [(d, s, p) for p in parts]
        if i in ev: e2.append(range(first, len(out)))
    return out, e2
if __name__ == "__main__":
    a, step = int(sys.argv[2]), int(sys.argv[3]); r = collections.defaultdict(list); u = t = 0
    for x, turns, ev in list(data.longmemeval(sys.argv[1]))[a::step]:
        u += sum(len(q[2]) for q in turns if q[1] == "User"); t += sum(len(q[2]) for q in turns)
        if not ev: continue
        turns, ev = split(turns, ev); ch = recall.Chat(turns); 
        for total in (2048, 4096, 8192):
            b = ch.recent(total // 2); g = set(ch.pick(x["question"], total // 2, b, 1))
            hit = [any(e >= b or e in g for e in s) for s in ev]
            r[total, "all"].append(all(hit)); r[total, "any"].append(any(hit))
            r[total, "cutoff all"].append(all(s[-1] >= ch.recent(total) for s in ev))
    print("user share of text %.3f" % (u / t), {str(k): (sum(v), len(v)) for k, v in r.items()}, flush=True)

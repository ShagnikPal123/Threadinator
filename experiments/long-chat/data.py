"""Load the two public chat test sets. usage: data.locomo(path), data.longmemeval(path)"""
import json, re
def locomo(path):
    for x in json.load(open(path)):
        c, turns, where = x["conversation"], [], {}
        for n in range(1, 60):
            for t in c.get(f"session_{n}", []) or []:
                where[t["dia_id"]] = len(turns)
                pic = f" [shares a photo: {t['blip_caption']}]" if t.get("blip_caption") else ""
                turns.append((c[f"session_{n}_date_time"], t["speaker"], t["text"] + pic))
        qa = []
        for k, q in enumerate(x["qa"]):
            ev = [where[e] for s in q.get("evidence", []) for e in re.findall(r"D\d+:\d+", s) if e in where]
            qa.append({"id": f"{x['sample_id']}/{k}", "q": q["question"], "a": str(q.get("answer", "")), "cat": q["category"], "ev": ev})
        yield x["sample_id"], turns, qa
def longmemeval(path):
    for x in json.load(open(path)):
        turns, ev = [], []
        for d, s in sorted(zip(x["haystack_dates"], x["haystack_sessions"]), key=lambda z: z[0]):
            for t in s:
                if t.get("has_answer"): ev.append(len(turns))
                turns.append((d, "User" if t["role"] == "user" else "Assistant", t["content"]))
        yield x, turns, ev

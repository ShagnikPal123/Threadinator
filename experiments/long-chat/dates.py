"""Write the real date behind words like "yesterday" or "last week", using the day the message was sent. No AI model.
usage as a test: python dates.py locomo10.json vec.npz out.jsonl URL   (40 date questions from the two practice chats, with and without)"""
import re, datetime as D
DAYS = "monday tuesday wednesday thursday friday saturday sunday".split()
NUM = {"a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6}
def day(d): return f"{d.day} {d:%B %Y}"
def months(d, n): k = d.year * 12 + d.month - 1 + n; return f"{D.date(k // 12, k % 12 + 1, 1):%B %Y}"
def sent(s): m = re.search(r"(\d+) (\w+),? (\d{4})", s); return D.datetime.strptime(" ".join(m.groups()), "%d %B %Y").date()
RULE = re.compile(r"\b(yesterday|last night|today|tonight|this morning|tomorrow|(?:last|this|next) (?:week|weekend|month|year|" + "|".join(DAYS) +
                  r")|(a|an|one|two|three|four|five|six|\d+) (day|week|month|year)s? ago)\b", re.I)
def meaning(w, d, n=None, unit=None):
    w = w.lower(); day1 = D.timedelta(1)
    if unit:
        n = NUM.get(n.lower()) or int(n)
        return {"day": lambda: day(d - n * day1), "week": lambda: "around " + day(d - 7 * n * day1), "month": lambda: "around " + months(d, -n), "year": lambda: str(d.year - n)}[unit.lower()]()
    if w in ("yesterday", "last night"): return day(d - day1)
    if w in ("today", "tonight", "this morning"): return day(d)
    if w == "tomorrow": return day(d + day1)
    a, b = w.split(); s = {"last": -1, "this": 0, "next": 1}[a]
    if b == "month": return months(d, s)
    if b == "year": return str(d.year + s)
    if b in ("week", "weekend"): return f"the {b} " + {-1: "before ", 0: "of ", 1: "after "}[s] + day(d)
    k = DAYS.index(b); back = (d.weekday() - k) % 7
    return day(d - (back or 7) * day1) if s < 0 else day(d + ((k - d.weekday()) % 7 or 7 * s) * day1)
def fill(text, sent_on):
    d = sent(sent_on); return RULE.sub(lambda m: f"{m[0]} [= {meaning(m[1], d, m[2], m[3])}]", text)
if __name__ == "__main__":
    s = "1:56 pm on 8 May, 2023"                       # a Monday
    for a, b in (("yesterday", "7 May 2023"), ("last week", "the week before 8 May 2023"), ("last Friday", "5 May 2023"), ("last monday", "1 May 2023"), ("next month", "June 2023"),
                 ("two weeks ago", "around 24 April 2023"), ("last year", "2022"), ("next Friday", "12 May 2023"), ("last month", "April 2023"), ("3 days ago", "5 May 2023")):
        assert fill(a, s) == f"{a} [= {b}]", (a, fill(a, s))
    assert months(D.date(2023, 1, 5), -1) == "December 2022"; print("date rules ok", flush=True)
    import sys, json, random, time, numpy, data, recall, ask
    path, vec, out, url = sys.argv[1:]; Z = numpy.load(vec); f = open(out, "a"); rnd = random.Random(7)
    for sid, turns, qa in data.locomo(path):
        if sid not in ask.DEV: continue
        plain = recall.Chat(turns, Z[sid + "/t"]); full = recall.Chat([(d, s, fill(x, d)) for d, s, x in turns], Z[sid + "/t"])
        for m, ch in (("recall", plain), ("recall+dates", full)):
            for q in random.Random(7).sample([q for q in qa if q["cat"] == 2 and q["ev"]], 20):
                r = plain.recent(1024); idx = plain.pick(q["q"], 1024, r, 2, Z[sid + "/q"][int(q["id"].split("/")[1])])   # same messages for both
                h = "LATEST MESSAGES:\n" + ch.show(range(r, len(turns))) + "\n\nOLDER MESSAGES THAT MAY MATTER, WORD FOR WORD:\n" + ch.show(idx)
                a, p, t = ask.call(url, [{"role": "system", "content": ask.SYS}, {"role": "user", "content": h + "\n\nQUESTION: " + q["q"]}], 40)
                f.write(json.dumps({**q, "m": m, "out": a, "prompt": p}) + "\n"); f.flush()

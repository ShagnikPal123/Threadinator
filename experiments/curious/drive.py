"""First version of "wanting something": the model invents claims about whole numbers, code tests them, and what surprised it decides what it looks at next.
usage: python drive.py out.jsonl [rounds] [seeds]      Off switch: create a file named STOP next to this script.
  asked    told to invent a claim, every time from scratch
  notebook also sees its earlier claims and what the test said
  drive    (failed, kept for the record) notebook + follows its biggest surprise, and leaves a topic when three rounds in a row bring none
  topics, want   version 2, see life2
The drive only picks what to think about. Code runs with no network and no access to files, and the round limit is set by the person."""
import json, os, random, re, sys
from concurrent.futures import ThreadPoolExecutor
from explore import ask, PLAIN, CURIOUS
from sandbox import run
HERE = os.path.dirname(os.path.abspath(__file__)); TOP = 300; ARMS = os.environ.get("ARMS", "asked notebook drive topics want").split()
TOPIC = ["divisors", "digit sums", "primes", "squares", "powers of two", "remainders", "triangular numbers", "Fibonacci numbers", "reversing digits", "binary digits", "sums of two squares", "factorials"]
FORM = "\n\nReply with a Python function `claim(n)` that returns True when the claim holds for n, in one short ```python block, with the claim in words as a comment on its first line. After the block write `I expect: TRUE` if you think it holds for every n from 1 to 300, or `I expect: FALSE`."
def round_(arm, book, rnd, seed):
    ask_ = "Invent a new claim about whole numbers n that could be true or false for every n."
    if arm != "asked" and book: ask_ += "\nYour notebook so far (do not repeat these):\n" + "\n".join(f"- {b['say']} -> {b['result']}" for b in book[-6:])
    if arm == "drive":
        s = [b for b in book[-8:] if b["surprise"]]
        if s and any(b["surprise"] for b in book[-3:]): ask_ += f"\nWhat surprised you most: {s[-1]['say']} -> {s[-1]['result']}, and you expected {s[-1]['expect']}. Follow that. Why did it happen? Make a sharper claim that explains it."
        elif len(book) >= 3: ask_ += f"\nNothing has surprised you lately. Leave this topic and look at {random.Random(seed * 100 + rnd).choice(TOPIC)}."
    a, used, _ = ask(CURIOUS if arm == "drive" else PLAIN, ask_ + FORM, 320, seed * 1000 + rnd)
    return judge(a, used, arm, seed, rnd)
def judge(a, used, arm, seed, rnd):
    m = re.search(r"```(?:python)?\s*\n(.*?)```", a, re.S); c = re.sub(r"(?im)^\W*I expect.*$", "", m[1]).strip() if m else ""; e = re.search(r"I expect:\W*(TRUE|FALSE)", a, re.I); expect = e[1].upper() if e else ""
    say = next((x.split("#", 1)[1].strip() for x in c.split("\n") if "#" in x), c.split("\n")[0])[:140]
    r = run(c, "claim", [[n] for n in range(1, TOP + 1)]) if c and expect else None
    if not r or any(g[0] == "error" or g[1] not in ("True", "False") for g in r): return dict(arm=arm, seed=seed, round=rnd, ok=False, code=c, say=say, result="did not run", surprise=False, expect=expect, used=used, first=None, bits="")
    bits = "".join("1" if g[1] == "True" else "0" for g in r); first = bits.find("0") + 1
    return dict(arm=arm, seed=seed, round=rnd, ok=True, code=c, say=say, expect=expect, first=first, bits=bits, result=f"fails first at n={first}, true for {bits.count('1')} of {TOP}" if first else f"held for every n up to {TOP}", surprise=(expect == "TRUE") != (first == 0), used=used)
PAIR = [f"{a} and {b}" for i, a in enumerate(TOPIC) for b in TOPIC[i + 1:]]
def life2(arm, seed, rounds):
    """Version 2: the wanting lives in the program, not in the prompt. The model never sees its whole notebook, because it copies it.
    topics    the program deals a random topic pair each round
    want      the program keeps a score of what surprised it per topic, goes back to surprising topics, tires of a topic that repeats, and shows only the one surprise it is chasing"""
    R, book, seen, joy = random.Random(seed), [], set(), {t: 1.0 for t in TOPIC}
    for i in range(rounds):
        if os.path.exists(HERE + "/STOP"): break
        if arm == "topics": pair = R.choice(PAIR); extra = ""
        else:
            pair = max(R.sample(PAIR, 12), key=lambda p: sum(joy[t] for t in p.split(" and ")) + R.random())
            hot = [r for r in book[-6:] if r["surprise"] and r["new"] and set(r["pair"].split(" and ")) & set(pair.split(" and "))]
            extra = f"\nSomething that surprised you: {hot[-1]['say']} -> {hot[-1]['result']}. Look for the reason, or for where else it happens." if hot else ""
        a_, used, _ = ask(PLAIN, f"Invent a new claim about whole numbers n that could be true or false for every n. It must be about {pair}." + extra + FORM, 320, seed * 1000 + i)
        r = judge(a_, used, arm, seed, i); r["pair"] = pair; r["new"] = r["ok"] and r["bits"] not in seen; seen.add(r["bits"]); book.append(r)
        for t in pair.split(" and "):
            if t in joy: joy[t] = joy[t] * 0.7 + (1.5 if r["surprise"] and r["new"] else 0.3 if r["new"] else 0) * 0.5
    return book
def life(arm, seed, rounds):
    book = []
    for i in range(rounds):
        if os.path.exists(HERE + "/STOP"): break
        book.append(round_(arm, book, i, seed))
    return book
if __name__ == "__main__":
    n, seeds = int((sys.argv + [40])[2]), int((sys.argv + [0, 3])[3]) if len(sys.argv) > 3 else 3
    S0 = int(os.environ.get("SEED", 1)); J = [(a, s) for s in range(S0, S0 + seeds) for a in ARMS]
    B = list(ThreadPoolExecutor(9).map(lambda j: (life2 if j[0] in ("topics", "want") else life)(*j, n), J))
    with open(sys.argv[1], "w") as f: [f.write(json.dumps(r) + "\n") for b in B for r in b]
    for a in ARMS:
        q = [r for b in B for r in b if r["arm"] == a]; ok = [r for r in q if r["ok"]]
        print(f"{a}: rounds {len(q)}, ran {len(ok)}, different behaviours {len({(r['seed'], r['bits']) for r in ok})}, held to {TOP}: {sum(r['first'] == 0 for r in ok)}, always false {sum('1' not in r['bits'] for r in ok)}, surprises {sum(r['surprise'] for r in ok)}, broke only after n=10: {sum(r['first'] > 10 for r in ok)}, tokens {sum(r['used'] for r in q)}")

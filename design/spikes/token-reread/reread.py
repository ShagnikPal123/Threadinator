"""Counts how many tokens a model must read in one long coding session, with and without reuse.
Needs a running llama-server. Token counts do not depend on how clever the model is, so a tiny one is fine.
Usage: python reread.py URL MODEL KEY [A B C D E]"""
import json, random, sys, urllib.request
url, model, key = sys.argv[1:4]
WORDS = "the file parser reads each line then checks value list error return test name path code fix add new old small".split()

def text(n, seed):
    r = random.Random(seed)
    return " ".join(r.choice(WORDS) for _ in range(n))

def ask(messages, reuse):
    body = {"model": model, "messages": messages, "max_tokens": 1, "cache_prompt": reuse}
    req = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json", "Authorization": "Bearer " + key})
    t = json.load(urllib.request.urlopen(req, timeout=60))["timings"]
    return t["prompt_n"], t["cache_n"]

def session(start, step, turns, reuse, clock=False):
    """start: instruction words. step: words added per turn. clock: a changing line at the very top."""
    log, read, skipped = [], 0, 0
    for i in range(turns):
        log.append({"role": "user", "content": text(step, i)})
        top = (f"Time {i:04d}. " if clock else "") + text(start, "s")
        n, c = ask([{"role": "system", "content": top}] + log, reuse)
        log.append({"role": "assistant", "content": "ok"})
        read, skipped = read + n, skipped + c
    return read, skipped

only = sys.argv[4:]
for name, args in {
    "A everything read again every turn": (2300, 600, 40, False),
    "B same session, reuse on": (2300, 600, 40, True),
    "C reuse on, but the time is written at the top": (2300, 600, 40, True, True),
    "D as A, with 16,200 tokens of instructions": (16200, 600, 40, False),
    "E as B, with search results in place of whole files (600 to 150 per turn)": (2300, 150, 40, True),
}.items():
    if only and name[0] not in only:
        continue
    r, s = session(*args)
    print(f"{name}: read {r:,}, reused {s:,}", flush=True)

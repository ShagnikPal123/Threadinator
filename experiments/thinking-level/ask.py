"""Asks the model every task at the given levels and saves each answer. Can be stopped and started again.
usage: python ask.py tasks.json answers.jsonl practice|final "none:0 short:0 medium:0 top:0" [workers] [only.json]
A level is how many thinking tokens are allowed. "none" switches thinking off. The number after ":" is the try (another seed).
only.json: {"level:try": [task ids]} to run a level only on some tasks."""
import json, os, random, sys, threading, time, urllib.request, zlib
from concurrent.futures import ThreadPoolExecutor
LEVEL = dict(none=0, short=512, medium=2048, top=8192)
# the settings Qwen used for its own scores (model card, 2026-12-22)
SAMPLE = {True: dict(temperature=0.6, top_p=0.95, presence_penalty=1.5), False: dict(temperature=0.7, top_p=0.8, presence_penalty=1.5)}
END = "\n\nI have used my thinking time, so I will give the solution now.\n"
def ask(t, lv, k, port=8079):
    b = dict(messages=[dict(role="user", content=t["prompt"])], **SAMPLE[lv != 'none'], min_p=0.0, top_k=20, max_tokens=LEVEL[lv] + 2048, seed=zlib.crc32(f"{t['id']}|{lv}|{k}".encode()) & 0x7fffffff,
             chat_template_kwargs=dict(enable_thinking=lv != "none"))
    if lv != "none": b |= dict(thinking_budget_tokens=LEVEL[lv], reasoning_budget_message=END)
    r = json.load(urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(b).encode(), {"Content-Type": "application/json"}), timeout=7000))
    c = r["choices"][0]; m = c["message"]
    return dict(id=t["id"], level=lv, k=k, text=m.get("content") or "", think=m.get("reasoning_content") or "", out=r["usage"]["completion_tokens"], read=r["usage"]["prompt_tokens"], end=c["finish_reason"], ms=r["timings"]["predicted_ms"])
if __name__ == "__main__":
    T = [t for t in json.load(open(sys.argv[1])) if t["split"] == sys.argv[3]]; out = sys.argv[2]; W = int(sys.argv[5]) if len(sys.argv) > 5 else 16
    only = json.load(open(sys.argv[6])) if len(sys.argv) > 6 else {}
    done = {(a["id"], a["level"], a["k"]) for a in map(json.loads, open(out))} if os.path.exists(out) else set()
    J = [(t, lv, int(k)) for s in sys.argv[4].split() for lv, k in [s.split(":")] for t in T if t["id"] in only.get(s, [x["id"] for x in T]) and (t["id"], lv, int(k)) not in done]
    random.Random(1).shuffle(J); J.sort(key=lambda j: -LEVEL[j[1]]); lock = threading.Lock(); n = [0, 0]; t0 = time.time()
    def go(j):
        a = ask(*j)
        with lock:
            open(out, "a").write(json.dumps(a) + "\n"); n[0] += 1; n[1] += a["out"]
            if n[0] % 10 == 0 or n[0] == len(J): print(f"{n[0]}/{len(J)} answers, {n[1]} tokens, {time.time() - t0:.0f} s", flush=True)
    with ThreadPoolExecutor(W) as p: list(p.map(go, J))

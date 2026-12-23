"""Score one model on labelled speech pieces. usage: label.py PORT FILE OUT [prompt 1|2|3]   1 = no examples, 2 = 8 examples, 3 = 8 examples and thinking skipped by force
Needs a running llama-server (one slot). Saves the four label chances and the delay for every piece."""
import json, math, sys, time, urllib.request
PORT = FILE = OUT = ""; P = 2
WORDS = {"N": "NEW", "C": "CHANGE", "T": "CHAT", "X": "IGNORE"}
RULES = """You listen to a person who is using their computer by voice while a job may be running. Other people may be in the room. Decide what the latest piece of speech is.
NEW: a separate job for the computer to start.
CHANGE: corrects, adds to, pauses, resumes or stops the running job, or gives feedback on it.
CHAT: a question or remark for the assistant. It should be answered, and the running job stays as it is.
IGNORE: not for the computer. The person is talking to someone else, on the phone, or thinking aloud.
A sentence that sounds like an order is still IGNORE when it is meant for a person in the room.
Answer with one word: NEW, CHANGE, CHAT or IGNORE."""
SHOTS = [("(none)", [], "open the notes from monday", "N"),
 ("open the notes from monday", ["open the notes from monday"], "no wait the ones from friday", "C"),
 ("write to sam about the rent", ["write to sam about the rent"], "can you pass me the salt", "X"),
 ("write to sam about the rent", ["write to sam about the rent", "can you pass me the salt"], "how do you spell receipt", "T"),
 ("build the project", ["build the project"], "i'm so tired today", "X"),
 ("build the project", ["build the project", "i'm so tired today"], "put on some jazz", "N"),
 ("find a red jacket in my size", ["find a red jacket in my size"], "that one is too expensive", "C"),
 ("find a red jacket in my size", ["find a red jacket in my size", "that one is too expensive"], "tell him i'll call back", "X")]
def ask(job, past, text):
    return f"Running job: {job}\nSpeech before: {' | '.join(past[-4:]) or '(none)'}\nLatest piece: {text}"
def post(path, body):
    r = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(r, timeout=300))
def prompt(job, past, text):
    m = [{"role": "system", "content": RULES}]
    if P >= 2:
        for j, h, t, l in SHOTS: m += [{"role": "user", "content": ask(j, h, t)}, {"role": "assistant", "content": WORDS[l]}]
    m.append({"role": "user", "content": ask(job, past, text)})
    kw = {"enable_thinking": False}
    if P == 3:  # for models whose thinking has no off switch: start the answer for it, right where a finished answer would begin
        r = post("/apply-template", {"messages": m + [{"role": "assistant", "content": "NEW"}], "chat_template_kwargs": {**kw, "reasoning_effort": "low"}})["prompt"]
        return r[:r.rindex("NEW")]
    return post("/apply-template", {"messages": m, "chat_template_kwargs": kw})["prompt"]
def pieces(f):
    for line in open(f):
        line = line.strip()
        if not line: continue
        if line[0] == "#": s, job, past = line[2:].split()[0], "(none)", []; continue
        l, t = line.split("|", 1)
        yield s, job, list(past), t, l
        if l == "N": job = t
        if l == "C": job += "; " + t
        past.append(t)
def main():
    global PORT, FILE, OUT, P
    PORT, FILE, OUT = sys.argv[1:4]; P = int((sys.argv[4:] or ["2"])[0])
    first = {k: post("/tokenize", {"content": w})["tokens"][0] for k, w in WORDS.items()}
    assert len(set(first.values())) == 4, first
    # keep the fixed start in memory: read it once, save it, and load it before every piece
    a, b = prompt("(none)", [], "aaa"), prompt("zebra", ["q"], "bbb"); n = next(i for i in range(len(a)) if a[i] != b[i])
    start = a[:a.rfind("Running job:", 0, n + 20)]
    post("/completion", {"prompt": start, "n_predict": 0, "cache_prompt": True}); post("/slots/0?action=save", {"filename": "start.bin"})
    print("prompt ends with:", repr(prompt("(none)", [], "aaa")[-160:]))
    out = []
    for i, (s, job, past, t, gold) in enumerate(pieces(FILE)):
        p = prompt(job, past, t); assert p.startswith(start); t0 = time.perf_counter()
        post("/slots/0?action=restore", {"filename": "start.bin"})
        r = post("/completion", {"prompt": p, "n_predict": 1, "n_probs": 200, "temperature": 0, "cache_prompt": True})
        ms = 1000 * (time.perf_counter() - t0)
        top = {x["id"]: x["logprob"] for x in r["completion_probabilities"][0]["top_logprobs"]}
        e = {k: math.exp(top.get(v, -30)) for k, v in first.items()}; z = sum(e.values()) or 1
        out.append({"s": s, "text": t, "gold": gold, "p": {k: v / z for k, v in e.items()}, "mass": z, "ms": ms, "read": r["timings"]["prompt_n"]})
    json.dump(out, open(OUT, "w"))
    ok = sum(max(o["p"], key=o["p"].get) == o["gold"] for o in out); d = sorted(o["ms"] for o in out)
    print(OUT, f"right {ok}/{len(out)}  middle delay {d[len(d)//2]:.0f} ms  tokens read {sorted(o['read'] for o in out)[len(out)//2]}  label share {min(o['mass'] for o in out):.2f}")
if __name__ == "__main__": main()

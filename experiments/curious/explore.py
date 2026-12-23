"""One local model, six ways to spend the same number of generated words (tokens) on a task.
usage: python explore.py tasks.json results.jsonl SPLIT [seconds]   (llama-server must listen on 127.0.0.1:8078; the run resumes where it stopped)
  think    one answer with the model's own thinking on. If thinking is still going near the limit it is closed and the answer is asked for
  retry    the same plain question again and again until the checker passes (its first try is "one normal answer")
  curious  retry, with a curious-personality system prompt
  ideas    one plain try; if it fails, list 6 different ideas (some unlikely), then try each one fresh
  edit     draft, then edit: each pass sees its own last answer and what the checker said, and improves it
  full     ideas + curious personality + a short note of what already failed
The checker only runs the examples the task itself shows. Hidden tests are used only to score, afterwards."""
import http.client, json, os, random, re, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
from sandbox import run, eq
BUDGET, TRY, TEMP, PORT = 1000, 300, 0.8, int(os.environ.get("PORT", 8078))
ARMS = os.environ.get("ARMS", "think retry edit curious ideas full").split()
PLAIN = "You are a helpful assistant."
CURIOUS = ("You are curious and you enjoy not knowing the answer yet. Your first idea is usually the ordinary one, so you hold it loosely. "
           "You look for the detail that does not fit, wonder what else could explain it, and prefer a strange idea that survives a test over a familiar one that does not. "
           "Being wrong is useful to you, because it rules something out. You never claim something works before it has been checked.")
END = {"rule": "\n\nReply with one short ```python code block and nothing else.",   # with room to think aloud, this small model rambled past its limit on puzzles
       "code": "\n\nThink it through in two or three sentences, then give the function in one ```python code block."}
def post(d):
    for i in range(30):   # wait and ask again if the server restarts
        try: return json.load(urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{PORT}/completion", json.dumps(d).encode(), {"Content-Type": "application/json"}), timeout=900))
        except (OSError, http.client.HTTPException): time.sleep(3)
    raise RuntimeError("no server")
def ask(sys_p, user, n, seed, think=False, more=""):
    p = f"<|im_start|>system\n{sys_p}<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n" + ("<think>\n" if think else "<think>\n\n</think>\n\n") + more
    r = post(dict(prompt=p, n_predict=n, temperature=TEMP, top_p=0.95, top_k=20, seed=seed, cache_prompt=True))
    return r["content"], r["tokens_predicted"], r["tokens_evaluated"]
def code(t):
    m = re.findall(r"```(?:python)?\s*\n(.*?)(?:```|$)", t, re.S); return (m[-1] if m else t).strip()
def check(t, c):
    """(passes the shown examples, one-line reason)"""
    if t["kind"] == "code": ok = run(c, None, [], t["shown_assert"]) is True; return ok, "" if ok else f"failed `{t['shown_assert']}`"[:200]
    r = run(c, "f", [i for i, _ in t["shown"]])
    if r is None: return False, "the code did not run"
    for (i, w), g in zip(t["shown"], r):
        if g[0] == "error": return False, f"crashed with {g[1]} on f({i[0]})"
        if not eq(g[1], w): return False, f"f({i[0]}) gave {g[1][:80]} but should be {w}"
    return True, ""
def score(t, c):
    r = run(c, t["entry"], [i for i, _ in t["hidden"]]); return bool(r) and all(g[0] == "ok" and eq(g[1], w) for g, (_, w) in zip(r, t["hidden"]))
def solve(t, arm, seed):
    used = read = 0; tries = []; ideas = []; dead = []; t0 = time.time(); S = CURIOUS if arm in ("curious", "full") else PLAIN; E = END[t["kind"]]; Q = t["prompt"] + E; listed = False
    def go(user, n, **k):
        nonlocal used, read
        a, g, e = ask(S, user, n, seed * 1000 + len(tries) + 500 * listed, **k); used += g; read += e; return a
    if arm == "think":
        a = go(Q, BUDGET - TRY, think=True)
        if "</think>" in a and "```" in a.split("</think>")[1] and a.count("```") % 2 == 0: c = code(a.split("</think>")[1])
        else: c = code(go(Q, min(TRY, BUDGET - used), think=True, more=a if "</think>" in a else a + "\n</think>\n\n").join([a.split("</think>")[1] if "</think>" in a else "", ""]))
        tries.append(dict(code=c, shown=check(t, c)[0], hidden=score(t, c), idea=""))
    while arm != "think" and BUDGET - used >= 60:
        idea = ""; q = Q
        if arm in ("ideas", "full") and tries:
            if not ideas and not listed:
                listed = True
                a = go(t["prompt"] + (f"\n\nOne attempt already failed: {dead[-1]}" if arm == "full" else "") + "\n\nDo not solve it yet. List 6 clearly different ideas for " + ("what the rule could be" if t["kind"] == "rule" else "how to read or solve this") + ", one short line each, numbered. Make the last 3 ideas that most people would not think of.", 220)
                ideas = [re.sub(r"\*\*", "", x).strip()[:200] for x in re.findall(r"^\s*\d+[.)]\s*(.+)$", a, re.M)][:6]
            if ideas:
                idea = ideas.pop(0); q = t["prompt"] + f"\n\nIdea to try: {idea}\nIf the idea is close but not exact, adjust it until it fits every example."
                if arm == "full" and dead: q += "\nAlready tried and wrong:\n" + "\n".join("- " + x for x in dead[-3:])
                q += E
        if arm == "edit" and tries: q = t["prompt"] + f"\n\nYour last answer:\n```python\n{tries[-1]['code']}\n```\nThe check said: {dead[-1]}\n\nEdit your answer to make it right." + E
        c = code(go(q, min(TRY, BUDGET - used))); ok, why = check(t, c)
        tries.append(dict(code=c, shown=ok, hidden=score(t, c), idea=idea)); dead.append(((idea + ": ") if idea else "") + why)
        if ok: break
    pick = next((x for x in tries if x["shown"]), tries[-1])
    return dict(id=t["id"], kind=t["kind"], arm=os.environ.get("TAG", arm), seed=seed, win=pick["hidden"], shown=pick["shown"], first=tries[0]["hidden"], anywin=any(x["hidden"] for x in tries), used=used, read=read, secs=round(time.time() - t0, 1), tries=tries)
if __name__ == "__main__":
    tasks, out, split = sys.argv[1:4]; stop = time.time() + float(sys.argv[4] if len(sys.argv) > 4 else 1e9)
    T = [t for t in json.load(open(tasks)) if t["split"] == split]
    for t in T: assert not (t["kind"] == "rule" and score(t, "def f(x): return x"))
    done = {(r["id"], r["arm"]) for r in map(json.loads, open(out))} if os.path.exists(out) else set()
    J = [(t, a) for t in T for a in ARMS if (t["id"], a) not in done]; print(len(J), "to do", flush=True)
    def job(j):
        if time.time() > stop: return
        r = solve(*j, seed=7)
        with open(out, "a") as f: f.write(json.dumps(r) + "\n")
    list(ThreadPoolExecutor(16).map(job, J)); print("left", len(J) - sum((t["id"], a) in {(r["id"], r["arm"]) for r in map(json.loads, open(out))} for t, a in J))

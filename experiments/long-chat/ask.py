"""Answer LoCoMo questions with different kinds of memory. usage: python ask.py locomo10.json vec.npz out.jsonl URL method[,method] [workers] [chat,chat]
vec.npz comes from embed.py. Old messages are ranked by words and meaning together (choose.py, practice chats)."""
import sys, json, random, urllib.request, time, os, threading, numpy, data, recall
from concurrent.futures import ThreadPoolExecutor
DEV = ("conv-26", "conv-30")
SYS = ("You answer questions about a long chat between two friends, using only the chat text given to you. "
       "Reply with the short answer only, a few words. For a question about when, give the date, worked out from the date of the message. "
       "If the text does not contain the answer, reply exactly: Not mentioned.")
def call(url, msgs, n, slot=-1):
    b = {"messages": msgs, "max_tokens": n, "temperature": 0, "cache_prompt": True, "id_slot": slot}
    r = json.load(urllib.request.urlopen(urllib.request.Request(url + "/v1/chat/completions", json.dumps(b).encode(), {"Content-Type": "application/json"}), timeout=3000))
    return r["choices"][0]["message"]["content"].strip(), r["usage"]["prompt_tokens"], r["timings"]
def sample(path):
    L = [x for x in data.locomo(path) if x[0] not in DEV]; rnd = random.Random(7)
    for sid, turns, qa in rnd.sample(L, 4):
        yield sid, turns, [q for c in (4, 1, 2, 5) for q in rnd.sample([q for q in qa if q["cat"] == c and (q["ev"] or c == 5)], 10)]
def summarise(url, ch, end, size, step=4096):
    """Rolling summary, the usual way: old summary + next piece of chat -> new summary."""
    s, i, log = "(nothing yet)", 0, []
    while i < end:
        j, used = i, 0
        while j < end and used < step: used += recall.cost(ch.line(j)); j += 1
        s, p, t = call(url, [{"role": "user", "content": f"Here is the summary so far of a long chat:\n{s}\n\nHere are the next messages:\n{ch.show(range(i, j))}\n\n"
            f"Write the new complete summary of the whole chat so far, at most {int(size*.7)} words. Keep names, dates, numbers, decisions, plans and small details that someone may ask about later. Only the summary."}], size)
        log.append((p, t["predicted_n"])); i = j
    return s, log
def big(ch): return "\n".join(ch.big)              # one summary per chat day, shipped with LoCoMo, written by a stronger model
def build(m, ch, q, S, qv):
    if m == "full": h = ch.show(range(len(ch.turns)))
    elif m == "cutoff": h = ch.show(range(ch.recent(2048), len(ch.turns)))
    elif m == "summary": h = f"SUMMARY OF THE EARLIER CHAT:\n{S[1024]}\n\nLATEST MESSAGES:\n" + ch.show(range(ch.recent(1024), len(ch.turns)))
    elif m == "bigsummary": h = f"SUMMARIES OF THE EARLIER CHAT:\n{big(ch)}\n\nLATEST MESSAGES:\n" + ch.show(range(ch.recent(1024), len(ch.turns)))
    else:                                              # recall, or both = big summaries and recall
        r = ch.recent(1024)
        h = (f"SUMMARIES OF THE EARLIER CHAT:\n{big(ch)}\n\n" if m == "both" else "") + "LATEST MESSAGES:\n" + ch.show(range(r, len(ch.turns)))
        h += "\n\nOLDER MESSAGES THAT MAY MATTER, WORD FOR WORD:\n" + ch.show(ch.pick(q, 1024, r, NEAR, qv))
    return h
NEAR = 2
if __name__ == "__main__":
    path, vec, out, url, methods = sys.argv[1:6]; W = int(sys.argv[6]) if len(sys.argv) > 6 else 1; Z = numpy.load(vec)
    done = {(r["id"], r["m"]) for r in map(json.loads, open(out))} if os.path.exists(out) else set()
    f = open(out, "a"); lock = threading.Lock(); C = {}
    sp = out + ".summaries.json"; SS = json.load(open(sp)) if os.path.exists(sp) else {}
    P = list(sample(path)); only = sys.argv[7].split(",") if len(sys.argv) > 7 else None; P = [p for p in P if not only or p[0] in only]
    BIG = {x["sample_id"]: [v for _, v in sorted(x["session_summary"].items(), key=lambda k: int(k[0].split("_")[1]))] for x in json.load(open(path))}
    for sid, turns, _ in P: C[sid] = recall.Chat(turns, Z[sid + "/t"]); C[sid].big = BIG[sid]
    def summ(a):
        sid, size = a; key = f"{sid}/{size}"
        if key in SS: return
        ch = C[sid]
        s, log = summarise(url, ch, ch.recent(1024), size)
        with lock: SS[key] = {"text": s, "log": log}; json.dump(SS, open(sp, "w"), indent=1); print(key, log, flush=True)
    need = [1024] if "summary" in methods.split(",") else []
    for s in need:
        with ThreadPoolExecutor(W) as ex: list(ex.map(summ, [(p[0], s) for p in P]))
    def lane(a):                                       # one lane = one method on one chat, so its fixed text is read once
        (sid, turns, qa), m = a; ch = C[sid]; S = {s: SS[f"{sid}/{s}"]["text"] for s in need}
        for q in qa:
            if (q["id"], m) in done: continue
            t0 = time.time(); a, p, t = call(url, [{"role": "system", "content": SYS}, {"role": "user", "content": build(m, ch, q["q"], S, Z[sid + "/q"][int(q["id"].split("/")[1])]) + "\n\nQUESTION: " + q["q"]}], 40)
            with lock: f.write(json.dumps({**q, "m": m, "out": a, "prompt": p, "read": t["prompt_n"], "sec": time.time() - t0}) + "\n"); f.flush()
    with ThreadPoolExecutor(W) as ex: list(ex.map(lane, [(p, m) for m in methods.split(",") for p in P]))

"""Run several chats at the same time against llama-server(s) and time them. Standard library only.
  python race.py --lane glimmer=http://127.0.0.1:8080=3 --lane qwen4=http://127.0.0.1:8081=1 --out duo.json
A lane is name=address=chats, or name=address=chats=model for a router. Each lane runs alone first, then all together."""
import argparse, datetime, json, statistics as st, subprocess, sys, threading, time, urllib.request

def chat(url, model, prompt, n, seed, out, stop):
    body = {"messages": [{"role": "user", "content": prompt}], "max_tokens": n, "stream": True, "temperature": 0,
            "seed": seed, "ignore_eos": True, "cache_prompt": False, "timings_per_token": True}
    if model: body["model"] = model
    req = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    t0 = time.perf_counter(); marks = []                                # (time, words written so far)
    try:
        with urllib.request.urlopen(req, timeout=1800) as r:
            for line in r:
                if not line.startswith(b"data: ") or b"[DONE]" in line: continue
                d = json.loads(line[6:])
                if "error" in d: raise RuntimeError(str(d["error"]))
                if any(c["delta"].get("content") or c["delta"].get("reasoning_content") for c in d.get("choices", [])):
                    marks.append((time.perf_counter(), d["timings"]["predicted_n"]))
                if stop.is_set() and marks: break                       # closing the connection cancels the rest
        if len(marks) < 2: raise RuntimeError("almost no text came back")
        out.append({"start": t0, "marks": marks})
    except Exception as e: out.append({"error": f"{type(e).__name__}: {e}"})
    finally: stop.set()                                                 # first chat to finish ends the race for all

def together(lanes, prompt, n):
    """Start every chat at once. Only the time when ALL chats were writing counts, so no lane gets a quiet finish."""
    res = {l["name"]: [] for l in lanes}; th = []; stop = threading.Event()
    for l in lanes:
        for i in range(l["chats"]):     # a different first line per chat, so nobody gets another chat's cached prompt
            p = f"You are chat {l['name']}-{i}.\n{prompt}"
            th.append(threading.Thread(target=chat, args=(l["url"], l["model"], p, n, i, res[l["name"]], stop)))
    for t in th: t.start()
    for t in th: t.join()
    every = [r for v in res.values() for r in v]; bad = [r["error"] for r in every if "error" in r]
    if bad: sys.exit("A chat failed, so no number is reported: " + "; ".join(bad))
    a, b = max(r["marks"][0][0] for r in every), min(r["marks"][-1][0] for r in every)
    if b <= a: sys.exit("The chats never wrote at the same time. Raise --tokens.")
    def speed(r):
        m = [x for x in r["marks"] if a <= x[0] <= b]
        return (m[-1][1] - m[0][1]) / (m[-1][0] - m[0][0]) if len(m) > 1 else 0.0
    return {k: {"tok_s": sum(map(speed, v)), "first_word_s": max(r["marks"][0][0] - r["start"] for r in v),
                "window_s": b - a} for k, v in res.items()}

def vram():
    try: return subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.used,memory.total", "--format=csv,noheader"],
                               capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception: return "nvidia-smi not available"

def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("--lane", action="append", required=True); ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--tokens", type=int, default=1024); ap.add_argument("--pause", type=float, default=2); ap.add_argument("--prompt-file"); ap.add_argument("--note", default="", help="model file, llama.cpp build")
    ap.add_argument("--out", required=True); o = ap.parse_args(argv)
    lanes = []
    for s in o.lane:
        p = s.split("=", 3); lanes.append({"name": p[0], "url": p[1].rstrip("/"), "chats": int(p[2]), "model": p[3] if len(p) > 3 else None})
    if len({l["name"] for l in lanes}) < len(lanes): sys.exit("Lane names must differ")
    prompt = open(o.prompt_file, encoding="utf-8").read() if o.prompt_file else "Write a long, detailed Python tutorial about sorting."
    plans = [(l["name"] + " alone", [l]) for l in lanes] + ([("all together", lanes)] if len(lanes) > 1 else [])
    rep = {"date": datetime.datetime.now().isoformat(timespec="seconds"), "command": sys.argv, "note": o.note, "results": {}}
    for title, ls in plans:
        runs = []
        for i in range(o.runs + 1):
            r = together(ls, prompt, o.tokens); time.sleep(o.pause)     # the pause lets the servers drop cancelled chats
            if i: runs.append(r)                                        # run 0 is a warm-up, thrown away
        rep["results"][title] = {"runs": runs, "vram_after": vram()}
        for l in ls:
            a = [r[l["name"]]["tok_s"] for r in runs]; f = [r[l["name"]]["first_word_s"] for r in runs]
            print(f"{title:22} {l['name']:12} {l['chats']} chats: {st.median(a):7.1f} tok/s ({min(a):.1f} to {max(a):.1f}), slowest first word {st.median(f):.2f} s")
        short = min(r[ls[0]["name"]]["window_s"] for r in runs)
        if short < 5: print(f"  WARNING: all chats overlapped for only {short:.1f} s. Raise --tokens.")
    with open(o.out, "w", encoding="utf-8") as fh: json.dump(rep, fh, indent=1)
    return rep

if __name__ == "__main__": main()

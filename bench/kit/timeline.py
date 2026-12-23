#!/usr/bin/env python3
"""Where does the time go? Follows an answer from start to finish and shows which stage to fix first.
Goes in the kit folder beside bench.py, with dev_tasks.json. Standard library only. Downloads nothing.

  python timeline.py               all three parts
  python timeline.py start         loading the model
  python timeline.py effort        12 coding tasks at each thinking level, with a score
  python timeline.py agent         a small bug-fixing job with real tools
  python timeline.py report        rebuild the tables

It carries on where it stopped. Results: results/timeline-TAG/ and TIMELINE.md inside it.
"""
import argparse, json, pathlib, random, shlex, statistics, subprocess, sys, threading, time, urllib.error, urllib.request
import bench

LEVELS = {"low": {"reasoning_effort": "low"}, "medium": {"reasoning_effort": "medium"}, "high": {"reasoning_effort": "high"},
          "xhigh": {"reasoning_effort": "xhigh"},
          "high, thinking capped at 3000": {"reasoning_effort": "high", "reasoning_budget_tokens": 3000}}
STAGES = ("read", "think", "write", "tools", "other")
med = statistics.median


class Gpu:
    """Asks nvidia-smi once a second how hard the GPU works while a block of work runs."""
    FIELDS = ("utilization.gpu", "clocks.sm", "power.draw", "temperature.gpu", "memory.used")
    def __enter__(self):
        self.rows, self.stop = [], threading.Event()
        self.t = threading.Thread(target=self.loop, daemon=True)
        self.t.start()
        return self
    def loop(self):
        while not self.stop.wait(1):
            try:
                line = subprocess.run(["nvidia-smi", "--query-gpu=" + ",".join(self.FIELDS), "--format=csv,noheader,nounits"],
                                      capture_output=True, text=True, timeout=10).stdout.splitlines()[0]
                self.rows.append([float(x) for x in line.split(",")])
            except (OSError, IndexError, ValueError, subprocess.TimeoutExpired):
                pass
    def __exit__(self, *_):
        self.stop.set()
        self.t.join()
    def result(self):
        return {f: {"middle": med(c), "low": min(c), "high": max(c)} for f, c in zip(self.FIELDS, zip(*self.rows))} if self.rows else None


def ask(s, messages, **options):
    """One streamed request. Splits its time into reading, thinking, writing and everything else."""
    body = {"messages": messages, "stream": True, "timings_per_token": True, "stream_options": {"include_usage": True}, **options}
    req = urllib.request.Request(s.url + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    t0, think, text, calls, timing, at_answer, end, error = time.perf_counter(), "", "", {}, {}, None, None, None
    with urllib.request.urlopen(req, timeout=7200) as r:
        for line in r:
            if not line.startswith(b"data: ") or b"[DONE]" in line:
                continue
            d = json.loads(line[6:])
            if "error" in d:
                error = str(d["error"])             # the engine could not read the model's answer: count it as a failed answer
                break
            timing = d.get("timings") or timing
            for c in d.get("choices", []):
                end = c.get("finish_reason") or end
                delta = c["delta"]
                think += delta.get("reasoning_content") or ""
                if (delta.get("content") or delta.get("tool_calls")) and at_answer is None:
                    at_answer = (timing.get("predicted_n", 0), timing.get("predicted_ms", 0))
                text += delta.get("content") or ""
                for t in delta.get("tool_calls") or []:
                    call = calls.setdefault(t["index"], {"id": "", "type": "function", "function": {"name": "", "arguments": ""}})
                    call["id"] = t.get("id") or call["id"]
                    call["function"]["name"] += t["function"].get("name") or ""
                    call["function"]["arguments"] += t["function"].get("arguments") or ""
    wall = time.perf_counter() - t0
    if not timing:
        raise RuntimeError(error or "The engine sent no timings.")
    n, ms = timing["predicted_n"], timing["predicted_ms"]
    tn, tms = at_answer or (n, ms)                  # never reached an answer: all of it was thinking
    if not think:
        tn = tms = 0
    read = timing["prompt_ms"] / 1000
    return {"wall": wall, "read": read, "think": tms / 1000, "write": (ms - tms) / 1000, "other": max(0, wall - read - ms / 1000),
            "read_tokens": timing["prompt_n"], "reused_tokens": timing.get("cache_n", 0), "think_tokens": tn, "write_tokens": n - tn,
            "cut_off": end == "length", "error": error, "thinking": think, "text": text, "calls": [calls[k] for k in sorted(calls)]}


def add_line(path, row):
    """Adds one result. Starts on a new line if an earlier run was cut off in the middle of writing."""
    broken = path.exists() and path.stat().st_size and not path.read_bytes().endswith(b"\n")
    with open(path, "a", encoding="utf-8") as w:
        w.write(("\n" if broken else "") + json.dumps(row) + "\n")


def start(server, model, out):
    rows = []
    for i in range(3):
        t0 = time.perf_counter()
        with server() as s:
            up = time.perf_counter() - t0
            a = ask(s, [{"role": "user", "content": "Say hello."}], max_tokens=16, temperature=0)
            rows.append({"load_s": up, "first_answer_s": a["wall"]})
        print(f"   start {i + 1}: ready after {up:.1f} s", flush=True)
    bench.save(out / "start.json", {"date": bench.now(), "file_gb": model.stat().st_size / 1e9, "rows": rows})


def effort(server, m, out, passes, levels):
    tasks = json.loads(pathlib.Path(__file__).with_name("dev_tasks.json").read_text(encoding="utf-8"))
    f = out / "effort.jsonl"
    done = {(r["level"], r["task"], r["pass"]) for r in bench.read_lines(f)}
    todo = [(p, l, t) for p in range(passes) for l in levels for t in tasks if (l, t["id"], p) not in done]
    if not todo:
        return
    with Gpu() as g, server() as s:
        ask(s, [{"role": "user", "content": "Say hello."}], max_tokens=16)      # warm-up
        for k, (p, l, t) in enumerate(todo, 1):
            a = ask(s, [{"role": "user", "content": t["prompt"]}], max_tokens=bench.MAX_ANSWER, seed=1000 + p, **m["sampling"], **LEVELS[l])
            ok, why = (False, "engine could not read the answer") if a["error"] else bench.grade(t, a["text"])
            add_line(f, {"date": bench.now(), "level": l, "task": t["id"], "pass": p, "ok": ok, "why": why, **a})
            print(f"   {k:3}/{len(todo)}  {l:30} {t['id']:10} {'PASS' if ok else 'FAIL'}  {a['wall']:6.1f} s  "
                  f"{a['think_tokens']} thinking + {a['write_tokens']} answer tokens", flush=True)
    bench.save(out / "effort-gpu.json", {"command": s.cmd, "gpu": g.result()})


# ---------- the small agent job ----------

FILES = {
    "README.md": "Two helper modules. All tests must pass. Do not change function names or arguments.\n"
                 "jobs.py: best_jobs(jobs, rest). Each job is [start, end, pay]. One job at a time, and next start - previous end >= rest. Return the greatest total pay.\n"
                 "words.py: top_words(text, k). The k most frequent words, lower case, most frequent first, ties in alphabetical order.\n",
    "jobs.py": "import bisect\n\ndef best_jobs(jobs, rest):\n    j = sorted(jobs)\n    ends = [x[1] for x in j]\n    f = [0]\n    for i, (s, e, p) in enumerate(j):\n"
               "        k = bisect.bisect_left(ends, s - rest)\n        f.append(max(f[i], p + f[min(i, k)]))\n    return f[-1]\n",
    "words.py": "import collections\n\ndef top_words(text, k):\n    c = collections.Counter(text.split())\n    return [w for w, _ in c.most_common(k)]\n",
}
def tool(title, about, **args):
    return {"type": "function", "function": {"name": title, "description": about, "parameters": {
        "type": "object", "properties": {k: {"type": "string", "description": v} for k, v in args.items()}, "required": list(args)}}}
TOOLS = [tool("list_files", "List the project's files."), tool("read_file", "Read one file.", name="file name"),
         tool("write_file", "Replace one file with new text.", name="file name", content="the whole new file"),
         tool("run_tests", "Run all tests and show the first failure of each module.")]

def use(call, files, tests):
    try:
        a = json.loads(call["function"]["arguments"] or "{}")
        name = call["function"]["name"]
        if name == "list_files":
            return "\n".join(files)
        if name == "read_file":
            return files.get(a["name"], "No such file.")
        if name == "write_file":
            files[a["name"]] = a["content"]
            return "Saved."
        if name == "run_tests":
            return "\n".join(f"{n}: {bench.grade(t, '```python' + chr(10) + files[n] + chr(10) + '```')[1]}" for n, t in tests.items())
        return "Unknown tool."
    except (ValueError, KeyError, TypeError) as e:
        return f"Bad tool call: {type(e).__name__}: {e}"

def rules(tokens):
    """Stand-in for an agent's start-up instructions. Small ones are about 2,300 tokens, large ones about 16,000."""
    r, out = random.Random(5), ["You are a coding agent. Fix the project with the tools. Run the tests before you finish, then reply in one sentence.", "House rules:"]
    while sum(map(len, out)) < tokens * 4:
        out.append(f"Rule {len(out)}: when a {r.choice(['test', 'file', 'name', 'import', 'loop'])} is {r.choice(['unclear', 'long', 'slow', 'old'])}, "
                   f"{r.choice(['keep the change small', 'read it first', 'leave it alone unless asked', 'prefer the standard library'])}.")
    return "\n".join(out)

def agent(server, m, out, runs, levels, max_steps=20):
    dev = {t["id"]: t for t in json.loads(pathlib.Path(__file__).with_name("dev_tasks.json").read_text(encoding="utf-8"))}
    tests = {"jobs.py": dev["best_jobs"], "words.py": dev["top_words"]}
    f = out / "agent.jsonl"
    done = {(r["rules"], r["level"], r["run"]) for r in bench.read_lines(f)}
    todo = [(i, n, l) for i in range(runs) for n in (2300, 16000) for l in levels if (n, l, i) not in done]
    if not todo:
        return
    with server() as s:
        for i, n, l in todo:
            files, steps, problem = dict(FILES), [], None
            msgs = [{"role": "system", "content": rules(n)}, {"role": "user", "content": "The tests fail. Find out why and fix the project."}]
            for _ in range(max_steps):
                try:
                    a = ask(s, msgs, tools=TOOLS, max_tokens=8000, seed=i, cache_prompt=True, **m["sampling"], **LEVELS[l])
                except urllib.error.HTTPError as e:     # usually: the chat no longer fits in memory
                    problem = e.read().decode(errors="replace")[:300]
                    break
                msgs.append({"role": "assistant", "content": a["text"], "reasoning_content": a["thinking"], **({"tool_calls": a["calls"]} if a["calls"] else {})})
                t0 = time.perf_counter()
                names = []
                for c in a["calls"]:
                    names.append(c["function"]["name"])
                    msgs.append({"role": "tool", "tool_call_id": c["id"], "content": use(c, files, tests)})
                steps.append({**{k: v for k, v in a.items() if k not in ("text", "thinking", "calls")}, "tools": time.perf_counter() - t0, "used": names})
                problem = a["error"]
                if not a["calls"]:
                    break
            solved = all(bench.grade(t, "```python\n" + files[x] + "\n```")[0] for x, t in tests.items())
            add_line(f, {"date": bench.now(), "rules": n, "level": l, "run": i, "solved": solved, "problem": problem, "steps": steps, "messages": msgs[1:]})
            print(f"   {n} tokens of instructions, {l}: {'solved' if solved else 'NOT solved'} in {len(steps)} steps, "
                  f"{sum(x['wall'] + x['tools'] for x in steps):.0f} s{'  (' + problem + ')' if problem else ''}", flush=True)


# ---------- report ----------

def share(rows):
    """Seconds and share of each stage, added up over the rows."""
    s = {k: sum(r.get(k, 0) for r in rows) for k in STAGES}
    total = sum(s.values()) or 1
    return s, {k: v / total for k, v in s.items()}, total

def report(out):
    lines = ["# Where the time goes", "", f"Measured {bench.now()} on {bench.smi('name')}. Raw data is in this folder.", ""]
    d = bench.load(out / "start.json")
    if d:
        lines += ["## Starting", "", "| Start | Model ready after | First short answer |", "|---|---|---|"]
        lines += [f"| {i} | {r['load_s']:.1f} s | {r['first_answer_s']:.1f} s |" for i, r in enumerate(d["rows"], 1)]
        lines += ["", f"The file is {d['file_gb']:.2f} GB. Start 1 may already have been quick if Windows still had the file in RAM.", ""]
    rows = bench.read_lines(out / "effort.jsonl")
    if rows:
        lines += ["## One coding answer, by thinking level", "", "| Thinking level | Passed | 95% range | Cut off | Seconds per task (middle) | Reading | Thinking | Writing | Other | Thinking tokens (middle) | Answer tokens (middle) | Tasks solved per hour |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for l in LEVELS:
            r = [x for x in rows if x["level"] == l]
            if r:
                _, p, total = share(r)
                ok = sum(x["ok"] for x in r)
                lo, hi = bench.wilson(ok, len(r))
                lines.append(f"| {l} | {ok} of {len(r)} | {lo:.0f}% to {hi:.0f}% | {sum(x['cut_off'] for x in r)} | {med(x['wall'] for x in r):.0f} | {p['read']:.0%} | {p['think']:.0%} | "
                             f"{p['write']:.0%} | {p['other']:.0%} | {med(x['think_tokens'] for x in r):.0f} | {med(x['write_tokens'] for x in r):.0f} | {ok / total * 3600:.0f} |")
        lines += ["", "\"Other\" is time outside the model: sending text, templates, waiting. With this few tasks, scores whose ranges overlap may differ by luck.", ""]
        by = {(x["level"], x["task"], x["pass"]): x for x in rows}
        ladder = []
        for then in list(LEVELS)[1:]:
            pairs = [(x, by[then, t, p]) for (l, t, p), x in by.items() if l == "low" and (then, t, p) in by]
            if pairs:
                ok = sum(x["ok"] or y["ok"] for x, y in pairs)
                secs = sum(x["wall"] + (0 if x["ok"] else y["wall"]) for x, y in pairs)
                ladder.append(f"| low, then {then} | {ok} of {len(pairs)} | {sum(not x['ok'] for x, _ in pairs)} | {secs / len(pairs):.0f} |")
        if ladder:
            lines += ["### Start low, try again higher only when the tests fail", "", "| Levels | Passed | Second tries | Seconds per task (average) |", "|---|---|---|---|"] + ladder
            lines += ["", "Worked out from the answers above, not run again. It uses the hidden tests as the check, so it is the best case: real work needs its own tests.", ""]
        g = (bench.load(out / "effort-gpu.json") or {}).get("gpu")
        if g:
            lines += ["| GPU while answering | Middle | Lowest | Highest |", "|---|---|---|---|"]
            lines += [f"| {k} | {v['middle']:.0f} | {v['low']:.0f} | {v['high']:.0f} |" for k, v in g.items()] + [""]
    rows = bench.read_lines(out / "agent.jsonl")
    if rows:
        lines += ["## A small bug-fixing job with tools", "", "| Instructions | Thinking level | Solved | Seconds (middle) | Steps (middle) | Reading | Thinking | Writing | Tools | Other | Read again instead of reused |",
                  "|---|---|---|---|---|---|---|---|---|---|---|"]
        for key in sorted({(r["rules"], r["level"]) for r in rows}, key=lambda k: (k[0], list(LEVELS).index(k[1]))):
            r = [x for x in rows if (x["rules"], x["level"]) == key and x["steps"]]
            if not r:
                continue
            steps = [y for x in r for y in x["steps"]]
            _, p, _ = share(steps)
            later = [y for x in r for a, y in zip(x["steps"], x["steps"][1:])]
            before = [a["read_tokens"] + a["reused_tokens"] for x in r for a in x["steps"][:-1]]
            again = sum(max(0, b - y["reused_tokens"]) for b, y in zip(before, later)) / max(1, sum(before))
            lines.append(f"| {key[0]} tokens | {key[1]} | {sum(x['solved'] for x in r)} of {len(r)} | {med(sum(y['wall'] + y['tools'] for y in x['steps']) for x in r):.0f} | {med(len(x['steps']) for x in r):.0f} | "
                         + " | ".join(f"{p[k]:.0%}" for k in STAGES) + f" | {again:.0%} |")
        lines += ["", "\"Read again\" should be near 0%. A high number means the engine forgets the earlier chat, and every step pays for it.", ""]
    (out / "TIMELINE.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + "\n".join(lines) + f"\nSaved: {out / 'TIMELINE.md'}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", nargs="*", help="start, effort, agent or report (default: the first three)")
    p.add_argument("--tag", default="glimmer")
    p.add_argument("--plain", action="store_true", help="without the drafter")
    p.add_argument("--args", default="", help="extra engine flags")
    p.add_argument("--file", help="another main model file")
    p.add_argument("--levels", nargs="*", choices=list(LEVELS), default=list(LEVELS))
    p.add_argument("--agent-levels", nargs="*", choices=list(LEVELS), default=["low", "medium"])
    p.add_argument("--passes", type=int, default=1)
    p.add_argument("--runs", type=int, default=2)
    a = p.parse_args()
    what = a.what or ["start", "effort", "agent"]
    if set(what) - {"start", "effort", "agent", "report"}:
        p.error("choose from start, effort, agent, report")
    m = bench.load(bench.HERE / "models.json")["models"]["glimmer"]
    model = pathlib.Path(a.file or bench.HERE / "models" / m["main"]).resolve()
    out = bench.HERE / "results" / f"timeline-{a.tag}"
    out.mkdir(parents=True, exist_ok=True)
    if what != ["report"]:
        if not model.exists() or not bench.exe("llama-server"):
            sys.exit("The model or the engine is missing. Run bench.py glimmer --quick first.")
        ids = {"sha256": bench.file_id(model)["sha256"], "plain": a.plain, "extra": a.args}
        old = bench.load(out / "info.json")
        if old and old["ids"] != ids:
            sys.exit(f"{out.name} holds results for other files or settings. Pick another --tag.")
        bench.save(out / "info.json", {"ids": ids, "date": bench.now(), "gpu": bench.smi("name"), "driver": bench.smi("driver_version")})
        draft = [] if a.plain else [x.replace("{models}", str(bench.HERE / "models")) for x in m["draft_args"]]
        server = lambda: bench.Server(model, draft + shlex.split(a.args), out / "engine.log")
        for w in what:
            print(f"{w} ...", flush=True)
            if w == "start" and not (out / "start.json").exists():
                start(server, model, out)
            if w == "effort":
                effort(server, m, out, a.passes, a.levels)
            if w == "agent":
                agent(server, m, out, a.runs, a.agent_levels)
    report(out)


if __name__ == "__main__":
    main()

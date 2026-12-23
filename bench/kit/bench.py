#!/usr/bin/env python3
"""Threadinator model test: speed, VRAM and coding score. Standard library only.

  python bench.py                         test both models (glimmer, then qwen4)
  python bench.py glimmer                 test one model
  python bench.py glimmer --quick         short trial: 5 coding tasks, 1 pass, 2 speed runs
  python bench.py glimmer --file my.gguf --tag mine    test your own version of a model the same way
  python bench.py glimmer --server http://127.0.0.1:8080 --tag basalt
                                          same chat and coding tests on another app that is already running
  python bench.py report                  rebuild results/REPORT.md from everything measured so far

It carries on where it stopped. Use a new --tag to measure again from zero.
"""
import argparse, ctypes, datetime, hashlib, json, math, os, pathlib, random, re, shutil, socket, statistics
import subprocess, sys, tempfile, threading, time, urllib.request, zipfile

import race   # times several chats at once

HERE = pathlib.Path(__file__).resolve().parent
CTX = 32768          # chat memory, in tokens
MARGIN = 1024        # MiB of VRAM that llama.cpp's --fit leaves free
MAX_ANSWER = 24000   # tokens a coding answer may use, thinking included
LONG = (8000, 30000)  # tokens already in the chat for the long-chat speed test
CHATS = (1, 2, 3, 4)  # chats at once
SPEED_PROMPTS = [
    "Write a Rust function that merges two sorted slices into a new Vec, with three unit tests.",
    "Explain how a mixture-of-experts language model works to a first-year engineering student.",
    "Write a short story about a lighthouse keeper who repairs an old radio.",
]


# ---------- small helpers ----------

def now():
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")

def save(path, data):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=1), encoding="utf-8")
    tmp.replace(path)

def load(path, default=None):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default

def spread(values):
    v = [round(x, 2) for x in values if x is not None]
    return {"median": round(statistics.median(v), 2), "min": min(v), "max": max(v), "runs": len(v)} if v else None

def smi(field):
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=" + field, "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=20).stdout
        return out.splitlines()[0].strip()
    except (OSError, IndexError, subprocess.TimeoutExpired):
        return None

class Vram:
    """Records the highest VRAM use, in MiB, while a block of work runs."""
    def __enter__(self):
        self.before = self._read()
        self.peak, self._stop = self.before, threading.Event()
        self._t = threading.Thread(target=self._loop, daemon=True)
        self._t.start()
        return self
    def _read(self):
        v = smi("memory.used")
        return int(v) if v and v.isdigit() else None
    def _loop(self):
        while not self._stop.wait(0.5):
            v = self._read()
            if v is not None:
                self.peak = max(self.peak or 0, v)
    def __exit__(self, *_):
        self._stop.set()
        self._t.join()
    def result(self):
        return {"before_mib": self.before, "peak_mib": self.peak}

def file_id(path):
    """SHA-256 of a model file, remembered so that it is only worked out once."""
    st = path.stat()
    note = path.with_name(path.name + ".sha256.json")
    old = load(note)
    if old and old["size"] == st.st_size and old["mtime"] == st.st_mtime:
        return old
    print(f"  fingerprinting {path.name} ...")
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 24):
            h.update(chunk)
    new = {"file": path.name, "size": st.st_size, "mtime": st.st_mtime, "sha256": h.hexdigest()}
    save(note, new)
    return new


# ---------- getting the engine and the models ----------

def exe(name):
    base = pathlib.Path(os.environ.get("LLAMA_DIR", HERE / "engine"))
    file = name + (".exe" if os.name == "nt" else "")
    return next(iter(sorted(base.rglob(file))), None) if base.exists() else None

def fetch(url, dest):
    part = dest.with_name(dest.name + ".part")
    print(f"\nDownloading {dest.name}")
    for wait in (10, 30, 60, 120, 300, 300, 300, 0):   # a dropped connection carries on by itself, for about 20 minutes
        code = subprocess.run(["curl", "-L", "--fail", "--retry", "5", "--speed-limit", "1000", "--speed-time", "60",
                               "-C", "-", "-o", str(part), url]).returncode
        if not code:
            part.replace(dest)
            return
        if code in (22, 23) or not wait:               # the site refused, or the disk is full: waiting does not help
            break
        print(f"The connection dropped (curl code {code}). Trying again in {wait} seconds.", flush=True)
        time.sleep(wait)
    sys.exit(f"Download failed (curl code {code}). Run the same command again to carry on from here.")

def get_files(cfg, names, own_file):
    models = HERE / "models"
    todo = []
    if not exe("llama-server"):
        todo += [(f["url"], HERE / "engine" / f["url"].rsplit("/", 1)[1], f["gb"]) for f in cfg["engine"]["files"]]
    for n in names:
        for f in cfg["models"][n]["files"]:
            if own_file and f["name"] == cfg["models"][n]["main"]:
                continue
            if not (models / f["name"]).exists():
                todo.append((f["url"], models / f["name"], f["gb"]))
    if not todo:
        return
    total = sum(gb for *_, gb in todo)
    print("\nThese files are missing:")
    for _, dest, gb in todo:
        print(f"  {gb:6.2f} GB  {dest.name}")
    print(f"  {total:6.2f} GB  in total, saved in {HERE}")
    free = shutil.disk_usage(HERE).free / 1e9
    if free < total + 5:
        sys.exit(f"Only {free:.0f} GB is free on this drive. Free up space, or move this folder to a bigger drive.")
    if input("Type yes to download them: ").strip().lower() != "yes":
        sys.exit("Nothing was downloaded.")
    for url, dest, _ in todo:
        dest.parent.mkdir(exist_ok=True)
        if not dest.exists():
            fetch(url, dest)
        if dest.suffix == ".zip":
            with zipfile.ZipFile(dest) as z:
                z.extractall(dest.parent / cfg["engine"]["build"])


# ---------- running the engine ----------

def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]

class Server:
    """llama-server on this PC only (127.0.0.1), stopped again at the end of the block."""
    def __init__(self, model, extra, log, chats=1):
        self.log, self.extra_body = log, {}
        port = free_port()
        self.url = f"http://127.0.0.1:{port}"
        self.cmd = [str(exe("llama-server")), "-m", str(model), "-c", str(CTX), "-np", str(chats), "--fit", "on",
                    "--fit-target", str(MARGIN), "-fa", "on", "--jinja", "--host", "127.0.0.1",
                    "--port", str(port)] + (["--kv-unified"] if chats > 1 else []) + extra
    def __enter__(self):
        self.out = open(self.log, "ab")
        self.p = subprocess.Popen(self.cmd, stdout=self.out, stderr=subprocess.STDOUT)
        try:
            for _ in range(1200):
                if self.p.poll() is not None:
                    raise RuntimeError(f"the engine stopped while loading; see {self.log}")
                try:
                    with urllib.request.urlopen(self.url + "/health", timeout=5) as r:
                        if r.status == 200:
                            return self
                except OSError:
                    pass
                time.sleep(0.5)
            raise RuntimeError(f"the engine did not finish loading in 10 minutes; see {self.log}")
        except BaseException:
            self.__exit__()
            raise
    def __exit__(self, *_):
        self.p.terminate()
        try:
            self.p.wait(20)
        except subprocess.TimeoutExpired:
            self.p.kill()
            self.p.wait()
        self.out.close()
    def chat(self, messages, **options):
        body = json.dumps({"messages": messages, "stream": False, **self.extra_body, **options}).encode()
        req = urllib.request.Request(self.url + "/v1/chat/completions", body, {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=7200) as r:
            return json.load(r)

class Running(Server):
    """Another app that is already running, such as Basalt or LM Studio. It is never started or stopped from here."""
    def __init__(self, url, name, effort):
        self.url, self.cmd = url.rstrip("/").removesuffix("/v1"), ["already running at", url]
        self.extra_body = {"reasoning_effort": effort, **({"model": name} if name else {})}
    def __enter__(self):
        return self
    def __exit__(self, *_):
        pass


# ---------- the three tests ----------

def engine_speed(model, runs, log):
    """llama-bench: reading 512 and 4,096 tokens, writing 256, and the same with a long chat already loaded."""
    base = [str(exe("llama-bench")), "-m", str(model), "-fa", "on", "-r", str(runs), "-o", "json",
            "-fitt", str(MARGIN), "-fitc", str(CTX)]
    rows, cmds = [], []
    with Vram() as v, open(log, "ab") as err:
        for extra in (["-p", "512,4096", "-n", "256"], ["-p", "512", "-n", "256", "-d", "8192,32000"]):
            cmd = base + extra
            cmds.append(cmd)
            done = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=err)
            if done.returncode:
                raise RuntimeError(f"llama-bench failed with code {done.returncode}; see {log}")
            rows += json.loads(done.stdout)
    tests = [{"test": (f"read {r['n_prompt']}" if r["n_prompt"] else f"write {r['n_gen']}")
                      + (f" after {r['n_depth']}" if r["n_depth"] else ""),
              "tokens_per_s": spread(r["samples_ts"])} for r in rows]
    return {"date": now(), "commands": cmds, "build": rows[0].get("build_number"), "vram": v.result(), "tests": tests}

def filler(letters):
    """Made-up log text that is hard to guess, so it gives the drafter no free wins."""
    r, lines, size = random.Random(1), [], 0
    while size < letters:
        lines.append(f"{r.choice(['disk', 'fan', 'job', 'user', 'cache'])} {r.randrange(10**4)}: "
                     f"{r.choice(['started', 'stopped', 'waited', 'failed', 'moved'])} after {r.randrange(10**5)} ms")
        size += len(lines[-1]) + 1
    return "\n".join(lines) + "\n\nExplain in about 300 words what kinds of events this log holds."

def chat_speed(server, runs):
    """Real chat speed at temperature 0, one answer at a time: three short questions, then long chats."""
    rows, texts = [], []
    with Vram() as v, server as s:
        # Warm-up, which also shows how many letters this model packs into one token.
        a = s.chat([{"role": "user", "content": filler(5000)}], max_tokens=32, temperature=0)
        per_token = len(filler(5000)) / a["usage"]["prompt_tokens"]
        kinds = [("short", SPEED_PROMPTS)] + [(f"about {n} tokens in", [filler(n * per_token)]) for n in LONG]
        for n in range(runs):
            for kind, prompts in kinds:
                for p in prompts:
                    t0 = time.time()
                    a = s.chat([{"role": "user", "content": p}], max_tokens=400, temperature=0, seed=1, cache_prompt=False)
                    t = a.get("timings") or {}
                    if not t.get("predicted_per_second"):   # no timing from this app: whole-answer time, reading included
                        t = {**t, "predicted_per_second": a["usage"]["completion_tokens"] / (time.time() - t0), "wall_clock": True}
                    rows.append({"kind": kind, "run": n, "prompt_tokens": a["usage"]["prompt_tokens"], **t})
                    if n == 0:
                        m = a["choices"][0]["message"]
                        texts.append((m.get("reasoning_content") or "") + (m.get("content") or ""))
    speeds = {kind: spread([statistics.mean(r["predicted_per_second"] for r in rows if r["kind"] == kind and r["run"] == n)
                            for n in range(runs)]) for kind, _ in kinds}
    accept = {}
    for kind, _ in kinds:
        d = sum(r.get("draft_n") or 0 for r in rows if r["kind"] == kind)
        accept[kind] = round(sum(r.get("draft_n_accepted") or 0 for r in rows if r["kind"] == kind) / d, 3) if d else None
    return {"date": now(), "command": s.cmd, "vram": v.result(), "write_tokens_per_s": speeds, "draft_accepted": accept,
            "timings": rows, "texts": texts}

def many_chats(model, extra, runs, log):
    """1 to 4 chats writing at the same time on one copy of the model. Counts only the time when all are writing."""
    tests = {}
    with Vram() as v, Server(model, extra, log, chats=max(CHATS)) as s:
        for n in CHATS:
            lane = [{"name": "m", "url": s.url, "chats": n, "model": None}]
            got = []
            for i in range(runs + 1):
                try:
                    r = race.together(lane, "Write a long, detailed Python tutorial about sorting.", 1024)["m"]
                except SystemExit as e:
                    raise RuntimeError(str(e))
                if i:   # the first run is a warm-up
                    got.append(r["tok_s"])
                time.sleep(1)
            tests[str(n)] = spread(got)
    return {"date": now(), "command": s.cmd, "vram": v.result(), "total_tokens_per_s": tests}

RUNNER = r'''
import json, sys, io, os
data = json.load(open("case.json", encoding="utf-8"))
def blocked(*a, **k): raise PermissionError("blocked in the test")
import subprocess, shutil, socket
for m, names in ((os, "system popen remove unlink rmdir removedirs rename replace kill startfile execv execve spawnv spawnve fork".split()),
                 (subprocess, "Popen run call check_call check_output".split()),
                 (shutil, "rmtree move copy copyfile copytree".split()), (socket, "socket create_connection".split())):
    for n in names:
        if hasattr(m, n): setattr(m, n, blocked)
real_out, sys.stdout = sys.stdout, io.StringIO()
space = {"__name__": "answer"}
exec(compile(open("answer.py", encoding="utf-8").read(), "answer.py", "exec"), space)
f, bad = space[data["fn"]], None
def same(a, b):
    if type(a) is tuple: a = list(a)
    if type(a) is list and type(b) is list: return len(a) == len(b) and all(map(same, a, b))
    return type(a) is type(b) and a == b
for i, (args, want) in enumerate(data["tests"]):
    try: got = f(*args)
    except Exception as e: bad = f"test {i}: {type(e).__name__}: {e}"[:300]; break
    if not same(got, want): bad = f"test {i}: got {got!r:.120}, wanted {want!r:.120}"; break
real_out.write(data["token"] + (bad or "PASS"))
'''

def grade(task, text):
    """Runs an answer in its own process and folder with a time limit. A guard against accidents, not a prison."""
    blocks = re.findall(r"```[ \t]*(?:python|py|python3)?[ \t]*\r?\n(.*?)```", text, re.S | re.I)
    code = next((b for b in reversed(blocks) if f"def {task['id']}" in b), None)
    if code is None:
        return False, "no code block with the function"
    token = os.urandom(8).hex() + ":"
    keep = {k: v for k, v in os.environ.items() if k.upper() in ("PATH", "SYSTEMROOT", "TEMP", "TMP")}
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) if sys.version_info >= (3, 10) else tempfile.TemporaryDirectory() as d:
        d = pathlib.Path(d)
        (d / "answer.py").write_text(code, encoding="utf-8")
        (d / "run.py").write_text(RUNNER, encoding="utf-8")
        (d / "case.json").write_text(json.dumps({"fn": task["id"], "tests": task["tests"], "token": token}), encoding="utf-8")
        try:
            r = subprocess.run([sys.executable, "-I", "run.py"], cwd=d, env=keep, capture_output=True, timeout=20)
        except subprocess.TimeoutExpired:
            return False, "too slow (20 s limit)"
    out = r.stdout.decode("utf-8", "replace")
    if not out.startswith(token):
        return False, "stopped before finishing: " + (r.stderr.decode("utf-8", "replace").strip()[-300:] or "no error shown")
    return out == token + "PASS", out[len(token):]

def coding(server, m, tasks, passes, out):
    """Every task, with no system prompt and with ours. Each answer is saved as soon as it is graded."""
    ours = (HERE / "prompts" / "coding.md").read_text(encoding="utf-8")
    done = {(r["prompt"], r["task"], r["pass"]) for r in read_lines(out)}
    todo = [(p, t, arm) for p in range(passes) for t in tasks for arm in ("none", "ours") if (arm, t["id"], p) not in done]
    if not todo:
        return
    with server as s:
        for k, (p, t, arm) in enumerate(todo, 1):
            msgs = ([{"role": "system", "content": ours}] if arm == "ours" else []) + [{"role": "user", "content": t["prompt"]}]
            t0 = time.time()
            a = s.chat(msgs, max_tokens=MAX_ANSWER, seed=1000 + p, **m["sampling"])
            c = a["choices"][0]
            text = c["message"].get("content") or ""
            ok, why = grade(t, text)
            row = {"date": now(), "prompt": arm, "task": t["id"], "pass": p, "ok": ok, "why": why,
                   "cut_off": c.get("finish_reason") == "length", "tokens": a["usage"]["completion_tokens"],
                   "seconds": round(time.time() - t0, 1), "command": s.cmd, "sampling": m["sampling"], "answer": text,
                   "thinking": c["message"].get("reasoning_content")}
            torn = out.exists() and out.stat().st_size and not out.read_bytes().endswith(b"\n")   # last run was cut mid-line
            with open(out, "a", encoding="utf-8") as f:
                f.write("\n" * bool(torn) + json.dumps(row) + "\n")
            print(f"  {k:3}/{len(todo)}  {t['id']:20} prompt: {arm:5} {'PASS' if ok else 'FAIL'}  "
                  f"{row['tokens']} tokens, {row['seconds']:.0f} s" + ("" if ok else f"  ({why[:70]})"), flush=True)

def read_lines(path):
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines() if path.exists() else []:
        try:
            rows.append(json.loads(line))
        except ValueError:
            pass   # a line cut short by Ctrl+C: that answer is simply asked again
    return rows


# ---------- one model from start to finish ----------

def test_model(cfg, name, a):
    m = cfg["models"][name]
    model = pathlib.Path(a.file).resolve() if a.file else HERE / "models" / m["main"]
    if not a.server and not model.exists():
        sys.exit(f"{model} was not found.")
    out = HERE / "results" / f"{name}-{a.tag}{'-quick' if a.quick else ''}"
    out.mkdir(parents=True, exist_ok=True)
    log = out / "engine.log"
    info = {"model": name, "title": f"{name} on {a.server}" if a.server else model.name if a.file else m["title"], "tag": a.tag, "quick": a.quick,
            "file": {"sha256": "unknown, chosen in the other app: " + (a.served_name or "")} if a.server else file_id(model),
            "engine_folder": a.server or str(exe("llama-server").parent), "context": CTX,
            "fit_margin_mib": MARGIN, "effort": m["effort"], "sampling": m["sampling"], "gpu": smi("name"), "driver": smi("driver_version")}
    old = load(out / "info.json")
    if old and old["file"]["sha256"] != info["file"]["sha256"]:
        sys.exit(f"{out.name} holds results for a different model file. Pick another --tag.")
    save(out / "info.json", info)
    print(f"\n=== {info['title']} ===")
    runs = 2 if a.quick else 5
    draft = [x.replace("{models}", str(HERE / "models")) for x in m["draft_args"]]
    effort = ["--reasoning-effort", m["effort"]]
    steps = [("engine", "engine speed", lambda: engine_speed(model, runs, log)),
             ("chat", "chat speed", lambda: chat_speed(Server(model, effort, log), runs)),
             ("chat-draft", "chat speed with the drafter", lambda: chat_speed(Server(model, effort + draft, log), runs)),
             ("many", "1 to 4 chats at once", lambda: many_chats(model, effort, runs, log)),
             ("many-draft", "1 to 4 chats at once with the drafter", lambda: many_chats(model, effort + draft, runs, log))]
    if a.server:
        steps = [("chat", "chat speed", lambda: chat_speed(Running(a.server, a.served_name, m["effort"]), runs))]
    for key, title, work in steps:
        f = out / (key + ".json")
        if f.exists() and "error" not in load(f):
            print(f"{title}: already measured")
            continue
        print(f"{title}: running ...", flush=True)
        try:
            save(f, work())
        except (RuntimeError, OSError, ValueError, KeyError) as e:
            save(f, {"date": now(), "error": f"{type(e).__name__}: {e}"})
            print(f"  FAILED: {e}")
    speed = {k: ((load(out / (k + ".json"), {}).get("write_tokens_per_s") or {}).get("short") or {}).get("median", 0)
             for k in ("chat", "chat-draft")}
    if not any(speed.values()):
        print("Skipping the coding test, because the model did not run.")
        return
    use_draft = speed["chat-draft"] > speed["chat"]
    if not (HERE / "tasks.json").exists():
        print("Skipping the coding test: tasks.json is not in this copy of the kit.")
        return
    tasks = load(HERE / "tasks.json")
    tasks = tasks[::4] if a.quick else tasks
    print(f"coding test: {len(tasks)} tasks, with and without our system prompt"
          + ("" if a.server else f", drafter {'on' if use_draft else 'off'}"))
    try:
        server = Running(a.server, a.served_name, m["effort"]) if a.server else Server(model, effort + (draft if use_draft else []), log)
        coding(server, m, tasks, 1 if a.quick else a.passes, out / "coding.jsonl")
    except (RuntimeError, OSError, ValueError, KeyError) as e:
        print(f"  coding test stopped: {type(e).__name__}: {e}\n  Run the same command again to carry on.")


# ---------- report ----------

def wilson(k, n):
    """95% range for a pass rate."""
    if not n:
        return 0, 0
    z, p = 1.96, k / n
    mid, half = p + z * z / (2 * n), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return max(0, 100 * (mid - half) / (1 + z * z / n)), min(100, 100 * (mid + half) / (1 + z * z / n))

def show(s):
    return f"{s['median']} ({s['min']} to {s['max']}, {s['runs']} runs)" if s else "not measured"

def report():
    lines = ["# Test results", "", f"Made {now()}. Every number here was measured on this PC by `bench.py`. "
             "Exact commands, file fingerprints and raw answers are in the folder named in each heading.", ""]
    for d in sorted((HERE / "results").glob("*/info.json")):
        i, d = load(d), d.parent
        lines += [f"## {i['title']} (`results/{d.name}`)", "",
                  f"GPU {i['gpu']}, driver {i['driver']}, context {i['context']}, thinking effort {i['effort']}.", "",
                  "| Test | Tokens per second: middle (lowest to highest) | VRAM: peak, and in use before |", "|---|---|---|"]
        vram = lambda r: f"{r['vram']['peak_mib']} MiB, {r['vram']['before_mib']} MiB" if r["vram"]["peak_mib"] else "not measured"
        for key, title in (("engine", None), ("chat", "chat, as the app is set up" if i["engine_folder"].startswith("http") else "chat, no drafter"),
                           ("chat-draft", "chat, drafter on"), ("many", "no drafter"), ("many-draft", "drafter on")):
            if key != "chat" and i["engine_folder"].startswith("http"):
                continue
            r = load(d / (key + ".json"))
            if not r or "error" in r:
                lines.append(f"| {title or 'engine'} | {'FAILED: ' + r['error'] if r else 'not run yet'} | |")
            elif key == "engine":
                lines += [f"| engine build {r['build']}, {t['test']} tokens | {show(t['tokens_per_s'])} | {vram(r)} |" for t in r["tests"]]
            elif key.startswith("many"):
                lines += [f"| {n} chat(s) at once, added together, {title} | {show(t)} | {vram(r)} |" for n, t in r["total_tokens_per_s"].items()]
            else:
                for kind, t in r["write_tokens_per_s"].items():
                    kept = r["draft_accepted"][kind]
                    lines.append(f"| {title}, {kind}{'' if kept is None else f', {kept:.0%} of drafted tokens kept'} | {show(t)} | {vram(r)} |")
        rows = read_lines(d / "coding.jsonl")
        if rows:
            lines += ["", "| Coding test | Passed | 95% range | Cut off | Tokens per answer (middle) |", "|---|---|---|---|---|"]
            for arm, title in (("none", "no system prompt"), ("ours", "our system prompt")):
                r = [x for x in rows if x["prompt"] == arm]
                if r:
                    k, (lo, hi) = sum(x["ok"] for x in r), wilson(sum(x["ok"] for x in r), len(r))
                    lines.append(f"| {title} | {k} of {len(r)} | {lo:.0f}% to {hi:.0f}% | {sum(x['cut_off'] for x in r)} | "
                                 f"{statistics.median(x['tokens'] for x in r):.0f} |")
        lines.append("")
    lines += ["The coding test is small, so it only shows big changes. If the ranges of two versions overlap, the difference may be luck.", ""]
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n" + "\n".join(lines) + f"\nSaved: {HERE / 'results' / 'REPORT.md'}")


def main():
    cfg = load(HERE / "models.json")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", nargs="*", help="glimmer, qwen4, bonsai or report (default: glimmer and qwen4)")
    p.add_argument("--quick", action="store_true")
    p.add_argument("--file", help="your own .gguf, tested with the settings of the named model")
    p.add_argument("--server", help="address of another app that is already running with the model loaded")
    p.add_argument("--served-name", help="the model's name in that app, if it needs one")
    p.add_argument("--tag", default="baseline", help="name for this set of results")
    p.add_argument("--passes", type=int, default=1, help="times each coding task is asked, per prompt; raising it later only adds the missing answers")
    a = p.parse_args()
    if a.what == ["report"]:
        return report()
    names = a.what or [n for n, m in cfg["models"].items() if not m.get("only_if_named")]
    if set(names) - set(cfg["models"]):
        p.error("choose from: " + ", ".join(cfg["models"]) + ", report")
    if (a.file or a.server) and (len(names) != 1 or a.tag == "baseline"):
        p.error("--file and --server need one model name and their own --tag")
    driver = smi("driver_version")
    if driver and float(driver.split(".")[0]) < cfg["engine"]["min_driver"]:
        sys.exit(f"The NVIDIA driver is {driver}, and this engine build needs {cfg['engine']['min_driver']} or newer. "
                 "Update it yourself when it suits you; this script never touches drivers.")
    if os.name == "nt":   # keep the PC awake until this program ends, downloads included; no setting is changed
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
    if not a.server:
        try:
            get_files(cfg, names, a.file)
        except KeyboardInterrupt:
            sys.exit("\nStopped. Run the same command again to carry on with the downloads.")
    try:
        for n in names:
            test_model(cfg, n, a)
    except KeyboardInterrupt:
        print("\nStopped. Run the same command again to carry on.")
    report()


if __name__ == "__main__":
    main()

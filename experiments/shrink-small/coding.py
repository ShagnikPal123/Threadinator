"""Real coding score: HumanEval, 164 Python tasks, greedy answers through llama-server, each answer run against the task's own tests.
Model-written code runs as user 'nobody' in a private network and temp folder with time and memory limits.
usage: python coding.py HumanEval.jsonl.gz RESULTS.json model.gguf [more.gguf ...]"""
import gzip, json, os, re, subprocess, sys, tempfile, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
data, res, *models = sys.argv[1:]; tasks = [json.loads(l) for l in gzip.open(data, "rt")]; PORT = 8077
STOP = ["\nclass ", "\ndef ", "\n#", "\n@", "\nprint", "\nif ", "\n```", "<|endoftext|>", "<|im_end|>"]
def ask(t):
    r = urllib.request.Request(f"http://127.0.0.1:{PORT}/completion", json.dumps(dict(prompt=t["prompt"], n_predict=320, temperature=0, stop=STOP, cache_prompt=False)).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(r, timeout=900))["content"]
def check(t, a):
    d = tempfile.mkdtemp(); os.chmod(d, 0o755); f = d + "/t.py"; open(f, "w").write(t["prompt"] + a + "\n" + t["test"] + f"\ncheck({t['entry_point']})\nprint('PASSED_ALL')\n"); os.chmod(f, 0o644)
    try: return "PASSED_ALL" in subprocess.run(["unshare", "-n", "setpriv", "--reuid=65534", "--regid=65534", "--clear-groups", "prlimit", "--as=1000000000", "--cpu=10", "--fsize=1000000", "--nproc=64", "/usr/bin/env", "-i", sys.executable, "-I", f], cwd=d, capture_output=True, text=True, timeout=15).stdout
    except subprocess.TimeoutExpired: return False
assert check(tasks[0], tasks[0]["canonical_solution"]) and not check(tasks[0], "    return None")
assert sum(ThreadPoolExecutor(4).map(lambda t: check(t, t["canonical_solution"]), tasks)) == 164, "the reference answers must all pass"
for m in models:
    s = subprocess.Popen([os.environ["LLAMA_LIB"] + "/llama-server", "-m", m, "--host", "127.0.0.1", "--port", str(PORT), "-c", "8192", "-np", "8", "-t", "4"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(120):
            try: urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2); break
            except Exception: time.sleep(1)
        t0 = time.time(); ans = list(ThreadPoolExecutor(8).map(ask, tasks))
    finally: s.terminate(); s.wait()
    ok = list(ThreadPoolExecutor(4).map(check, tasks, ans)); out = json.load(open(res)) if os.path.exists(res) else {}; n = os.path.basename(m).removesuffix(".gguf")
    out[n] = dict(passed=sum(ok), of=164, per_task=[int(b) for b in ok], date=time.strftime("%Y-%m-%d")); json.dump(out, open(res, "w")); print(f"{n}: {sum(ok)} of 164 = {100*sum(ok)/164:.1f}%  ({time.time()-t0:.0f}s)", flush=True)

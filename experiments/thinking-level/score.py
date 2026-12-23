"""Runs every saved answer against the shown tests and the hidden tests. usage: python score.py tasks.json answers.jsonl scores.json
Model-written code runs as user nobody with no network (Linux, needs root)."""
import json, os, re, shutil, subprocess, sys, tempfile, time
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "curious"))
from sandbox import run, eq
PRE = "import sys, math, heapq, bisect, itertools, functools, collections, string, re, random, operator\nfrom typing import *\nfrom collections import *\nfrom itertools import *\nfrom functools import *\nfrom heapq import *\nfrom bisect import *\nfrom math import *\nsys.setrecursionlimit(200000)\n"
CALL = '''
import json,sys,signal
_real=sys.stdout; sys.stdout=sys.stderr
exec(open("c.py").read(), globals())
def _t(*a): raise TimeoutError()
signal.signal(signal.SIGALRM,_t)
for _l in open("in.json").read().split("\\n@@next\\n"):
    signal.alarm(6)
    try: _r=json.dumps(getattr(Solution(),sys.argv[1])(*[json.loads(x) for x in _l.split("\\n") if x.strip()]))
    except BaseException as _e: _r="error "+type(_e).__name__
    signal.alarm(0); _real.write("\\n@@"+_r); _real.flush()
'''
def code_of(s):
    b = re.findall(r"```(?:python|py|python3)?[ \t]*\n(.*?)```", s, re.S)
    return b[-1] if b else ""
def box(d, args, inp, cpu, wall):
    try: p = subprocess.run(["unshare", "-n", "setpriv", "--reuid=65534", "--regid=65534", "--clear-groups", "prlimit", "--as=2000000000", f"--cpu={cpu}", "--fsize=50000000", "--nproc=64", "/usr/bin/env", "-i", sys.executable, "-I", *args], cwd=d, input=inp, capture_output=True, text=True, timeout=wall)
    except (subprocess.TimeoutExpired, UnicodeError): return None
    return p.stdout if p.returncode == 0 or args[0] == "h.py" else None
def num(a):
    try: return float(a)
    except ValueError: return None
def alike(a, b):
    a, b = a.split(), b.split()
    return len(a) == len(b) and all(x == y or ("." in y and num(x) is not None and num(y) is not None and abs(num(x) - num(y)) <= 1e-6 * max(1, abs(num(y)))) for x, y in zip(a, b))
def passes(t, code, tests):
    if not code.strip(): return False
    if t["mode"] == "assert":
        if isinstance(tests, str): return bool(run(PRE + code, None, [], tests))
        r = run(PRE + code, t["entry"], [h[0] for h in tests]); return bool(r) and len(r) == len(tests) and all(x[0] == "ok" and eq(x[1], h[1]) for x, h in zip(r, tests))
    d = tempfile.mkdtemp()
    try:
        os.chmod(d, 0o755)
        files = {"c.py": PRE + code} if t["mode"] == "stdin" else {"c.py": PRE + code, "h.py": CALL, "in.json": "\n@@next\n".join(i for i, _ in tests)}
        for n, s in files.items(): open(f"{d}/{n}", "w").write(s); os.chmod(f"{d}/{n}", 0o644)
        if t["mode"] == "stdin":
            for i, o in tests:
                g = box(d, ["c.py"], i, 6, 15)
                if g is None or not alike(g, o): return False
            return True
        g = box(d, ["h.py", t["entry"]], "", 60, 120)
        if g is None: return False
        g = g.split("\n@@")[1:]
        return len(g) == len(tests) and all(not a.startswith("error ") and eq(json.loads(a), json.loads(o)) for a, (_, o) in zip(g, tests))
    except (ValueError, UnicodeError): return False
    finally: shutil.rmtree(d, ignore_errors=True)
def one(x):
    t, a = x; c = code_of(a["text"]); s = time.time(); shown = passes(t, c, t["shown"]); s = time.time() - s
    return dict(id=t["id"], kind=t["kind"], level=a["level"], k=a["k"], out=a["out"], read=a["read"], end=a["end"], cut=a["end"] == "length", code=bool(c), shown=shown, right=passes(t, c, t["hidden"]), check_s=round(s, 2))
if __name__ == "__main__":
    T = {t["id"]: t for t in json.load(open(sys.argv[1]))}; old = {(r["id"], r["level"], r["k"]): r for r in json.load(open(sys.argv[3]))} if os.path.exists(sys.argv[3]) else {}
    A = [json.loads(l) for l in open(sys.argv[2])]
    with ProcessPoolExecutor(4) as p: new = list(p.map(one, [(T[a["id"]], a) for a in A if (a["id"], a["level"], a["k"]) not in old]))
    json.dump(list(old.values()) + new, open(sys.argv[3], "w")); print(len(old), "kept,", len(new), "scored")

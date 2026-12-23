"""Runs model-written code as user 'nobody', no network, with time and memory limits. Needs root on Linux."""
import ast, json, os, shutil, subprocess, sys, tempfile
H = '''
import json,sys
_real=sys.stdout; sys.stdout=sys.stderr
_in=json.loads(open(sys.argv[1]).read())
exec(open(sys.argv[2]).read(), globals())
_o=[]
for _a in _in["inputs"]:
    try: _r=["ok",repr(globals()[_in["entry"]](*_a))]
    except BaseException as _e: _r=["error",type(_e).__name__]
    _o.append(_r)
if _in["extra"]: exec(_in["extra"], globals())
_real.write("\\n@@"+json.dumps(_o))
'''
def run(code, entry, inputs, extra=""):
    """list of ["ok", value-as-text] or ["error", name] per input; None if the code does not load, times out or the extra line fails"""
    d = tempfile.mkdtemp()
    try:
        os.chmod(d, 0o755)
        for n, s in (("h.py", H), ("in.json", json.dumps(dict(inputs=inputs, entry=entry, extra=extra))), ("c.py", code)): open(f"{d}/{n}", "w").write(s); os.chmod(f"{d}/{n}", 0o644)
        try: o = subprocess.run(["unshare", "-n", "setpriv", "--reuid=65534", "--regid=65534", "--clear-groups", "prlimit", "--as=1000000000", "--cpu=5", "--fsize=1000000", "--nproc=64", "/usr/bin/env", "-i", sys.executable, "-I", "h.py", "in.json", "c.py"], cwd=d, capture_output=True, text=True, timeout=12).stdout
        except subprocess.TimeoutExpired: return None
        if "\n@@" not in o: return None
        r = json.loads(o.rsplit("\n@@", 1)[1]); return r if extra == "" or inputs else True
    except (ValueError, UnicodeError): return None
    finally: shutil.rmtree(d, ignore_errors=True)
def norm(v):
    if isinstance(v, str):
        try: v = ast.literal_eval(v)
        except Exception: return v
    return v
def same(a, b):
    if isinstance(a, bool) or isinstance(b, bool): return a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)): return a == b or abs(a - b) <= 1e-6 * max(1, abs(a), abs(b))
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)): return len(a) == len(b) and all(map(same, a, b))
    return a == b
def eq(text, want): return same(norm(text), norm(want) if isinstance(want, str) else want)

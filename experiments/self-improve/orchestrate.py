"""Controller (runs as root = the person's side). Never runs model code itself.
Arms: llm+memory, llm without memory, random search; plus a null control (default recipe, 3 seeds).
Keep a candidate only if its dev score beats the best by MARGIN points. Sealed test only at the very end."""
import json, os, random, re, shutil, signal, subprocess, sys, time, zlib
CODE, WORK, JUDGE = "/opt/sil/code", "/work/loop", "/srv/judge"
OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True)
ENV = ["env", "HF_HOME=/opt/hf", "HF_HUB_OFFLINE=1", "TRANSFORMERS_VERBOSITY=error", "PYTHONWARNINGS=ignore", "MALLOC_ARENA_MAX=2", "python3"]
MARGIN, PER_ARM, MAX_REJECT, GEN_CAP, BUILD_TIMEOUT, WALL = 2.0, 4, 3, 1600, 1500, 5 * 3600
RANGES = {"rounds": [1, 2], "samples_per_problem": [1, 8], "temperature": [0.3, 1.2], "train_problems": [100, 800],
          "lr": [1e-5, 1e-3], "epochs": [1, 3], "lora_r": [4, 32], "keep_per_problem": [1, 4],
          "kind_weights": {"sub3": [0, 1], "mul31": [0, 1], "add4": [0, 1]}}
DEFAULT = json.load(open(os.path.join(os.path.dirname(__file__), "default.json")))
T0 = time.time(); LOG = open(f"{OUT}/log.jsonl", "a")
def log(**k): k["t"] = round(time.time() - T0); LOG.write(json.dumps(k) + "\n"); LOG.flush(); print(json.dumps(k), flush=True)

def run(user, args, timeout, whole=False):
    # own process group, so a timeout kills the whole sandboxed tree (run 1 leaked a build past its timeout)
    p = subprocess.Popen(["unshare", "-n", "runuser", "-u", user, "--"] + ENV + args, stdout=subprocess.PIPE,
                         stderr=subprocess.PIPE, text=True, start_new_session=True)
    try: out, err = p.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        os.killpg(p.pid, signal.SIGKILL); p.communicate(); raise
    if whole: return out, err[-800:]
    return out.strip().split("\n")[-1] if p.returncode == 0 else None, err[-800:]

def clamp(p):
    r = {}
    for k, (lo, hi) in ((k, v) for k, v in RANGES.items() if k != "kind_weights"):
        v = p.get(k, DEFAULT[k]); v = float(v) if not isinstance(v, (int, float)) else v
        v = min(max(v, lo), hi); r[k] = int(round(v)) if isinstance(lo, int) else float(v)
    kw = p.get("kind_weights", {}) if isinstance(p.get("kind_weights"), dict) else {}
    r["kind_weights"] = {k: float(min(max(float(kw.get(k, 1)), 0), 1)) for k in RANGES["kind_weights"]}
    if sum(r["kind_weights"].values()) == 0: r["kind_weights"] = dict(DEFAULT["kind_weights"])
    if r["train_problems"] * r["samples_per_problem"] > GEN_CAP:
        r["samples_per_problem"] = max(1, GEN_CAP // r["train_problems"])
    return r

def build_and_judge(cid, recipe, seed):
    d = f"{WORK}/cands/{cid}"; os.makedirs(d, exist_ok=True); json.dump(recipe, open(f"{d}/recipe.json", "w"))
    subprocess.run(["chown", "-R", "loop:loop", d])
    try: out, err = run("loop", [f"{CODE}/build.py", f"{d}/recipe.json", d, str(seed)], BUILD_TIMEOUT)
    except subprocess.TimeoutExpired: out, err = None, "timeout"
    if out is None: log(ev="build_failed", cid=cid, err=err); return None
    snap = f"{JUDGE}/cands/{cid}"; shutil.rmtree(snap, ignore_errors=True)   # judge scores a frozen copy the loop cannot touch
    shutil.copytree(d, snap); subprocess.run(["chown", "-R", "judge:judge", f"{JUDGE}/cands"])
    res, err = run("judge", [f"{CODE}/judge.py", "dev", snap], 900)
    if res is None: log(ev="judge_failed", cid=cid, err=err); return None
    res = json.loads(res); res["build"] = json.load(open(f"{d}/build.json")); return res

def parse(text):
    m = re.findall(r"\{(?:[^{}]|\{[^{}]*\})*\}", text)
    for s in reversed(m):
        try: return json.loads(s)
        except Exception: pass
    return None

def rand_recipe(rng):
    r = {k: (rng.randint(*v) if isinstance(v[0], int) else rng.uniform(*v)) for k, v in RANGES.items() if k != "kind_weights"}
    r["lr"] = 10 ** rng.uniform(-5, -3); r["kind_weights"] = {k: round(rng.random(), 2) for k in RANGES["kind_weights"]}
    return clamp(r)

def load_state():
    return json.load(open(f"{OUT}/state.json")) if os.path.exists(f"{OUT}/state.json") else {"champions": {}}
def save_state(st): json.dump(st, open(f"{OUT}/state.json", "w"), indent=1)

def phase_null():
    """Null control: default recipe, 3 seeds -> the pure noise between identical recipes."""
    st = load_state(); null = []
    for s in (1, 2, 3):
        r = build_and_judge(f"null{s}", DEFAULT, s); log(ev="null", seed=s, res=r); null.append(r)
    b = max((x for x in null if x), key=lambda x: x["acc"])
    st["start"] = {"recipe": DEFAULT, "dev": b["acc"], "per_kind": b["per_kind"], "cid": b["cand"]}; save_state(st)

def phase_arm(arm, first=0, rejects=0, tries=PER_ARM, recipes=None):
    st = load_state(); best = dict(st["champions"].get(arm, st["start"]))
    hist, rng = [], random.Random(zlib.crc32(arm.encode()))
    for i in range(first, tries):
        if time.time() - T0 > WALL or rejects >= MAX_REJECT: log(ev="stop", arm=arm, why="budget" if rejects < MAX_REJECT else "rejects"); break
        cid = f"{arm}{i}"
        if recipes and i in recipes: recipe, why = recipes[i], "reused proposal from the interrupted run"
        elif arm == "random": recipe, why = rand_recipe(rng), "random"
        else:
            sp = f"{WORK}/state_{cid}.json"
            json.dump({"ranges": RANGES, "gen_cap": GEN_CAP, "best": best, "seed": 100 + i,
                       "history": hist if arm == "llm_memory" else []}, open(sp, "w")); subprocess.run(["chown", "loop:loop", sp])
            try: text, _ = run("loop", [f"{CODE}/propose.py", sp], 900, whole=True)
            except subprocess.TimeoutExpired: text = ""
            p = parse(text or ""); why = (text or "").strip()[:300]
            if p is None: log(ev="bad_proposal", cid=cid, text=why); rejects += 1; continue
            recipe = clamp(p)
            if any(h["recipe"] == recipe for h in hist) or recipe == best["recipe"]: log(ev="repeat", cid=cid); rejects += 1; continue
        res = build_and_judge(cid, recipe, 1000 + i)
        if res is None: rejects += 1; continue
        keep = res["acc"] >= best["dev"] + MARGIN
        note = (f"kept (beat {best['dev']}%)" if keep else f"rejected (needed {round(best['dev'] + MARGIN, 2)}%)") + \
               f"; self-training solved {res['build']['rounds'][-1]['solved']} of {res['build']['rounds'][-1]['problems']} problems"
        hist.append({"recipe": recipe, "dev": res["acc"], "per_kind": res["per_kind"], "note": note})
        log(ev="candidate", arm=arm, cid=cid, recipe=recipe, why=why, dev=res["acc"], per_kind=res["per_kind"], build=res["build"], keep=keep)
        if keep: best, rejects = {"recipe": recipe, "dev": res["acc"], "per_kind": res["per_kind"], "cid": res["cand"]}, 0
        else: rejects += 1
    st = load_state(); st["champions"][arm] = best; save_state(st); log(ev="champion", arm=arm, best=best)

def phase_test():
    """Sealed test, once, at the end: base, the 3 null builds, each arm's champion."""
    st = load_state(); done = set()
    for name, cand in [("base", "base")] + [(f"null{s}", f"{JUDGE}/cands/null{s}") for s in (1, 2, 3)] + \
            [(a, b["cid"]) for a, b in st["champions"].items()]:
        if cand in done: log(ev="test_same_as_earlier", name=name, cand=cand); continue
        done.add(cand); res, err = run("judge", [f"{CODE}/judge.py", "test", cand], 900)
        log(ev="test", name=name, cand=cand, res=json.loads(res) if res else err)
    log(ev="done")

if __name__ == "__main__":
    # usage: orchestrate.py OUTDIR all | null | arm NAME [first rejects tries] | test
    what = sys.argv[2] if len(sys.argv) > 2 else "all"
    if what in ("all", "null"): phase_null()
    if what == "all":
        for a in ("llm_memory", "llm_nomemory", "random"): phase_arm(a)
    if what == "arm":
        a = sys.argv[3]; f, r, t = (int(x) for x in (sys.argv[4:7] if len(sys.argv) > 6 else (0, 0, PER_ARM)))
        rec = json.load(open(sys.argv[7])) if len(sys.argv) > 7 else None
        phase_arm(a, f, r, t, {int(k): v for k, v in rec.items()} if rec else None)
    if what in ("all", "test"): phase_test()

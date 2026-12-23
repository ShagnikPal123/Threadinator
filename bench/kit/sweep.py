#!/usr/bin/env python3
"""Which drafting setting makes Glimmer fastest, does it stay fast in long chats, and do the answers stay the same?
Goes in the kit folder beside bench.py, and uses the model files that bench.py downloaded. Standard library only.

  python sweep.py                  5 runs of everything
  python sweep.py --quick          2 runs, short and 6,000-token chats only
  python sweep.py --only off d7    just these settings
  python sweep.py --args "-ctk q8_0 -ctv q8_0" --tag kv8      add engine flags to every setting

It carries on where it stopped. Results: results/sweep-TAG/ (raw) and results/sweep-TAG/SPEED.md (table).
"""
import argparse, json, pathlib, random, shlex, statistics, sys
import bench

DFLASH = ["-md", "{draft}", "-ngld", "99"]
LOOKUP = ["--spec-ngram-simple-size-n", "12", "--spec-ngram-simple-size-m", "24"]
# "Lookup" copies from text already in the chat. It costs no VRAM. llama.cpp tries it first and the drafter second.
# Not ngram-map-k: in b13598 it stops finding text after the engine served a longer, different chat (see SPEED_PLAN.md).
SETTINGS = {
    "off":        ("no drafting", []),
    "d15":        ("drafter, 15 words", DFLASH + ["--spec-type", "draft-dflash", "--spec-draft-n-max", "15"]),
    "d7":         ("drafter, 7 words", DFLASH + ["--spec-type", "draft-dflash", "--spec-draft-n-max", "7"]),
    "d15+cut":    ("drafter 15, stops when unsure", DFLASH + ["--spec-type", "draft-dflash", "--spec-draft-n-max", "15", "--spec-draft-p-min", "0.4"]),
    "look":       ("lookup only", ["--spec-type", "ngram-simple"] + LOOKUP),
    "d7+look":    ("lookup, then drafter 7", DFLASH + ["--spec-type", "ngram-simple,draft-dflash", "--spec-draft-n-max", "7"] + LOOKUP),
    "d15+look":   ("lookup, then drafter 15", DFLASH + ["--spec-type", "ngram-simple,draft-dflash", "--spec-draft-n-max", "15"] + LOOKUP),
    "d7+sample":  ("drafter 7, sampled drafts", DFLASH + ["--spec-type", "draft-dflash", "--spec-draft-n-max", "7", "--spec-draft-sampling", "probabilistic"]),
}
THINK = 60                         # thinking tokens allowed, so that the answer is what gets timed, not the thinking
DEPTHS = (0, 6000, 24000)          # tokens of other text between the file and the question
JOBS = ("new code", "edit a file", "prose")

FILE = '''class Shelf:
    """Keeps books in order and lends them out."""

    def __init__(self, name, limit=50):
        self.name = name
        self.limit = limit
        self.books = {}
        self.lent = {}

    def add(self, code, title, author, year):
        if code in self.books:
            raise ValueError(f"{code} is already on {self.name}")
        if len(self.books) >= self.limit:
            raise ValueError(f"{self.name} is full")
        self.books[code] = {"title": title, "author": author, "year": year}

    def lend(self, code, reader, day):
        if code not in self.books:
            raise KeyError(code)
        if code in self.lent:
            raise ValueError(f"{code} is already lent to {self.lent[code][0]}")
        self.lent[code] = (reader, day)

    def take_back(self, code, day):
        reader, start = self.lent.pop(code)
        return {"reader": reader, "days": day - start}

    def late(self, day, allowed=21):
        out = []
        for code, (reader, start) in sorted(self.lent.items()):
            if day - start > allowed:
                out.append((code, reader, day - start - allowed))
        return out

    def by_author(self, author):
        return sorted(b["title"] for b in self.books.values() if b["author"] == author)
'''
ASK = {
    "new code": "Write a Python class RateLimiter with a token bucket, a sliding window mode and unit tests. Code first, then two sentences.",
    "edit a file": "Rename the method take_back to give_back in the Shelf class and make the default limit 80. Reply with the whole file and nothing else.",
    "prose": "Write a short story about a lighthouse keeper who repairs an old radio.",
}


def history(words, per_token, seed):
    """A long, varied earlier part of the chat. The file to edit comes first, so in long chats it is far behind."""
    r, out, size = random.Random(seed), [], 0
    while size < words * per_token:
        a, b, c = r.randrange(10**4), r.randrange(10**4), r.choice(["queue", "cache", "parser", "timer", "socket", "index"])
        out.append(r.choice([
            f"Note {a}: the {c} took {b} ms after the change, so we keep it.",
            f"def {c}_{a}(x, step={b % 97}):\n    return [v * {a % 13 + 2} + step for v in x if v % {b % 7 + 2}]",
            f"Ticket {a}: users saw the {c} stop at {b}. Cause unknown, look at log {a + b}."]))
        size += len(out[-1]) + 1
    return "\n".join(out)


def messages(job, depth, per_token):
    parts = [f"This is shelf.py:\n```python\n{FILE}```"]
    if depth:
        parts.append("Project notes, for reference only:\n" + history(depth, per_token, depth))
    return [{"role": "user", "content": "\n\n".join(parts + [ASK[job]])}]


def timed(s, msgs, seed, temperature, tokens):
    a = s.chat(msgs, max_tokens=tokens, seed=seed, cache_prompt=True, reasoning_budget_tokens=THINK, **temperature)
    t = a["timings"]
    n, kept = t["predicted_n"], t.get("draft_n_accepted") or 0
    passes = max(1, n - kept)              # every pass writes one word of its own plus the drafted words it keeps
    return {"tok_s": t["predicted_per_second"], "tokens": n, "drafted": t.get("draft_n") or 0, "kept": kept,
            "words_per_pass": n / passes, "ms_per_pass": t["predicted_ms"] / passes,
            "prompt_tokens": a["usage"]["prompt_tokens"]}


def scores(s, msgs, tokens):
    a = s.chat(msgs, max_tokens=tokens, seed=1, temperature=0, logprobs=True, top_logprobs=2, cache_prompt=False, reasoning_budget_tokens=THINK)
    return [(c["token"], c["logprob"], [x["logprob"] for x in c["top_logprobs"]]) for c in a["choices"][0]["logprobs"]["content"]]


def compare(ref, got):
    """Same words? If not, was the first different word a near tie? And how far apart are the scores before it?"""
    same = next((i for i, (a, b) in enumerate(zip(ref, got)) if a[0] != b[0]), min(len(ref), len(got)))
    gaps = [abs(a[1] - b[1]) for a, b in zip(ref[:same], got[:same])]
    out = {"tokens": len(ref), "same_until": same, "identical": same == len(ref) == len(got),
           "score_gap_max": max(gaps, default=0), "score_gap_middle": statistics.median(gaps) if gaps else 0}
    if same < min(len(ref), len(got)) and len(ref[same][2]) == 2:
        out["lead_of_first_choice"] = ref[same][2][0] - ref[same][2][1]   # near 0 = a coin flip in the plain engine too
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--quick", action="store_true")
    p.add_argument("--only", nargs="*", choices=list(SETTINGS))
    p.add_argument("--tag", default="glimmer")
    p.add_argument("--args", default="", help="extra engine flags for every setting")
    p.add_argument("--file", help="another main model file")
    p.add_argument("--draft", help="another drafter file")
    p.add_argument("--spec-type", help="replace draft-dflash, for drafters of another kind")
    p.add_argument("--effort", default="low", help="thinking effort, low so that the answer itself is what gets timed")
    p.add_argument("--tokens", type=int, default=400)
    p.add_argument("--depths", type=int, nargs="*")
    a = p.parse_args()
    cfg = bench.load(bench.HERE / "models.json")
    if not (a.file and a.draft):
        bench.get_files(cfg, ["glimmer"], a.file)
    m = cfg["models"]["glimmer"]
    models = bench.HERE / "models"
    main_file = pathlib.Path(a.file or models / m["main"]).resolve()
    draft = pathlib.Path(a.draft or models / m["draft_args"][1].split("/")[-1]).resolve()
    out = bench.HERE / "results" / f"sweep-{a.tag}{'-quick' if a.quick else ''}"
    out.mkdir(parents=True, exist_ok=True)
    runs = 2 if a.quick else 5
    depths = a.depths if a.depths is not None else DEPTHS[:2] if a.quick else DEPTHS
    ids = {"main": bench.file_id(main_file)["sha256"], "draft": bench.file_id(draft)["sha256"], "extra": a.args,
           "effort": a.effort, "think": THINK, "tokens": a.tokens, "depths": list(depths)}
    old = bench.load(out / "info.json")
    if old and old["ids"] != ids:
        sys.exit(f"{out.name} holds results for other files or settings. Pick another --tag.")
    bench.save(out / "info.json", {"ids": ids, "date": bench.now(), "gpu": bench.smi("name"), "driver": bench.smi("driver_version")})
    ref = bench.load(out / "answers-off.json", {})
    names = a.only or list(SETTINGS)
    if "off" not in names and not ref:
        names = ["off"] + names            # the plain engine is what every answer is compared with
    for name in sorted(names, key=list(SETTINGS).index):
        f = out / f"{name}.json"
        if f.exists() and "error" not in bench.load(f):
            print(f"{name}: already measured")
            continue
        title, flags = SETTINGS[name]
        flags = [x.replace("{draft}", str(draft)) for x in flags]
        if a.spec_type:
            flags = [x.replace("draft-dflash", a.spec_type) for x in flags]
        print(f"{name}: {title} ...", flush=True)
        server = bench.Server(main_file, ["--reasoning-effort", a.effort] + flags + shlex.split(a.args), out / "engine.log")
        part = out / f"{name}.part.json"        # saved after every job, so a stopped machine loses one job at most
        rows, same, answers = bench.load(part) or ([], {}, {})
        try:
            with bench.Vram() as v, server as s:
                one = s.chat([{"role": "user", "content": history(1000, 4, 9)}], max_tokens=8, temperature=0)
                per_token = len(history(1000, 4, 9)) / one["usage"]["prompt_tokens"]
                for depth in depths:
                    for job in JOBS:
                        msgs = messages(job, depth, per_token)
                        key = f"{job} @ {depth}"
                        if key in answers:
                            continue
                        got = scores(s, msgs, min(200, a.tokens))
                        answers[key] = got
                        if name != "off":
                            same[key] = compare(ref[key], got)
                        for i in range(runs):
                            for kind, t in (("fixed", {"temperature": 0}), ("normal", m["sampling"])):
                                rows.append({"job": job, "depth": depth, "sampling": kind, "run": i,
                                             **timed(s, msgs, 1 + i, t, a.tokens)})
                        bench.save(part, [rows, same, answers])
                        now = [r["tok_s"] for r in rows if r["job"] == job and r["depth"] == depth]
                        print(f"   {key:22} {statistics.median(now):7.1f} tokens/s", flush=True)
            if name == "off":
                ref = answers
                bench.save(out / "answers-off.json", answers)
            bench.save(f, {"date": bench.now(), "title": title, "command": server.cmd, "vram": v.result(), "rows": rows, "same": same})
        except (RuntimeError, OSError, ValueError, KeyError) as e:
            bench.save(f, {"date": bench.now(), "title": title, "command": server.cmd, "error": f"{type(e).__name__}: {e}"})
            print(f"   FAILED: {e}")
            if name == "off":
                sys.exit("The plain engine did not run, so there is nothing to compare with.")
    report(out, depths)


def report(out, depths):
    info = bench.load(out / "info.json")
    lines = ["# Drafting settings compared", "", f"Measured on {info['gpu']}, driver {info['driver']}, {info['date']}. "
             f"Files, exact commands and every run are in this folder. Middle value (lowest to highest).", ""]
    data = {n: bench.load(out / f"{n}.json") for n in SETTINGS if (out / f"{n}.json").exists()}
    good = {n: d for n, d in data.items() if "error" not in d}
    pick = lambda d, job, depth, kind: [r for r in d["rows"] if (r["job"], r["depth"], r["sampling"]) == (job, depth, kind)]
    for kind, words in (("normal", "normal chat sampling"), ("fixed", "temperature 0")):
        for depth in depths:
            lines += [f"## Tokens per second, {depth or 'no'} tokens of earlier chat, {words}", "",
                      "| Setting | " + " | ".join(JOBS) + " | Slowest job against plain |", "|---|" + "---|" * (len(JOBS) + 1)]
            for n, d in good.items():
                cells, gains = [], []
                for job in JOBS:
                    v = bench.spread([r["tok_s"] for r in pick(d, job, depth, kind)])
                    base = bench.spread([r["tok_s"] for r in pick(good["off"], job, depth, kind)]) if "off" in good else None
                    w = statistics.median(r["words_per_pass"] for r in pick(d, job, depth, kind))
                    ms = statistics.median(r["ms_per_pass"] for r in pick(d, job, depth, kind))
                    cells.append(f"{v['median']:.0f} ({v['min']:.0f} to {v['max']:.0f}); {w:.1f} words x {ms:.0f} ms")
                    if base:
                        gains.append(v["median"] / base["median"])
                lines.append(f"| {n}: {d['title']} | " + " | ".join(cells) + f" | {min(gains):.2f}x |" if gains else f"| {n} | " + " | ".join(cells) + " | |")
            lines.append("")
    lines += ["\"3.0 words x 25 ms\" means each pass of the big model took 25 ms and wrote 3.0 words.", "",
              "## Do the answers stay the same? (temperature 0, against no drafting)", "",
              "| Setting | Identical answers | Largest score gap before any difference | First difference: lead of the plain engine's first choice |", "|---|---|---|---|"]
    for n, d in good.items():
        if d["same"]:
            s = list(d["same"].values())
            leads = [f"{x['lead_of_first_choice']:.3f}" for x in s if "lead_of_first_choice" in x]
            lines.append(f"| {n} | {sum(x['identical'] for x in s)} of {len(s)} | {max(x['score_gap_max'] for x in s):.4f} | {', '.join(leads) or 'none'} |")
    lines += ["", "A difference with a lead near 0 is a coin flip caused by rounding. A lead above about 0.5 is a real change: do not use that setting.", "",
              "| Setting | VRAM peak | in use before |", "|---|---|---|"]
    lines += [f"| {n} | {d['vram']['peak_mib']} MiB | {d['vram']['before_mib']} MiB |" for n, d in good.items()]
    lines += [f"\n{n} FAILED: {d['error']}" for n, d in data.items() if "error" in d]
    (out / "SPEED.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + "\n".join(lines) + f"\n\nSaved: {out / 'SPEED.md'}")


if __name__ == "__main__":
    main()

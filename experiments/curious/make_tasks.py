"""Builds the two task sets. usage: python make_tasks.py MbppPlus.jsonl.gz tasks.json
rule: a hidden rule on number lists, made fresh from a random seed, so no model has seen it. 5 examples shown, 12 hidden inputs decide the score.
code: MBPP+ Python tasks. One example shown, the hidden tests decide the score. Public tasks, so models may have seen some.
split 'dev' is for writing the prompts. split 'test' is run once, after everything is fixed."""
import gzip, itertools, json, random, re, sys
from sandbox import run
R = random.Random(20261223)
O = {"sort": sorted, "reverse": lambda x: x[::-1], "sort_desc": lambda x: sorted(x, reverse=True), "dedupe": lambda x: list(dict.fromkeys(x)),
     "drop_first": lambda x: x[1:], "drop_last": lambda x: x[:-1], "evens": lambda x: [v for v in x if v % 2 == 0], "odds": lambda x: [v for v in x if v % 2],
     "gt5": lambda x: [v for v in x if v > 5], "lt10": lambda x: [v for v in x if v < 10], "double": lambda x: [2 * v for v in x], "plus3": lambda x: [v + 3 for v in x],
     "square": lambda x: [v * v for v in x], "runsum": lambda x: list(itertools.accumulate(x)), "diffs": lambda x: [b - a for a, b in zip(x, x[1:])],
     "swap_ends": lambda x: x[-1:] + x[1:-1] + x[:1] if len(x) > 1 else x, "every2": lambda x: x[::2], "add_index": lambda x: [v + i for i, v in enumerate(x)],
     "times_index": lambda x: [v * i for i, v in enumerate(x)], "append_len": lambda x: x + [len(x)], "append_max": lambda x: x + [max(x, default=0)],
     "rotate": lambda x: x[1:] + x[:1], "mod7": lambda x: [v % 7 for v in x], "max_minus": lambda x: [max(x, default=0) - v for v in x]}
PAIRS = list(itertools.product(O, O))   # only used to reject puzzles that a two-step rule could also explain
for k in (2, 3, 4, 5, 6, 7, 8, 9):
    O |= {f"plus{k}": lambda x, k=k: [v + k for v in x], f"times{k}": lambda x, k=k: [v * k for v in x], f"over{k}": lambda x, k=k: [v for v in x if v > k], f"under{k}": lambda x, k=k: [v for v in x if v < k],
          f"mod{k}": lambda x, k=k: [v % k for v in x], f"divide{k}": lambda x, k=k: [v // k for v in x], f"cap{k}": lambda x, k=k: [min(v, k) for v in x], f"floor{k}": lambda x, k=k: [max(v, k) for v in x]}
for k in (2, 3):
    O |= {f"first{k}": lambda x, k=k: x[:k], f"last{k}": lambda x, k=k: x[-k:], f"drop{k}": lambda x, k=k: x[k:], f"rotate{k}": lambda x, k=k: x[k:] + x[:k], f"rotate_right{k}": lambda x, k=k: x[-k:] + x[:-k], f"repeat{k}": lambda x, k=k: x * k, f"each{k}": lambda x, k=k: [v for v in x for _ in range(k)]}
O |= {"rotate_right": lambda x: x[-1:] + x[:-1], "append_sum": lambda x: x + [sum(x)], "append_first": lambda x: x + x[:1], "append_min": lambda x: x + [min(x, default=0)], "prepend_len": lambda x: [len(x)] + x, "mirror": lambda x: x + x[::-1],
      "minus_min": lambda x: [v - min(x) for v in x], "runmax": lambda x: list(itertools.accumulate(x, max)), "drop_max": lambda x: [v for v in x if v != max(x)], "drop_min": lambda x: [v for v in x if v != min(x)], "odd_places": lambda x: x[1::2],
      "pair_sums": lambda x: [a + b for a, b in zip(x, x[1:])], "swap_pairs": lambda x: [v for i in range(0, len(x), 2) for v in x[i:i + 2][::-1]], "evens_first": lambda x: sorted(x, key=lambda v: v % 2), "middle": lambda x: x[1:-1], "parity": lambda x: [v % 2 for v in x], "halve_evens": lambda x: [v // 2 if v % 2 == 0 else v for v in x], "minus_index": lambda x: [v - i for i, v in enumerate(x)], "above_mean": lambda x: [v for v in x if v * len(x) > sum(x)]}
P = [(a,) for a in O] + PAIRS
def do(p, x):
    for n in p: x = O[n](x)
    return x
lst = lambda: [R.randint(0, 15) for _ in range(R.randint(4, 7))]
def rule(depth):
    while True:
        p = R.choice([q for q in P if len(q) == depth]); xs = [lst() for _ in range(5)]; hid = [lst() for _ in range(12)]
        ys = [do(p, x) for x in xs]; hy = [do(p, x) for x in hid]
        if any(not y for y in ys) or any(x == y for x, y in zip(xs, ys)): continue
        # fair: every short rule that fits the shown examples must also fit the hidden ones; and a depth-2 rule must not be a depth-1 rule in disguise
        fits = [q for q in P if all(do(q, x) == y for x, y in zip(xs, ys))]
        if any(do(q, x) != y for q in fits for x, y in zip(hid, hy)) or (depth == 2 and any(len(q) == 1 for q in fits)): continue
        ex = "\n".join(f"f({x}) == {y}" for x, y in zip(xs, ys))
        return dict(kind="rule", rule="+".join(p), entry="f", prompt=f"A hidden rule turns a list of whole numbers into another list. Examples:\n{ex}\n\nWork out the rule and write it as a Python function `f(x)`. It will be tested on other lists.",
                    shown=[[[x], y] for x, y in zip(xs, ys)], hidden=[[[x], y] for x, y in zip(hid, hy)])
T, seen = [], set()
while len(T) < 80:
    t = rule(1)
    if t["rule"] not in seen: seen.add(t["rule"]); T.append(t)
C = [json.loads(l) for l in gzip.open(sys.argv[1], "rt")]; R.shuffle(C); n = 0
DEV = ['Mbpp/72', 'Mbpp/744', 'Mbpp/310', 'Mbpp/104', 'Mbpp/782', 'Mbpp/93', 'Mbpp/296', 'Mbpp/17', 'Mbpp/135', 'Mbpp/227', 'Mbpp/748', 'Mbpp/577', 'Mbpp/262', 'Mbpp/567', 'Mbpp/279', 'Mbpp/573', 'Mbpp/430', 'Mbpp/226', 'Mbpp/587', 'Mbpp/629']
C.sort(key=lambda c: c["task_id"] not in DEV)   # tasks already looked at stay in the practice half
for c in C:
    a = re.findall(r"^assert .*$", c["prompt"], re.M)
    if n == 180: break
    if len(a) != 1 or re.search(r"[({]\s*\(|set\(|\{", a[0].split("(", 1)[1]): continue
    ins = (c["base_input"] + c["plus_input"])[:50]; src = c["canonical_solution"]; want = run(src, c["entry_point"], ins)
    if want is None or any(w[0] == "error" for w in want) or not run(src, None, [], a[0]): continue
    T.append(dict(kind="code", id=c["task_id"], entry=c["entry_point"], prompt=c["prompt"].strip().strip('"').strip() + f"\n\nWrite the Python function `{c['entry_point']}`.", shown_assert=a[0], hidden=[[i, w[1]] for i, w in zip(ins, want)])); n += 1
for k in ("rule", "code"):
    for i, t in enumerate([t for t in T if t["kind"] == k]): t["id"] = t.get("id") or f"rule/{i}"; t["split"] = "dev" if i < 20 else "test"
json.dump(T, open(sys.argv[2], "w")); print(len(T), {(k, s): sum(t["kind"] == k and t["split"] == s for t in T) for k in ("rule", "code") for s in ("dev", "test")})

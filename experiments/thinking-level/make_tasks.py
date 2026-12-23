"""Builds the practice and final task lists. usage: python make_tasks.py curious/tasks-test.json test6.jsonl out.json
Easy half: MBPP+ tasks (3 examples in the prompt). Harder half: LiveCodeBench v6, contests from January to April 2025.
Each task keeps shown tests (in the prompt, used by the retry rule) apart from hidden tests (used only for the score)."""
import base64, io, json, pickle, random, sys, zlib
class Plain(pickle.Unpickler):                      # the download is untrusted: refuse anything that is not plain data
    def find_class(self, *a): raise ValueError("not plain data")
def tests(s):
    try: return json.loads(s)
    except ValueError: return json.loads(Plain(io.BytesIO(zlib.decompress(base64.b64decode(s)))).load())
R = random.Random(20261222); out = []
mb = json.load(open(sys.argv[1])); R.shuffle(mb)
for i, t in enumerate(mb[:66]):
    out.append(dict(id=t["id"], kind="easy", mode="assert", split="practice" if i < 16 else "final", entry=t["entry"], prompt=t["prompt"], shown=t["shown_assert"], hidden=t["hidden"]))
L = [json.loads(l) for l in open(sys.argv[2])]
for d, (a, b) in dict(easy=(8, 25), medium=(8, 30), hard=(8, 20)).items():
    g = [x for x in L if x["difficulty"] == d]; R.shuffle(g)
    for i, x in enumerate(g[:a + b]):
        pub = tests(x["public_test_cases"]); prv = tests(x["private_test_cases"]); fn = json.loads(x["metadata"]).get("func_name")
        if fn: how = f"Complete this code. Keep the class and function names.\n```python\n{x['starter_code']}\n```"
        else: how = "Write a full Python 3 program that reads from standard input and prints the answer to standard output."
        out.append(dict(id=x["question_id"], kind="contest-" + d, mode="call" if fn else "stdin", split="practice" if i < a else "final", entry=fn, prompt=f"{x['question_content'].strip()}\n\n{how}",
                        shown=[[t["input"], t["output"]] for t in pub], hidden=[[t["input"], t["output"]] for t in pub + prv]))
for t in out: t["prompt"] += "\n\nUse only the standard library. Give the final code in one ```python code block."
json.dump(out, open(sys.argv[3], "w"))
from collections import Counter; print(Counter((t["split"], t["kind"], t["mode"]) for t in out))

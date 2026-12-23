"""Greedy answers of the big model (4B) on three kinds of work, as token ids. usage: gen.py OUT.json"""
import json, sys, urllib.request, concurrent.futures as cf, human_eval.data as h
he = list(h.read_problems().values())
code = ["Complete this Python function. Reply with code only.\n\n" + p["prompt"] for p in he[20:32]]
edit = [f"Here is a file:\n\n```python\n{p['prompt']}{p['canonical_solution']}```\n\nRewrite the whole file with every function given type hints and one extra line that checks the input type. Reply with the full file only." for p in [he[i] for i in (33, 36, 38, 40, 44, 46, 50, 54)]]
talk = ["Explain how a heat pump works to a teenager.", "Write a short story about a lighthouse keeper who finds a letter.", "Why did the Roman Republic fall? Give the main causes.", "Describe a rainy market in the morning.", "What should I check before buying a used car?", "Write a letter to a friend about moving to a new city.", "Explain why the sky is blue and sunsets are red.", "Tell a story about two brothers who build a boat.", "What are good habits for learning a language?", "Compare living in a town and in a big city."]
def post(p, b): return json.load(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:9955" + p, json.dumps(b).encode(), {"Content-Type": "application/json"}), timeout=3000))
def one(a):
    kind, q = a; ids = post("/tokenize", dict(content=f"<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n", parse_special=True))["tokens"]
    r = post("/completion", dict(prompt=ids, n_predict=256, temperature=0, return_tokens=True, cache_prompt=False)); return dict(kind=kind, prompt=ids, out=r["tokens"], text=r["content"])
jobs = [("code", q) for q in code] + [("edit", q) for q in edit] + [("talk", q) for q in talk]
with cf.ThreadPoolExecutor(4) as ex: R = list(ex.map(one, jobs))
json.dump(R, open(sys.argv[1], "w")); print({k: sum(len(r["out"]) for r in R if r["kind"] == k) for k in ("code", "edit", "talk")}); print(R[0]["text"][:300]); print(R[13]["text"][:300])

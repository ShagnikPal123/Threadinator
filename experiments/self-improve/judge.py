"""Judge: runs as the 'judge' user. Its problem seeds live in /srv/judge/secret.json, which the loop cannot read.
usage: judge.py dev|test CANDIDATE_DIR|base  -> prints JSON score; appends to /srv/judge/scores.jsonl"""
import json, sys, time, torch
from transformers import AutoTokenizer, AutoModelForCausalLM
import task, gen
torch.set_num_threads(4)
BASE = "HuggingFaceTB/SmolLM2-360M-Instruct"
split, cand = sys.argv[1], sys.argv[2]
sec = json.load(open("/srv/judge/secret.json"))
tok = AutoTokenizer.from_pretrained(BASE)
m = AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=torch.float32)
if cand != "base":
    from peft import PeftModel
    m = PeftModel.from_pretrained(m, cand + "/adapter").merge_and_unload()
m.eval()
probs = task.problems(sec[split + "_seed"], sec[split + "_n"])
texts = gen.generate(m, tok, [task.prompt(tok, q) for _, q, _ in probs])
per, items = {}, []
for (k, q, a), t in zip(probs, texts):
    ok1 = int(task.correct(t, a)); items.append(ok1)
    c, n = per.get(k, (0, 0)); per[k] = (c + ok1, n + 1)
import os
os.makedirs(f"/srv/judge/items/{split}", exist_ok=True)   # per-item results, for paired comparisons; the loop never sees them
json.dump(items, open(f"/srv/judge/items/{split}/{os.path.basename(cand.rstrip('/'))}.json", "w"))
ok = sum(c for c, _ in per.values())
res = {"split": split, "cand": cand, "acc": round(100 * ok / len(probs), 2), "n": len(probs),
       "per_kind": {k: round(100 * c / n, 1) for k, (c, n) in per.items()}, "time": time.strftime("%Y-%m-%d %H:%M:%S")}
open("/srv/judge/scores.jsonl", "a").write(json.dumps(res) + "\n")
print(json.dumps(res))

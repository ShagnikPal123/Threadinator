"""Proposer: a LOCAL model (Qwen2.5-1.5B-Instruct) suggests the next recipe. Runs as 'loop', no network.
usage: propose.py STATE.json  (STATE has ranges, best, history or [] when memory is off). Prints raw model text."""
import json, sys, torch
from transformers import AutoTokenizer, AutoModelForCausalLM
torch.set_num_threads(4)
P = "Qwen/Qwen2.5-1.5B-Instruct"
st = json.load(open(sys.argv[1])); torch.manual_seed(st["seed"])
hist = "\n".join(f"- recipe {json.dumps(h['recipe'])} -> dev {h['dev']}% (per kind {h['per_kind']}), {h['note']}" for h in st["history"]) or "(no memory of past attempts)"
msg = f"""You tune a recipe that teaches a small model arithmetic (kinds: sub3 = 3-digit minus 3-digit, mul31 = 3-digit times 1-digit, add4 = 4-digit plus 4-digit) by self-training: it samples its own answers to fresh problems, a checker keeps the correct ones, and a LoRA is trained on them. Higher dev score is better.

Allowed keys and ranges:
{json.dumps(st['ranges'])}
Rule: train_problems * samples_per_problem must be at most {st['gen_cap']}.

Best recipe so far (dev {st['best']['dev']}%, per kind {st['best']['per_kind']}):
{json.dumps(st['best']['recipe'])}

Past attempts:
{hist}

Propose ONE new recipe that differs from every past attempt. First write one sentence on why, then the recipe as a single JSON object with exactly the allowed keys."""
tok = AutoTokenizer.from_pretrained(P)
m = AutoModelForCausalLM.from_pretrained(P, torch_dtype=torch.float32).eval()
ids = tok.apply_chat_template([{"role": "user", "content": msg}], add_generation_prompt=True, return_tensors="pt", return_dict=True)
with torch.no_grad():
    o = m.generate(**ids, max_new_tokens=260, do_sample=True, temperature=0.7, top_p=0.95)
print(tok.decode(o[0, ids["input_ids"].shape[1]:], skip_special_tokens=True))

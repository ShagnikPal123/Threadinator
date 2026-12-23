"""Builder: runs as the sandboxed 'loop' user with no network.
Self-training round(s): the model samples answers to fresh problems, a Python checker keeps the correct ones,
a fresh LoRA is trained from the ORIGINAL base on all kept answers (STaR style). Writes adapter to OUT/adapter."""
import json, sys, time, random, torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig, get_peft_model
import task, gen
torch.set_num_threads(4)
BASE = "HuggingFaceTB/SmolLM2-360M-Instruct"
recipe, out, seed = json.load(open(sys.argv[1])), sys.argv[2], int(sys.argv[3])
torch.manual_seed(seed); random.seed(seed)
tok = AutoTokenizer.from_pretrained(BASE)

def load_base():
    return AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=torch.float32)

def train(data):
    m = load_base()
    cfg = LoraConfig(r=recipe["lora_r"], lora_alpha=2 * recipe["lora_r"], lora_dropout=0.0,
                     target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    m = get_peft_model(m, cfg); m.train()
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=recipe["lr"])
    tok.padding_side = "right"
    for ep in range(recipe["epochs"]):
        random.shuffle(data)
        for i in range(0, len(data), 16):
            batch = data[i:i+16]
            p_ids = [tok(p, add_special_tokens=False).input_ids for p, _ in batch]
            c_ids = [tok(c + tok.eos_token, add_special_tokens=False).input_ids for _, c in batch]
            L = max(len(a) + len(b) for a, b in zip(p_ids, c_ids))
            ids = torch.full((len(batch), L), tok.pad_token_id or 0); lab = torch.full((len(batch), L), -100); att = torch.zeros((len(batch), L), dtype=torch.long)
            for j, (a, b) in enumerate(zip(p_ids, c_ids)):
                s = a + b; ids[j, :len(s)] = torch.tensor(s); att[j, :len(s)] = 1; lab[j, len(a):len(s)] = torch.tensor(b)
            loss = m(input_ids=ids, attention_mask=att, labels=lab).loss
            loss.backward(); opt.step(); opt.zero_grad()
    m.eval(); return m

t0 = time.time(); model = load_base().eval(); kept = []; log = []
for r in range(recipe["rounds"]):
    probs = task.problems(seed * 100 + r, recipe["train_problems"], recipe["kind_weights"])
    prompts = [task.prompt(tok, q) for _, q, _ in probs]
    seen = {}
    for s in range(recipe["samples_per_problem"]):
        texts = gen.generate(model, tok, prompts, sample=True, temp=recipe["temperature"])
        for (k, q, a), p, t in zip(probs, prompts, texts):
            if task.correct(t, a):
                c = t.strip().split("\n")[0]
                lst = seen.setdefault(q, [])
                if c not in [x[1] for x in lst] and len(lst) < recipe["keep_per_problem"]:
                    lst.append((p, c))
    new = [x for v in seen.values() for x in v]
    kept += new
    log.append({"round": r, "problems": len(probs), "solved": len(seen), "kept": len(new), "total": len(kept)})
    model = train(list(kept))
model.save_pretrained(out + "/adapter")
json.dump({"rounds": log, "seconds": round(time.time() - t0)}, open(out + "/build.json", "w"))
print(json.dumps(log))

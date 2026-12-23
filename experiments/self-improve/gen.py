import torch
def generate(m, tok, prompts, sample=False, temp=0.7, max_new=24, bs=64):
    tok.padding_side = "left"; outs = []
    for i in range(0, len(prompts), bs):
        enc = tok(prompts[i:i+bs], return_tensors="pt", padding=True)
        kw = dict(do_sample=True, temperature=temp, top_p=None, top_k=None) if sample else dict(do_sample=False, temperature=None, top_p=None, top_k=None)
        with torch.no_grad():
            o = m.generate(**enc, max_new_tokens=max_new, pad_token_id=tok.pad_token_id or tok.eos_token_id, **kw)
        outs += tok.batch_decode(o[:, enc.input_ids.shape[1]:], skip_special_tokens=True)
    return outs

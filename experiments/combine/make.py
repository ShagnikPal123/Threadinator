"""Blend same-layout models into one GGUF. usage: make.py TEMPLATE.gguf OUT.gguf BASE_DIR|- weight:DIR [weight:DIR ...]
With BASE '-': plain weighted average. With a base: base + sum of weight x (model - base)."""
import sys,shutil,re,struct,json,numpy as np,gguf
def load(d):
    p=d+"/model.safetensors"; f=open(p,"rb"); n=struct.unpack("<Q",f.read(8))[0]; h=json.loads(f.read(n)); h.pop("__metadata__",None); return np.memmap(p,mode="r",offset=8+n),h
def ten(m,k):
    d,h=m; e=h[k]; a,b=e["data_offsets"]; r=d[a:b]
    x=(r.view("<u2").astype("<u4")<<16).view("<f4") if e["dtype"]=="BF16" else r.view({"F16":"<f2","F32":"<f4"}[e["dtype"]]).astype("<f4")
    return x.reshape(e["shape"])
MAP={"attn_q":"self_attn.q_proj","attn_k":"self_attn.k_proj","attn_v":"self_attn.v_proj","attn_output":"self_attn.o_proj","ffn_gate":"mlp.gate_proj","ffn_up":"mlp.up_proj","ffn_down":"mlp.down_proj","attn_norm":"input_layernorm","ffn_norm":"post_attention_layernorm"}
def hf(n):
    if n in("token_embd.weight","output.weight"): return "model.embed_tokens.weight"
    if n=="output_norm.weight": return "model.norm.weight"
    _,i,p,s=n.split("."); return f"model.layers.{i}.{MAP[p]}.{s}"
tpl,out,base,*ws=sys.argv[1:]; shutil.copyfile(tpl,out); r=gguf.GGUFReader(out,"r+")
B=None if base=="-" else load(base); W=[(float(w.split(":",1)[0]),load(w.split(":",1)[1])) for w in ws]
for t in r.tensors:
    k=hf(t.name); x=0 if B is None else (b:=ten(B,k)).copy()
    for w,m in W: x=x+w*(ten(m,k) if B is None else ten(m,k)-b)
    assert t.data.shape==x.shape,(t.name,t.data.shape,x.shape); assert np.isfinite(x).all(); t.data[...]=x.astype(t.data.dtype)
r.data.flush(); print("ok",out,len(r.tensors))

import sys,struct,json,numpy as np
def load(p):
    f=open(p,"rb"); n=struct.unpack("<Q",f.read(8))[0]; h=json.loads(f.read(n)); h.pop("__metadata__",None); return np.memmap(p,mode="r",offset=8+n),h
def ten(m,k):
    d,h=m; e=h[k]; a,b=e["data_offsets"]; assert e["dtype"]=="BF16"; return (d[a:b].view("<u2").astype("<u4")<<16).view("<f4").reshape(e["shape"])
if __name__=="__main__":
    D=sys.argv[1]; n=["Qwen2.5-Coder-1.5B-Instruct","Qwen2.5-Math-1.5B-Instruct","Qwen2.5-1.5B-Instruct"]
    b=load(f"{D}/Qwen2.5-1.5B/model.safetensors"); ms=[load(f"{D}/{x}/model.safetensors") for x in n]
    for k in ["model.embed_tokens.weight","model.layers.0.mlp.down_proj.weight","model.layers.14.mlp.up_proj.weight","model.layers.14.self_attn.o_proj.weight","model.layers.27.mlp.down_proj.weight"]:
        x=ten(b,k); dl=[(ten(m,k)-x).ravel() for m in ms]; nb=np.linalg.norm(x)
        c=lambda u,v:float(u@v/np.linalg.norm(u)/np.linalg.norm(v))
        print(f"{k:42s} change from base: code {np.linalg.norm(dl[0])/nb:.3f} math {np.linalg.norm(dl[1])/nb:.3f} chat {np.linalg.norm(dl[2])/nb:.3f} | overlap of changes code-math {c(dl[0],dl[1]):.2f} code-chat {c(dl[0],dl[2]):.2f} math-chat {c(dl[1],dl[2]):.2f}")

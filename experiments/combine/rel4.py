import sys;sys.path.insert(0,sys.argv[1])
from rel_local import load,ten
import numpy as np
D=sys.argv[2]; f={"code":"Qwen2.5-Coder-1.5B-Instruct","math":"Qwen2.5-Math-1.5B-Instruct","general":"Qwen2.5-1.5B-Instruct","base":"Qwen2.5-1.5B","math-tune":"Qwen2.5-1.5B-Instruct_gsm8k","code-tune":"Qwen2.5-1.5B-Instruct_LeetCodeDataset"}
m={k:load(f"{D}/{v}/model.safetensors") for k,v in f.items()}
for a,b in [("code","math"),("code","general"),("math","general"),("base","general"),("math-tune","code-tune")]:
    o=[]
    for k in ["model.layers.0.mlp.down_proj.weight","model.layers.14.mlp.up_proj.weight","model.layers.27.self_attn.o_proj.weight","model.embed_tokens.weight"]:
        x,y=ten(m[a],k).ravel().astype("f8"),ten(m[b],k).ravel().astype("f8"); o.append(float(x@y/np.linalg.norm(x)/np.linalg.norm(y)))
    print(a,b,"cos"," ".join("%.4f"%v for v in o))

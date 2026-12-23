import sys;sys.path.insert(0,sys.argv[1])
from relatives import M
import numpy as np
A,B=M("meta-models/Muse-Glimmer-30B"),M("meta-models/Muse-Glimmer-1.5-30B")
for k in ["model.language_model.layers.10.input_layernorm.weight","model.language_model.layers.40.post_attention_layernorm.weight"]:
    x,y=A.t(k)[0],B.t(k)[0]; print(k,"corr %.3f"%np.corrcoef(x,y)[0,1],"sorted corr %.3f"%np.corrcoef(np.sort(x),np.sort(y))[0,1],x[:4],y[:4])
g=[]
for m in(A,B):
    x,s=m.t("model.language_model.embed_tokens.weight",16_000_000); x=x[:len(x)//s[1]*s[1]].reshape(-1,s[1]); x=x/np.linalg.norm(x,axis=1,keepdims=True); G=x@x.T; g.append(G[np.triu_indices(len(G),1)])
print("tokens",len(G),"do the same word pairs look alike in both models? corr %.3f"%np.corrcoef(*g)[0,1])

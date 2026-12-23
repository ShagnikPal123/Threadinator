from hub import *
import sys
g=Gguf("prism-ml/Ternary-Bonsai-2.5-27B-GGUF","Ternary-Bonsai-2.5-27B-Q2_0.gguf")
for k,v in g.kv.items():
    if 'token' in k: continue
    print(k, (type(v).__name__,len(v),list(v[:6])) if hasattr(v,'__len__') and not isinstance(v,str) else str(v)[:120])
from collections import Counter
print(Counter(t[1] for t in g.t.values()))
for n in list(g.t)[:4]+[n for n in g.t if n.startswith(("blk.2.","blk.3."))]: print(n,g.t[n])
s=Safe("Qwen/Qwen3.8-27B")
for n in s.map:
    if ".layers.2." in n or ".layers.3." in n: print(n,s.info(n)['shape'],s.info(n)['dtype'])
m=Safe("meta-models/Muse-Glimmer-1.5-30B")
for n in m.map:
    if ".layers.3." in n and 'vision' not in n: print(n,m.info(n)['shape'],m.info(n)['dtype'])
for r in ["moonshotai/Kimi-K3","moonshotai/Kimi-K3.1-Pro"]:
    k=Safe(r); 
    for n in sorted(k.map):
        if ".layers.40." in n and (".experts.0." in n or ".experts." not in n): i=k.info(n); print(n,i['shape'],i['dtype'])
for r in ["meta-models/Muse-Glimmer-1.5-30B-INT4","meta-models/Muse-Glimmer-1.5-30B-NVFP4"]:
    k=Safe(r)
    for n in sorted(k.map):
        if ".layers.3." in n and 'vision' not in n: i=k.info(n); print(n,i['shape'],i['dtype'])
print(BYTES[0]/1e6,'MB')

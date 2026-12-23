"""How far apart are two models with the same layout? Reads a few tensors by HTTP range. usage: relatives.py REPO_A REPO_B [substr ...]"""
import json,sys,time,urllib.request,urllib.error,struct,numpy as np
def get(u,a=None,b=None):
    """One request every 2 seconds; when the site says "too many", wait as long as it asks."""
    for _ in range(8):
        time.sleep(2)
        try: return urllib.request.urlopen(urllib.request.Request(u,headers={"Range":f"bytes={a}-{b}"} if a is not None else {}),timeout=120).read()
        except urllib.error.HTTPError as e:
            if e.code!=429: raise
            w=int(e.headers.get("Retry-After") or 60); print("site asks to wait",w,"s",file=sys.stderr,flush=True); time.sleep(min(w,300)+1)
    raise SystemExit("still rate limited, stopping")
class M:
    def __init__(s,repo):
        s.b=f"https://huggingface.co/{repo}/resolve/main/"; s.h={}
        try: s.map=json.loads(get(s.b+"model.safetensors.index.json"))["weight_map"]
        except urllib.error.HTTPError as e:
            if e.code!=404: raise
            s.map=None
    def head(s,f):
        if f not in s.h:
            n=struct.unpack("<Q",get(s.b+f,0,7))[0]; s.h[f]=(n+8,json.loads(get(s.b+f,8,7+n)))
        return s.h[f]
    def names(s): return list(s.map) if s.map else [k for k in s.head("model.safetensors")[1] if k!="__metadata__"]
    def t(s,k,mx=4_000_000):
        f=s.map[k] if s.map else "model.safetensors"; o,h=s.head(f); e=h[k]; a,b=e["data_offsets"]; b=min(b,a+mx)
        raw=get(s.b+f,o+a,o+b-1); d=e["dtype"]
        if d=="BF16": x=(np.frombuffer(raw,"<u2").astype("<u4")<<16).view("<f4")
        elif d in("F16","F32"): x=np.frombuffer(raw,{"F16":"<f2","F32":"<f4"}[d])
        else: raise ValueError(d)
        return x.astype(np.float64),e["shape"]
if __name__=="__main__":
    A,B=M(sys.argv[1]),M(sys.argv[2]); na,nb=A.names(),set(B.names()); c=[k for k in na if k in nb]
    print(f"{sys.argv[1]} vs {sys.argv[2]}: {len(na)} and {len(nb)} tensors, {len(c)} shared names")
    if len(sys.argv)<4: print(c[:60]); sys.exit()
    for q in sys.argv[3:]:
        for k in [k for k in c if q in k][:1]:
            x,sa=A.t(k); y,sb=B.t(k)
            if sa!=sb: print(k,"shapes differ",sa,sb); continue
            print(f"{k:75s} {str(sa):16s} cos {x@y/np.linalg.norm(x)/np.linalg.norm(y):.4f}  change {np.linalg.norm(x-y)/np.linalg.norm(x):.4f}  equal {np.mean(x==y):.3f}")

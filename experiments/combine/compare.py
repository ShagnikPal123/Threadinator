"""Paired scores on the same questions. usage: compare.py   (reads res, res-math, res-close; run in the work folder)"""
import json,glob,os
from math import comb
K=["code","math","rules"]; S={}
for d in("res","res-math","res-close"):
    for p in glob.glob(d+"/*.json"):
        n=os.path.basename(p)[:-5]
        for k,v in json.load(open(p)).items():
            if k in K: S.setdefault(n,{})[k]=v["ok"][:100]
def p(a,b):
    x=sum(i>j for i,j in zip(a,b)); y=sum(j>i for i,j in zip(a,b)); n=x+y; return 1. if not n else min(1,2*sum(comb(n,i) for i in range(min(x,y)+1))/2**n)
for n in S: print(f"{n:18s}",{k:f"{sum(v)}/{len(v)}" for k,v in S[n].items()})
best=dict(code="coder",math="math",rules="coder"); fl=lambda n:sum((S[n][k] for k in K),[])
pk=sum((S[best[k]][k] for k in K),[]); print("perfect picker",sum(pk),"/300; coder alone",sum(fl("coder")),"p=%.5f"%p(pk,fl("coder")),"; general alone",sum(fl("general")),"p=%.5f"%p(pk,fl("general")))
for f in("router.json","ask_router.json"):
    if os.path.exists(f):
        d=json.load(open(f)); d=d.get("test",d); q=dict(code="coder",math="math",rules="coder"); t=0; miss=0
        for k in K:
            for i,c in enumerate(d[k][:100]):
                s=S[q[c]].get(k)
                if s is None: miss+=1      # math model was not run on code or rules at the right setting: counted as wrong
                else: t+=s[i]
        print(f,"real picker",t,"/300, questions sent to a model not scored there (counted wrong):",miss)
for n in S:
    if n in("coder","general","math"): continue
    for k,v in S[n].items():
        m=len(v); print(f"{n} {k}: {sum(v)}/{m} |",*[f"{r} {sum(S[r][k][:m])} (p {p(v,S[r][k][:m]):.3f})" for r in("coder","general","math") if k in S[r]])

"""Job picker 2: ask the small general model itself for one letter. Same requests as router.py. usage: ask_router.py model.gguf"""
import sys,os,json,re,subprocess,time,urllib.request
H=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,H)
import skills as S, router as R
from concurrent.futures import ThreadPoolExecutor as TP
SYS="Sort the user's request into one kind. Do not answer the request.\nA = programming: code, scripts, bugs, databases, web pages, hardware code\nB = math: calculation, equations, word problems with numbers\nC = writing or anything else: essays, emails, stories, summaries, lists\nReply with one letter: A, B or C."
EX=[("fix the loop in this java method","A"),("what is 12 times 31","B"),("write a poem about autumn","C"),("why is my docker container not starting","A"),("a car uses 8 litres per 100 km, how much for 250 km","B"),("make this paragraph shorter","C")]
def pick(p):
    m=[dict(role="system",content=SYS)]; [m.extend([dict(role="user",content="Request: "+q),dict(role="assistant",content=a)]) for q,a in EX]; m.append(dict(role="user",content="Request: "+p[:1500]))
    r=json.load(urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{S.PORT}/v1/chat/completions",json.dumps(dict(messages=m,temperature=0,max_tokens=2)).encode(),{"Content-Type":"application/json"}),timeout=300))
    return dict(A="code",B="math",C="rules").get(r["choices"][0]["message"]["content"].strip()[:1],"rules")
s=subprocess.Popen([S.E+"llama-server","-m",sys.argv[1],"--host","127.0.0.1","--port",str(S.PORT),"-c","16384","-np","8","-t","4","--jinja"],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
try:
    time.sleep(3); assert s.poll() is None
    for _ in range(60):
        try: urllib.request.urlopen(f"http://127.0.0.1:{S.PORT}/health",timeout=2); break
        except Exception: time.sleep(1)
    t0=time.time(); raw={k:v[:100] for k,v in R.raw.items()}; own={k:v.split("|") for k,v in R.own.items()}; out={}
    for n,d in(("test",raw),("everyday",own)):
        out[n]={k:list(TP(8).map(pick,v)) for k,v in d.items()}; print(n,{k:f"{sum(x==k for x in v)}/{len(v)}" for k,v in out[n].items()},flush=True)
    print([(q,x) for k in own for q,x in zip(own[k],out["everyday"][k]) if x!=k],f"{(time.time()-t0)/336*1000:.0f} ms each")
    json.dump(out,open("ask_router.json","w"))
finally: s.terminate(); s.wait()

"""Three skills, same questions for every model, greedy answers through llama-server. Code: HumanEval. Math: GSM8K test. Instructions: IFEval (writing with checkable rules).
usage: skills.py OUT_DIR model.gguf [...]   Saves every answer and pass/fail per question. Model-written code runs as user 'nobody', no network, time and memory limits."""
import gzip,json,os,re,subprocess,sys,tempfile,time,urllib.request,random
from concurrent.futures import ThreadPoolExecutor as TP
NP=int(os.environ.get("NP","32")); H=os.path.dirname(os.path.abspath(__file__)); D=H+"/../data/"; E=H+"/../engine/llama-b13598/"; PORT=int(os.environ.get("PORT","8077"))
sys.path.insert(0,H)
def tasks():
    he=[json.loads(l) for l in gzip.open(D+"he.gz","rt")]; gs=[json.loads(l) for l in open(D+"gsm_test.jsonl")][:200]
    fi=[json.loads(l) for l in open(D+"ifeval.jsonl")]; fi=random.Random(0).sample(fi,150)
    q=int(os.environ.get("QUICK","0")) or None   # QUICK=20 takes the first 20 of each, to spot broken models before a full run
    o=os.environ.get('ONLY'); r=dict(code=he[:q],math=gs[:q],rules=fi[:q]); return {k:v for k,v in r.items() if not o or k in o.split(',')}
def prompt(s,t):
    if s=="code": return "Complete this Python function. Reply with the full function in one Python code block and nothing else.\n\n```python\n"+t["prompt"]+"\n```",400
    if s=="math": return t["question"]+"\nPlease reason step by step, and put your final answer within \\boxed{}.",400
    return t["prompt"],512
def ask(a):
    s,t=a; p,n=prompt(s,t); b=dict(messages=[dict(role="system",content="You are a helpful assistant."),dict(role="user",content=p)],temperature=0,max_tokens=min(n,int(os.environ.get("MAXTOK","9999"))),cache_prompt=False)
    r=json.load(urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions",json.dumps(b).encode(),{"Content-Type":"application/json"}),timeout=900))
    return r["choices"][0]["message"].get("content") or "",r["usage"]["completion_tokens"]
def run(src):
    d=tempfile.mkdtemp(); os.chmod(d,0o755); f=d+"/t.py"; open(f,"w").write(src); os.chmod(f,0o644)
    try: return "PASSED_ALL" in subprocess.run(["unshare","-n","setpriv","--reuid=65534","--regid=65534","--clear-groups","prlimit","--as=1000000000","--cpu=10","--fsize=1000000","--nproc=64","/usr/bin/env","-i",sys.executable,"-I",f],cwd=d,capture_output=True,text=True,timeout=15).stdout
    except subprocess.TimeoutExpired: return False
def code_ok(t,a):
    m=re.search(r"```(?:python)?\n(.*?)(?:```|$)",a,re.S); c=m[1] if m else a
    pre=t["prompt"].split("def "+t["entry_point"])[0]
    c=pre+"\n"+c if "def "+t["entry_point"] in c else t["prompt"]+c
    return run(c+"\n"+t["test"]+f"\ncheck({t['entry_point']})\nprint('PASSED_ALL')\n")
def num(s):
    try: return float(s.replace(",","").rstrip("."))
    except ValueError: return None
def math_ok(t,a):
    g=num(t["answer"].split("####")[1].strip()); m=re.findall(r"\\boxed\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}",a); z=re.findall(r"-?\d[\d,]*\.?\d*",m[-1] if m else a)
    return bool(z) and num(z[-1])==g
def rules_ok(t,a):
    from ifeval_chk import instructions_registry as R
    if not a.strip(): return False
    for i,k in zip(t["instruction_id_list"],t["kwargs"]):
        x=R.INSTRUCTION_DICT[i](i); x.build_description(**{q:v for q,v in k.items() if v is not None})
        g=x.get_instruction_args()
        if g and "prompt" in g: x.build_description(prompt=t["prompt"])
        if not x.check_following(a): return False
    return True
CK=dict(code=code_ok,math=math_ok,rules=rules_ok)
if __name__=="__main__":
    out,*ms=sys.argv[1:]; os.makedirs(out,exist_ok=True); T=tasks()
    assert "code" not in T or code_ok(T["code"][0],"```python\n"+T["code"][0]["prompt"]+T["code"][0]["canonical_solution"]+"```") and not code_ok(T["code"][0],"    return None")
    assert all(math_ok(t,"\\boxed{"+t["answer"].split("####")[1].strip()+"}") for t in T.get("math",[]))
    for m in ms:
        n=os.path.basename(m).removesuffix(".gguf"); s=subprocess.Popen([E+"llama-server","-m",m,"--host","127.0.0.1","--port",str(PORT),"-c",str(1280*NP),"-np",str(NP),"-t","4","--jinja"],stdout=subprocess.DEVNULL,stderr=open(out+f"/{n}.log","w"))
        try:
            time.sleep(2); assert s.poll() is None,"server did not start (port in use?)"
            for _ in range(120):
                try: urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health",timeout=2); break
                except Exception: time.sleep(1)
            assert s.poll() is None and m.encode() in urllib.request.urlopen(f"http://127.0.0.1:{PORT}/props",timeout=5).read(),"another server answered"
            t0=time.time(); J=[(k,t) for k in T for t in T[k]]; A=list(TP(NP).map(ask,J)); dt=time.time()-t0
        finally: s.terminate(); s.wait()
        res={}
        for k in T:
            aa=[a for (kk,_),(a,_) in zip(J,A) if kk==k]; f=(lambda x:[CK[k](*y) for y in x]) if k=="rules" else (lambda x:list(TP(4).map(lambda y:CK[k](*y),x)))
            res[k]=dict(ok=[int(b) for b in f(list(zip(T[k],aa)))],answers=aa)
        tk=sum(c for _,c in A); json.dump(dict(model=n,size=os.path.getsize(m),seconds=round(dt),tokens=tk,date=time.strftime("%Y-%m-%d"),**res),open(out+f"/{n}.json","w"))
        print(n," ".join(f"{k} {sum(res[k]['ok'])}/{len(res[k]['ok'])}" for k in T),f"{dt:.0f}s {tk/dt:.0f} tok/s",flush=True)

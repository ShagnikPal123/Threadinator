"""A tiny job picker (word counts, naive Bayes, no AI model): learns from other questions, then is tested on the 514 test questions and on 36 everyday requests written by hand.
usage: router.py   prints accuracy and saves router.json"""
import sys,os,json,re,math,random,time
H=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,H)
import skills as S
from collections import Counter
D=S.D; w=lambda s:re.findall(r"[a-z_]+|\d+|[^\sa-z\d]",s.lower())
J=lambda f:[json.loads(l) for l in open(D+f)]
T=S.tasks(); used={t["prompt"] for t in T["rules"]}
tr=dict(code=[t["text"] for t in J("mbpp.jsonl")][:390],math=[t["question"] for t in J("gsm_train.jsonl")[:390]],rules=[t["prompt"] for t in J("ifeval.jsonl") if t["prompt"] not in used])
V=set(); M={}
for k,x in tr.items(): M[k]=Counter(t for s in x for t in set(w(s))); V|=set(M[k])
def pick(s): 
    t=set(w(s))&V; return max(M,key=lambda k:sum(math.log((M[k][q]+.5)/(len(tr[k])+1)) for q in t))
raw=dict(code=[t["prompt"] for t in T["code"]],math=[t["question"] for t in T["math"]],rules=[t["prompt"] for t in T["rules"]])
own=dict(code="""why does my rust borrow checker complain here|write a python script that renames all my photos by date|fix this segfault in my C code|add a dark mode toggle to my react app|what does this regex do: ^\\d{3}-\\d{4}$|make a sql query for the top 10 customers|my unit test fails with index out of range|convert this bash script to powershell|write a function to parse csv files|refactor this class to use composition|how do I center a div|generate verilog for a 4 bit counter""",
math="""if a shirt is $40 and 15% off what do I pay|solve 3x + 7 = 22|what is the integral of x squared|a train leaves at 3pm going 60 mph, when does it cover 150 miles|split a $96 bill between 5 people with 20% tip|find the current through a 220 ohm resistor at 5 volts|probability of two sixes in a row|how many tiles do I need for a 12 by 9 room|what is 18% of 2450|convert 72 km per hour to meters per second|the sum of two numbers is 40 and their difference is 6|compound interest on 1000 dollars at 5% for 3 years""",
rules="""write a cover letter for an internship|summarize this article in three bullet points|make this email sound more polite|write a short story about a lighthouse|give me a title for my essay|write a thank you note to my mentor|describe a sunset without using the word red|draft a linkedin post about my project|rewrite this paragraph in simple words|write a haiku about rain|give two arguments for and against school uniforms|write an outline for a speech, all lowercase""")
def acc(d): return {k:(sum(pick(s)==k for s in v),len(v)) for k,v in d.items()}
if __name__=="__main__":
    t0=time.time(); a=acc(raw); dt=(time.time()-t0)/514; own={k:v.split("|") for k,v in own.items()}
    print("test questions",a,f"{dt*1000:.2f} ms each"); print("everyday requests",acc(own),[(s,pick(s)) for k in own for s in own[k] if pick(s)!=k])
    json.dump({k:[pick(s) for s in raw[k]] for k in raw},open("router.json","w"))

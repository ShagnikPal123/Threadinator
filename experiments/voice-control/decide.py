"""Same test for decision models (llama-server /v1/systemone). usage: decide.py PORT FILE OUT [d|e]   (e = shorter wording)"""
import json, sys, time
import label
CRIT = {"NEW": "a separate job for the computer to start",
 "CHANGE": "corrects, adds to, pauses, resumes or stops the running job, or gives feedback on it",
 "CHAT": "a question or remark for the assistant, to be answered while the running job stays as it is",
 "IGNORE": "not for the computer: talking to someone else in the room, on the phone, or thinking aloud, even if it sounds like an order"}
INS = "A person uses their computer by voice while a job may be running. Other people may be in the room. What is the latest piece of speech?"
CRIT2 = {"starts a separate new job": "N", "corrects, adds to, pauses or stops the running job": "C", "asks the assistant a question": "T", "talks to another person or to themselves": "X"}
INS2 = "What does the person do with the latest piece of speech?"
def main():
    port, f, o = sys.argv[1:4]; short = sys.argv[4:] == ["e"]; label.PORT = port; back = CRIT2 if short else {v: k for k, v in label.WORDS.items()}; out = []
    for s, job, past, t, gold in label.pieces(f):
        t0 = time.perf_counter()
        r = label.post("/v1/systemone", {"state": label.ask(job, past, t), "questions": {"q": {"type": "choice", "instructions": INS2 if short else INS, "criteria": dict.fromkeys(CRIT2) if short else CRIT}}})
        ms = 1000 * (time.perf_counter() - t0)
        out.append({"s": s, "text": t, "gold": gold, "p": {back[k]: v for k, v in r["answers"]["q"]["probabilities"].items()}, "ms": ms, "read": r["usage"]["input_tokens"]})
    json.dump(out, open(o, "w")); d = sorted(x["ms"] for x in out)
    print(o, f"right {sum(max(x['p'], key=x['p'].get) == x['gold'] for x in out)}/{len(out)}  middle delay {d[len(d)//2]:.0f} ms  tokens read {out[0]['read']}")
main()

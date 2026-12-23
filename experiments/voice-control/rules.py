"""Keyword baseline: what a few lines of code get without any model. usage: rules.py FILE OUT"""
import json, re, sys, label
def guess(job, t):
    w = t.split()
    if re.match(r"(what|what's|when|where|who|why|how|is|are|do|does|did|can i|am i|will|which)\b", t): return "T"
    if re.match(r"(uh |um |okay |also )*(open|write|find|make|start|play|send|email|text|call|print|copy|save|set|add|look|show|run|install|check|rename|record|remind|take|turn|put|close|cancel|join|scan|update|find|crop|lower|connect|commit|message|translate|compile|plot|sort)\b", t): return "N" if job == "(none)" or len(w) > 5 else "C"
    if re.match(r"(uh |um |okay |and |sorry |hmm )*(and|no|not|wait|stop|actually|make|only|just|don't|sorry|skip|undo|leave|keep|use|change|back|next|the|a)\b", t): return "C"
    return "X"
if __name__ == "__main__":
    out = []
    for s, job, past, t, g in label.pieces(sys.argv[1]):
        k = guess(job, t); out.append({"s": s, "text": t, "gold": g, "p": {x: float(x == k) for x in "NCTX"}, "ms": 0.0})
    json.dump(out, open(sys.argv[2], "w")); print(sys.argv[2], sum(max(o["p"], key=o["p"].get) == o["gold"] for o in out), len(out))

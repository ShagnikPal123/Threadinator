"""Looked at AFTER scoring, so these are ideas to confirm, not results. usage: after.py ANSWERS_DIR"""
import sys, label
from cascade import BIG, conf, load, top
for f in ("test", "fresh"):
    o = load(f"{sys.argv[1]}/{f}", BIG); P = list(label.pieces(f + ".txt")); assert [x["text"] for x in o] == [p[3] for p in P]
    lab = ["N" if p[1] == "(none)" and top(x) == "C" else top(x) for x, p in zip(o, P)]; g = [x["gold"] for x in o]
    print(f, "no job running, so CHANGE becomes NEW:", sum(a == b for a, b in zip(g, lab)), len(g), "was", sum(top(x) == x["gold"] for x in o))
    talk = sum(x in "TX" for x in g); act = sum(x in "NC" for x in g)
    for c in (0, .6, .7, .8, .9):
        w = sum(a in "TX" and l in "NC" and conf(x) >= c for a, l, x in zip(g, lab, o)); held = sum(a in "NC" and l in "NC" and conf(x) < c for a, l, x in zip(g, lab, o))
        print(f"  act only when at least {c:.0%} sure: wrong actions {w}/{talk}, real orders that must be confirmed {held}/{act}")
    stop = [(x["gold"], x["text"]) for x in o if set(x["text"].split()) & {"stop", "wait", "pause", "undo"} or "hang on" in x["text"]]; print("  stop words:", stop)

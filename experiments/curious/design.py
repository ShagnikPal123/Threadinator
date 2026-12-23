"""How same-y are a model's web page designs, and what breaks the sameness? usage: python design.py out.json
Counts variety and whether instructions were followed. It does NOT measure beauty: people have to judge that."""
import colorsys, json, random, re, sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from explore import ask, PLAIN, CURIOUS
PAGES = ["a small bakery", "a plumber", "an indie game studio", "a science museum", "a dentist", "a law firm", "a bike repair shop", "a poetry magazine"]
FORM = 'one line of JSON with the keys "background" (hex color), "accent" (hex color), "font" (heading font name), "layout" (3 to 6 words), "idea" (one memorable detail, under 12 words)'
R = random.Random(5); MATERIAL = ["wet clay", "a 1970s train ticket", "chalk on slate", "a seed packet", "brushed steel", "a paper map", "stained glass", "a boxing poster", "a lab notebook", "woven wool", "neon tubing", "a tide chart", "old sheet music", "circuit boards", "a fruit crate label", "carved wood"]
TASTE = ["likes calm and lots of empty space", "likes loud, dense pages", "wants large text and strong contrast", "loves handmade things", "likes strict grids and data", "enjoys jokes and surprises", "prefers dark rooms and late nights", "likes old books"]
def grab(a):
    o = []
    for m in re.findall(r"\{[^{}]*\}", a):
        try: d = json.loads(m); assert all(re.fullmatch(r"#[0-9a-fA-F]{6}", d[k]) for k in ("background", "accent")); o.append(dict(d, font=str(d["font"]).lower(), layout=str(d["layout"]).lower(), idea=str(d["idea"])))
        except Exception: pass
    return o
def hue(x):
    h, l, s = colorsys.rgb_to_hls(*(int(x[i:i + 2], 16) / 255 for i in (1, 3, 5))); return "grey" if s < .12 or l < .06 or l > .96 else ["red", "orange", "yellow", "lime", "green", "teal", "cyan", "blue", "indigo", "purple", "magenta", "pink"][int(h * 12 + .5) % 12]
one = lambda p: f"Design a home page for {p}. Reply with only {FORM}."
def normal(p, i): return grab(ask(PLAIN, one(p), 160, 100 + i)[0])[:1]
def told(p, i): return grab(ask(CURIOUS, one(p) + " Be very creative and original. Avoid generic designs.", 160, 200 + i)[0])[:1]
def listed(p, i): return grab(ask(PLAIN, f"Design a home page for {p}. Give 8 clearly different designs, the last 4 being ones most designers would never think of. Each design is {FORM}.", 1100, 300)[0])[:8] if i == 0 else []
def dice(p, i):
    m, t, h = R0[(p, i)]; d = grab(ask(PLAIN, one(p) + f"\nThe owner {t}. Borrow the look of {m}. The accent color must be a shade of {h}.", 160, 400 + i)[0])[:1]
    return [dict(x, asked=h) for x in d]
R0 = {(p, i): (R.choice(MATERIAL), R.choice(TASTE), R.choice(["red", "orange", "yellow", "green", "teal", "blue", "purple", "pink"])) for p in PAGES for i in range(8)}
out = {}
for name, f in dict(normal=normal, told=told, listed=listed, dice=dice).items():
    J = [(p, i) for p in PAGES for i in range(8)]; got = list(ThreadPoolExecutor(8).map(lambda j: (j[0], f(*j)), J)); D = [dict(d, page=p) for p, ds in got for d in ds]; out[name] = D; n = len(D)
    per = lambda k: sum(len({k(d) for d in D if d["page"] == p}) for p in PAGES) / 8
    top = lambda k: (lambda c: f"{c[0]} {100 * c[1] // n}%")(Counter(map(k, D)).most_common(1)[0])
    print(f"{name}: {n} usable of 64 | different per page (of 8): accent colors {per(lambda d: hue(d['accent'])):.1f}, fonts {per(lambda d: d['font']):.1f}, layouts {per(lambda d: d['layout']):.1f} | most common: accent {top(lambda d: hue(d['accent']))}, font {top(lambda d: d['font'])}" + (f" | followed the color asked: {sum(d['asked'] in hue(d['accent']) or (d['asked'], hue(d['accent'])) in {('blue','cyan'),('blue','indigo'),('green','lime'),('teal','cyan'),('pink','magenta'),('purple','indigo'),('purple','magenta')} for d in D)}/{n}" if name == "dice" else ""), flush=True)
json.dump(out, open(sys.argv[1], "w"))

"""Chart: drift against bits read per weight, one word at a time and eight at once. usage: chart.py results-0.6b.jsonl OUT.png"""
import json, sys, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
R = [json.loads(l) for l in open(sys.argv[1])]
g = lambda b, k, txt="text2": sorted({(r["bits_read"], r["kl"]) for r in R if r["base"] == b and r["texts"] == txt and (r["k"] == k or r["f"] == 1)})
ink, mute = "#191919", "#666666"; plt.rcParams.update({"font.size": 11, "font.family": "DejaVu Sans"}); fig, ax = plt.subplots(figsize=(9, 5.4), dpi=150)
shr = sorted((r["bits_read"], r["kl"], r["base"]) for r in R if r["texts"] == "text2" and r["f"] == 1 and r["base"] != "MIX"); mix = [(r["bits_read"], r["kl"]) for r in R if r["texts"] == "text2" and r["base"] == "MIX" and r["f"] == 1][0]
for pts, c, m, ls in ((shr, "#666666", "s", "--"), (g("Q4_K", 1), "#257de0", "o", "-"), (g("Q4_K", 8), "#f47230", "^", "-")):
    ax.plot([p[0] for p in pts], [p[1] for p in pts], ls, color=c, marker=m, ms=9, lw=2, markeredgecolor="white", markeredgewidth=1.5)
ax.plot(*mix, "D", color=mute, ms=9, markeredgecolor="white", markeredgewidth=1.5)
ax.set_xlim(4.75, 2.45); ax.set_ylim(0, .65); ax.set_xlabel("Bits read per stored number, for each trip through the model (less reading = faster)", color=ink); ax.set_ylabel("Drift from the original model (KL, lower is better)", color=ink)
t = lambda s, x, y, **k: ax.text(x, y, s, color=ink, fontsize=10.5, **k)
t("Everything read,\n4-bit file", 4.68, .085); t("Skip unneeded parts,\ndrafter checks 8 words at once", 3.92, .47, ha="center"); t("Plain 3-bit file", 3.42, .262); t("Our best mixed-size file", mix[0] - .04, mix[1] - .007); t("Skip unneeded parts,\none word at a time", 3.05, .075)
ax.set_title("Skipping beats shrinking, until the drafter is on", loc="left", color=ink, fontsize=14, fontweight="bold", pad=26); ax.text(0, 1.025, "Measured on Qwen3-0.6B, three texts not used for tuning. Quality only, no speed was measured.", transform=ax.transAxes, color=mute, fontsize=10)
ax.grid(axis="y", color="#e6e6e6", lw=.8); ax.set_axisbelow(True)
for s in ("top", "right"): ax.spines[s].set_visible(False)
for s in ("left", "bottom"): ax.spines[s].set_color("#bbbbbb")
ax.tick_params(colors=mute); fig.tight_layout(); fig.savefig(sys.argv[2])

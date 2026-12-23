"""Chart: which numbers did Bonsai's training change?"""
import json, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
r = json.load(open("results-bonsai-edge.json")); y = [100 * v for v in r["changed_share_by_size_rank_2.5"]]; x = [i * 8 + 4 for i in range(16)]
f, a = plt.subplots(figsize=(9, 4.6), dpi=130); a.bar(x, y, 7, color="#3b6ea5"); a.axvline(42, color="black", ls="--", lw=1.3)
a.text(52, 48.5, "border: smaller numbers become 0,\nbigger ones become -1 or +1", va="top", fontsize=10)
for i, v in zip(x, y):
    if v >= 1: a.text(i + (1.2 if v > 40 else 0), v + .7, f"{v:.0f}%", ha="center", fontsize=9)
a.text(108, 3, "biggest numbers:\nalmost none changed", ha="center", fontsize=10)
a.set_ylim(0, 50); a.set_xlabel("Numbers in each group of 128, from smallest (left) to biggest (right)"); a.set_ylabel("Share that differs from simple rounding (%)")
a.set_title("Bonsai 2.5 differs from simple rounding almost only near the border", loc="left", fontsize=12); a.spines[["top", "right"]].set_visible(False)
f.tight_layout(); f.savefig("border-chart.png")

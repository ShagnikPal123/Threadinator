import json, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
rows = [("Base model (no self-training)", 52.0, 54.17),
        ("Self-trained, default recipe, seed 1", 57.75, 58.5),
        ("Self-trained, default recipe, seed 2", 56.5, 58.0),
        ("Self-trained, default recipe, seed 3", 54.0, 58.17),
        ("Best rejected proposal (no-memory try 3)*", 58.25, 61.17)]
fig, ax = plt.subplots(figsize=(9, 4.2)); y = range(len(rows)); h = 0.38
for i, (n, d, t) in enumerate(rows):
    ax.barh(i - h/2, d, h, color="#9aa7b8", hatch="//", edgecolor="black"); ax.text(d + 0.3, i - h/2, f"selection {d:.1f}%", va="center", fontsize=8)
    ax.barh(i + h/2, t, h, color="#2f5d8a", edgecolor="black"); ax.text(t + 0.3, i + h/2, f"sealed test {t:.1f}%", va="center", fontsize=8)
ax.set_yticks(list(y)); ax.set_yticklabels([r[0] for r in rows], fontsize=8); ax.invert_yaxis(); ax.set_xlim(45, 68)
ax.set_xlabel("Accuracy on arithmetic (percent). Striped = 400-item selection set, solid = 600-item sealed test")
ax.set_title("SmolLM2-360M teaching itself arithmetic, measured 2026-12-22 (cloud CPU)\n* looked at after the loop rejected it; not a loop result", fontsize=9)
plt.tight_layout(); plt.savefig(__file__.replace("chart.py", "chart.png"), dpi=130)

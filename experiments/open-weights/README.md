# What published weights show (2026-12-23, UTC)

Read straight from Hugging Face in small pieces, with no whole-model downloads. **These are measurements of stored numbers only. No answers were generated, so nothing here is a speed or quality result of ours.**
Run each script with `python3 NAME.py` (needs numpy).

| Script | Question | Measured |
|---|---|---|
| `bonsai.py`, `bonsai_edge.py` | How does the 1.76-bit Bonsai differ from Qwen3.8-27B? | 35 slices (7 layers, 5 parts, rows 512 to 767). Sign flips against the original: 0.00%. Values that differ from "zero the 42 smallest of each 128": 8.7% (version 2), 9.4% (version 2.5), nearly all near the border. Version 2 to 2.5: 9.2% of values changed. Stored scales are 1.6 to 2.0% above the least-squares scale |
| `glimmer.py` | How far is Meta's trained INT4 Glimmer 1.5 from simply rounding its BF16 file? | 25 slices. 1.32% of codes differ, always by one step, at 0.489 of a step on average (0.5 is the exact border) |
| `glimmer.py` | Do Glimmer's numbers fit ternary as well as Qwen3.8's? | Rounding error 0.187 after rotation for both. Before rotation 0.195 for Glimmer, 0.193 for Qwen3.8 |
| `kimi.py` | What changed between Kimi K3 and K3.1 Pro? | 251.7 million expert values: 24.1% changed, 0.022% changed sign. Codes hold 3.76 bits of information in 4, so perfect packing would take 3.78 instead of 4.25 bits (11% less) |

Limits: few slices, always the same rows. Similar rounding error does not mean similar answers. We compare end products, so how the makers trained is inferred. The K3 pair are two trained models, not a rounding and its original.

Not done: training a small model ourselves with borderline-only changes. No result exists for that.

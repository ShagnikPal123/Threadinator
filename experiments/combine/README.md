# Blend models, or pick the best one per job?

Measured 2026-12-22 on a cloud CPU, llama.cpp b13598, 8-bit files, greedy answers. Three 1.5B models with the same layout: Qwen2.5-Coder, Qwen2.5-Math and Qwen2.5 (general), all Instruct. No speed claims. Nothing ran on a home PC. `bench/kit/tasks.json` was not used.

Questions: first 100 of HumanEval (code), first 100 of GSM8K test (math), 100 of IFEval picked at random with seed 0 (writing with checkable rules). It is not a test of how good the writing is.

| Setup | Code | Math | Writing rules | Total |
|---|---|---|---|---|
| Coding model | 83 | 57 | 48 | 188 |
| General model | 66 | 68 | 46 | 180 |
| Math model | not run | 78 | not run | |
| **Best model per job, perfect picker** | 83 | 78 | 48 | **209** (p = 0.0002 against 188) |
| Picker: small general model sorts each request | 74 | 73 | 46 | 193. 15 requests went to the math model, which has no score there, and count as wrong |
| Picker: word counts | 82 | 78 | 48 | 208 by luck: it called every code question "writing", and writing also goes to the coding model |

| Blend, scored on the first 60 of each | Code | Math | Writing rules |
|---|---|---|---|
| Coding model alone | 54 | 34 | 31 |
| Coding model + the general model's chat training (close relatives, about 1% change) | 53 | 36 | 26 |
| 80% coding + 20% math (distant) | **0** | **4** | not run |
| Half and half, distant models | nonsense text in a short look | | |

Sorting everyday requests (36 written by hand): small model 35, word counts 24.

**How close is close?** `relatives.py` compares the same tensors in two models. 1 = same direction, 0 = unrelated.

| Pair | Likeness | Result |
|---|---|---|
| Qwen2.5 base and general | 0.9996 to 0.9999 | Blends safely |
| Qwen2.5 code and general | 0.35 to 0.66 | Breaks |
| Qwen2.5 code and math | 0.13 to 0.30 | Breaks |
| Glimmer 1.0 and 1.5 | 0.00 (5 tensors). Layer norms 0.01 | Not tried. Averaging cannot work as is |
| Qwen3.5-27B and Qwen3.8-27B | 0.84 to 0.96 (4 tensors) | Not tried |
| Qwen4-35B-A3B and Swift-Qwen4 | 1.0000 (3 tensors) | Not tried |

**Shrinking one model for one job** (coding model, IQ3_XXS, 769 MB each, drift from the 8-bit file, 16 pieces of 512 words, lower is better):

| Sample text used | Drift on unseen code | Same top word | Drift on unseen math | Same top word |
|---|---|---|---|---|
| Code | 0.0786 | 92.4% | 0.0884 | 90.0% |
| Math | 0.0912 | 92.1% | 0.0778 | 91.3% |
| Half and half | 0.0837 | 92.5% | 0.0792 | 90.7% |

A file made for one job beats the mixed one by only 6% and 2%, so one mixed file is enough.

Mistakes caught: Qwen2.5-Math uses position base 10,000, the others 1,000,000. The first run used the wrong one (math 48 instead of 78) and was thrown away. `set_rope.py` fixes it. The half and half blend was tried with both.

Limits: tiny models, 100 questions per skill, one run each. The general and coding models ran on a faster cloud CPU than the rest. Which model gets which job was set by its purpose, except writing rules, where 48 against 46 is a tie.

Files: `make.py` (blend), `skills.py` (score), `router.py` and `ask_router.py` (pickers), `compare.py` (table), `shrink.sh`, `queue3.sh`, `relatives.py`, `results/`. They expect the work folder layout in `skills.py`: `py/`, `data/`, `models/`, `engine/`. `skills.py` also needs lm-eval's `ifeval` checker files in `py/ifeval_chk/`.

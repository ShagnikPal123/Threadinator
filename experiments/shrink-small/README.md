# Shrinking experiments on small models

Run 2026-12-22 on a cloud CPU (4 cores, no GPU). **Quality only: nothing here says anything about speed.** Every number is measured unless marked otherwise.
Raw scores: `results-final.json` (final texts), `results-qwen.json` (development texts), `results-smol.json`, `coding-qwen.json`. Commands are at the end.

## The answer

On Qwen3-0.6B, our file stays 56 to 61% closer to the original than the best stock llama.cpp file we could make at the same size, and it runs in stock llama.cpp.
**On real coding tasks it clearly wins at 279 MB and does not win at 308 MB.** It is still worse than the original.

Drift is KL: 0 is identical, lower is better. These three texts were scored once, after every choice was made.

| File | Size | Spoken fragments | Rust code | Moby Dick | Mean drift | HumanEval passed, of 164 |
|---|---|---|---|---|---|---|
| Original, 16-bit | 1198 MB | 0 | 0 | 0 | 0 | 34 |
| **Ours, 279** | 279.0 MB | **0.183** | **0.018** | **0.216** | **0.139** | **24** |
| llama.cpp automatic planner | 279.0 MB | 0.399 | 0.034 | 0.518 | 0.317 | 11 |
| Hand-made llama.cpp mix E | 278.1 MB | 0.411 | 0.057 | 0.533 | 0.334 | not run |
| Hand-made llama.cpp mix D | 276.6 MB | 0.436 | 0.061 | 0.576 | 0.358 | 10 |
| llama.cpp default recipe IQ3_XXS | 279.0 MB | 0.582 | 0.113 | 0.827 | 0.507 | not run |
| **Ours, 308** | 308.0 MB | **0.122** | **0.012** | **0.152** | **0.095** | 29 |
| Hand-made llama.cpp mix C | 308.1 MB | 0.300 | 0.034 | 0.397 | 0.244 | not run |
| Hand-made llama.cpp mix D-308 | 305.7 MB | 0.308 | 0.036 | 0.421 | 0.255 | 35 |

Coding, paired exact tests: ours 279 against the automatic planner p = 0.004, against mix D p = 0.0005. Ours 308 against D-308 (29 against 35) p = 0.31, so neither is shown to be better. Original against ours 279, p = 0.04.
The final Rust text turned out to be largely number tables, so it is a weak test of code. On the development Rust text (normal code) ours scored 0.117 against 0.255 to 0.520 for the 279 MB rivals.
Both of our files also load in a second llama.cpp build (13209) and give similar drift there (0.157 and 0.098, against 0.165 and 0.104 in the build used here, 2 pieces of news).

## Where the gain comes from (279 MB, development texts)

| Step | Mean drift |
|---|---|
| Our bit plan, rounded by stock llama.cpp | 0.354 |
| + word table rounded with error feedback | 0.222 |
| + layers rounded with error feedback | **0.163** |
| + 200 steps training only the scales | 0.179 (no gain; 0.139 on the final texts, the same as without) |

**Biggest surprise: the word table.** It holds a quarter of this model's numbers. In this model the same table also picks the next word, so careless rounding hurts twice. Stock llama.cpp keeps it large. Rounding it against what the last layer sends it let it drop to 3 bits, and the saved bytes went to the layers.
**This part may not carry over to Glimmer**, whose table is a small share of the file and is kept in normal RAM. The layer rounding step is the part to carry over first.

## A claim that was wrong, and is withdrawn

The first version of this page said our 309 MB file beat anything llama.cpp made at that size. A separate reviewer disproved it with one hand-made mix: 0.303 at 308.1 MB against our 0.442. Two mistakes of mine:
- I forced an 8-bit word table (165 MB) on every file, so every rival was crippled.
- The planner averaged every word position. One odd first word made two tensors of the last layer look like 73% of all damage. It now counts only positions the scorer counts, and the damage is spread evenly over the layers.

What survives from that round, at identical storage types (309 MB, layers at 2.50 bits, development texts): stock rounding 1.332, error feedback 0.779, clean-up sweeps on the 2-bit parts 0.609, rounding each layer on what it really receives 0.598, training only the scales 0.442.

## What failed

| Idea | Result |
|---|---|
| Every layer at 2 bits | Broken whatever the method: top word matches 13 to 62% |
| Low-rank patch instead of more bits, at equal bytes, on the old 2.50-bit file | More bits won at every rank: 8 (0.711 against 0.749), 32 (0.603 against 0.723), 64 (0.494 against 0.699). The patch was the best one for each layer's output error, but it was not trained |
| Training only the scales | Helps a badly damaged file (0.598 to 0.442), not a good one (0.163 to 0.179) |
| Clean-up sweeps at 3 bits | No real gain (0.345 against 0.351) |
| Cap extreme words in the statistics | Worse: 0.474 to 0.659 with ordinary rounding. In an early layer the first word of a text holds 99.9% of the signal and matters to everything after it. Counting it apart changed nothing beyond noise |
| Let each layer repair drift from earlier layers (GPTAQ idea, full strength) | Much worse: 0.96 against 0.34, though that run also used half the sample text. Cause not proven |

## Sample text (even 3.06 bits, error feedback, development texts)

| Tuned on | News | Rust | Hamlet | Mean |
|---|---|---|---|---|
| Half code, half prose | 0.323 | 0.233 | 0.479 | **0.345** |
| Prose only | 0.294 | 0.436 | 0.463 | 0.398 |
| Code only | 0.499 | 0.233 | 0.662 | 0.465 |

Code only was no better on code and much worse on everything else.

## SmolLM2-360M (simulated size)

Its layers are 960 wide and llama.cpp's IQ formats need multiples of 256, so no real small file can be made. Rounded weights were stored back at 16 bits.

| Method | 3.06 bits: news, Rust, Hamlet, mean | 2.06 bits: news, Rust, Hamlet, mean |
|---|---|---|
| Stock importance-weighted rounding | 0.293, 0.238, 0.742, **0.424** | 2.576, 2.272, 2.711, **2.520** |
| Error feedback | 0.232, 0.196, 0.761, **0.396** | 1.697, 1.405, 2.742, **1.948** |
| Error feedback and sweeps | 0.220, 0.189, 0.763, **0.391** | 1.719, 1.425, 2.636, **1.927** |

Error feedback cut drift by only 7% at 3.06 bits and 23% at 2.06 bits, and Hamlet did not improve. So the size of the gain depends on the model.

## Limits

- Two tiny models. Small models lose more at low bits, so neither sizes nor gains can be assumed for Glimmer.
- The winning files average about 3.7 and 4.1 bits with the table counted, not the 2 to 2.5 bits we aim for on Glimmer. This model breaks before that.
- None of the steps is new by itself: error feedback is GPTQ (2022), and mixed bits and scale training are published. Rounding the shared word table by its effect on the output is not new either: SoftWater (https://arxiv.org/abs/2608.12026, 2026-08-12) judges it by the drift in next-word odds and also tests a model with a shared table. Ours is a simpler relative: error feedback using the last layer's outputs. We found no version in llama.cpp's file format (short search, `research/novelty.md`).
- One run per file, one calibration sample. The development texts were used to compare many files, which is why the final texts exist.
- Not compared with ISTA's GSQ-RCO or Basalt's STQ: we found no file of theirs for this model, but did not search hard.
- Each text is 12 pieces of 512 tokens, of which the scorer counts the second half: about 3,060 scored tokens per text.

## Run it again

```bash
# conda-forge pytorch 2.14.1 CPU, gguf, numpy; llama.cpp from the llama-cpp-python 0.3.38 source package, built with -DGGML_NATIVE=ON
export LLAMA_LIB=/path/to/llama.cpp/build/bin REFINE=/tmp/librefine.so
g++ -O3 -march=native -ffast-math -fopenmp -shared -fPIC refine.cpp -o $REFINE
python get_model.py ai/qwen3 0.6b-bf16 qwen.gguf            # 1.2 GB, sha256 f9c9f1d3...
python texts.py DOWNLOADS text; python texts2.py DOWNLOADS text2      # NLTK data, Rust crates, Python's own library
python hess.py qwen.gguf text h/raw                          # 7 minutes
python hess.py qwen.gguf text h/cap cal_prose,cal_code 128 4
python mix.py h/raw h/cap h/mix
python plan.py qwen.gguf text h/mix cache best IQ2_XXS,IQ3_XXS,Q4_K,Q5_K,Q6_K IQ3_XXS,Q4_K,Q5_K,Q6_K,Q8_0 slopes plans/fair 279 308
python build.py qwen.gguf h/mix cache ours-279.gguf best @plans/fair.279.json
python score.py qwen.gguf text2 results.json 512 12 ours-279.gguf
python coding.py HumanEval.jsonl.gz coding.json ours-279.gguf         # the data file is inside the PyPI package human-eval 1.0.3
# rivals
llama-imatrix -m qwen.gguf -f text/cal_mix.txt -c 512 -o im.gguf
llama-quantize --imatrix im.gguf --target-size 279016096b qwen.gguf auto.gguf 4     # needs a recent build; 13209 used
llama-quantize --imatrix im.gguf qwen.gguf default.gguf IQ3_XXS 4
sh rivals.sh llama-quantize im.gguf qwen.gguf plans OUT      # mixes D and E, and our plan with stock rounding
# mix C: --tensor-type attn_v=q4_k, attn_k=q4_k, ffn_down=q4_k, attn_q=iq3_xxs, attn_output=iq3_xxs, base type IQ3_XXS
```
`seq.py` (layer by layer) and `tune.py` (scales only) still run, but the winning files do not use them. `patch.py` was written for the old plan files.

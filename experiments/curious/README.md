# Making a small local model explore

Run 2026-12-22, cloud CPU (4 cores), Qwen3-1.7B 8-bit (Docker Hub `ai/qwen3:1.7b-q8_0`), llama.cpp b13598. Everything here is measured unless marked otherwise. No speed claims.


## The answer
Trying again fresh and checking beats one normal answer. Exploring (new ideas, notes on failures, curious personality) ties with plain retries on this small model. The weak spot is the checker.

At most 1,000 written tokens per task, 156 scorable MBPP+ tasks. One example shown to the model.

| Method | Right, of 156 | Wrong answers the checker let through | Tokens per task |
|---|---|---|---|
| One normal answer | 86 | no checker | about 120 |
| Draft, then edit own answer | 92 | 30 | 333 |
| Plain fresh retries | 96 | 32 | 317 |
| Full exploring | 97 | 29 | 353 |
| Plain retries, checker knows 3 examples instead of 1 (added after seeing the results) | 100 | 21 | 363 |

Paired exact tests: retries against one normal answer 10 to 0, p = 0.002 (it cannot lose, since its first try is that answer). Full against retries 8 to 7, p = 1. Edit against retries 3 to 7, p = 0.34. Stricter checker: right 8 to 4, p = 0.39, not proven; wrong answers let through 14 to 3, p = 0.013.
Main comparisons in the plan (full against retry, edit against retry): **neither passes**.

On the 77 tasks every method ran: one normal answer 45, one long thinking answer 46 (712 tokens), edit 47, retries 48, curious personality 50, full 52, stricter checker 53. No gap between the retry methods here is proven.

Copies: 101 of 178 edits (57%) handed back an answer it had already given. Plain retries 68 of 183 (37%), full exploring 13 of 120 (11%).

## Sameness of web page designs (64 designs per way)
| Way | Different accent colors | Exact #FF6B6B | Layout called "modern" | Fonts per page, of 8 |
|---|---|---|---|---|
| Normal | 20 | 17 | 61 | 3.9 |
| Told to be very creative | 22 | 16 | 32 | 4.8 |
| Asked for 8 at once | 30 | 3 | 21 | 7.2 |
| Program deals taste, material, color | 40 | 0 | 25 | 3.5 |

The color was one of the things dealt, so part of that gain is by design. 55 of 64 followed it.

## Wanting something (120 rounds per version, 3 lives of 40)
| Version | Different claims | Expectation proved wrong |
|---|---|---|
| Asked each time (run 1 / run 2) | 17 / 13 | 23 / 26 |
| Sees its notebook | 3 | 1 |
| Notebook plus biggest surprise | 6 | 24 |
| Program deals topics | 58 | 44 |
| Program deals topics and chases surprises | 51 | 23 |

Chasing surprises did not find more than dealing alone.

## Files
| File | What |
|---|---|
| `make_tasks.py` | task sets: fresh hidden-rule puzzles, MBPP+ coding tasks (one example shown, hidden tests score) |
| `explore.py` | the methods: think, retry, edit, curious, ideas, full |
| `final.py` | the main table and paired tests from the saved results |
| `report.py` | quick look at one results file. `unscorable.json`: 4 tasks left out for every method |
| `design.py` | sameness of web page designs |
| `drive.py` | the model invents number claims, code checks them, surprise picks the next topic. Off switch: a file named STOP beside it |
| `sandbox.py` | runs model-written code as user nobody, no network, time and memory limits (Linux, needs root) |
| `results-*` | raw output, every try included |

## Run it again
```
llama-server -m qwen3-1.7b-q8.gguf --host 127.0.0.1 --port 8078 -c 32768 -np 16 --no-kv-unified --cache-ram 0
python make_tasks.py MbppPlus.jsonl.gz tasks.json      # from github.com/evalplus/mbppplus_release, v0.2.0
ARMS="retry edit full" python explore.py tasks.json out.jsonl test
python report.py out.jsonl
python design.py design.json
ARMS="asked topics want" SEED=11 python drive.py drive.jsonl 40 3
```
Default prompt cache (8 GB) ran the 16 GB machine out of memory, so keep `--cache-ram 0`. The prompts use Qwen's chat format; another model needs `ask()` changed.

## Limits
- One small model, one run per method. With 156 tasks a real gap under about 8 points can be missed.
- MBPP+ is public, so the model may have seen some tasks. Every method faced the same ones.
- "Different claims" counts different true/false patterns over 1 to 300. The code does not always match the words of the claim.
- Variety of designs is counted, not quality.
- The hidden-rule puzzles were dropped: near zero for every method on the practice set.
- bench/kit/tasks.json was not used.

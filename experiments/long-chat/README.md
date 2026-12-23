# Long chats without losing detail: what was tested

Run 2026-12-22 on a 4-core cloud CPU. Plan, with every change made along the way: `plan.md`.
Model: Qwen3-4B-Instruct-2507 Q4_K_M (sha256 3605803b...), temperature 0, one run. Engine: llama.cpp source inside llama-cpp-python 0.3.38, built with GGML_NATIVE=ON.
Test chats: LoCoMo conv-41, 42, 44, 48. 120 questions with an answer, 40 trick questions without one.

| Kept for the model | Tokens read, median | Right, of 120 | One fact | Several facts | Dates | Trick question refused, of 40 |
|---|---|---|---|---|---|---|
| Full chat | 23,994 | 74 | 34/40 | 31/40 | 9/40 | 22 |
| Last 1,024 tokens + 1,024 of exact old messages | 2,011 | 66 | 35/40 | 24/40 | 7/40 | 33 |
| Last 1,024 tokens + all of LoCoMo's own day summaries | 4,962 | 36 | 8/40 | 21/40 | 7/40 | 37 |
| Last 2,048 tokens | 1,932 | 13 | 4/40 | 8/40 | 1/40 | 37 |

Exact paired tests on the 120: recall against summaries p = 0.00004; recall against full chat p = 0.13 (no difference shown).
Pass mark (beat summaries, lose at most 10 points to the full chat): met, 6.7 points behind.
One chat only (conv-48, 30 questions): rolling summary by the same 4B model 7 right, stronger summaries 7, recall 15, full chat 13. The rolling summary ignored its word limit and was cut off, so it lost the later months.

**Dates fix** (`dates.py`): code writes the real date behind "yesterday" or "last week". 40 date questions from the two practice chats, same messages shown: 13 right without, 29 with, p = 0.0001. The wording for weeks ("the week before 8 May") was chosen after seeing how LoCoMo words its answers, which helps it here.

**Search only, no model** (`choose.py`, `find_lme.py`): with 1,024 recalled tokens, all needed messages were found for 71.0% (words), 75.9% (meaning) and 74.6% (both) of 1,304 LoCoMo questions. LongMemEval-S, chats of about 120,000 tokens, word search, 120 questions: at least one needed message found for 78% in 2,048 tokens and 90% in 8,192; all of them for 54% and 74%.

**Save to disk** (`disk.py`): 3,516 tokens read in 77.6 s, saved in 0.19 s, reloaded in 0.17 s, 518.5 MB. With the disk cache emptied: 1,742 tokens, 35.6 s against 0.15 s, 256.9 MB, and the reloaded chat wrote the same words as one kept in memory.

**Room on the card** (`glimmer_room.py`): predicted only.

## Limits
- One small model, one run, friendly chats between two people. No code, no Glimmer, no GPU.
- Claude marked the answers. The method was hidden for the first 247 different answers. The last 23 were all from the full chat, so not hidden.
- Recall plus summaries was planned and not run. Standing rules kept word for word were not tested.
- LoCoMo is CC BY-NC: fine for this test, not for shipping inside the app.

## Run it again
```bash
# data: npm package @db0-ai/benchmark 0.3.0 (locomo10.json, longmemeval_s.json); models: Docker Hub ai/qwen3:4b-instruct-2507-q4_K_M, ai/embeddinggemma:300M-Q8_0
llama-server -m emb.gguf --embeddings --port 9940 -c 16384 -np 8 -ub 2048 -b 2048 &
python embed.py locomo10.json http://127.0.0.1:9940 vec.npz && python choose.py locomo10.json vec.npz
llama-server -m q4b.gguf --port 9941 -np 1 -c 36864 -t 4 -cram 0 --slot-save-path slots/ &
python ask.py locomo10.json vec.npz answers.jsonl http://127.0.0.1:9941 cutoff,recall,bigsummary,full 1
python judge.py list answers.jsonl verdicts.json; python judge.py mark answers.jsonl verdicts.json "numbers"; python judge.py score answers.jsonl verdicts.json
python dates.py locomo10.json vec.npz dates-answers.jsonl http://127.0.0.1:9941
```

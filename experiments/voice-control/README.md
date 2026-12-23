# Voice control: sorting speech while a job runs

Run 2026-12-22 on a 4-core cloud processor, no graphics card, llama.cpp b13598.
**Result: the cascade (small model first) missed its pass mark.** One 4B model with 8 examples sorted 330 of 395 pieces correctly, with 19 wrong actions in 171.

| Method | test.txt, of 228 | fresh.txt, of 167 | Wrong actions, of 171 | Middle delay, test.txt |
|---|---|---|---|---|
| Qwen3.5 4B Q4_K_M alone, 8 examples | 184 | 146 | 19 | 1,506 ms |
| Cascade A: 0.8B if at least 0.811 sure, else 4B | 184 | 146 | 20 | 1,795 ms |
| Cascade B: 0.8B if keyword rules agree, else 4B | 191 | 140 | 21 | 1,673 ms |
| Keyword rules | 168 | 88 | 16 (and 101 real orders missed) | 0 |
| Qwen3.5 0.8B Q8 alone, no examples | 81 | 81 | 123 | 274 ms |
| Laya 0.4B decision model | 102 | 69 | 99 | 363 ms |

Cascade delays are the two models' separately measured delays added up. The models never ran together.

## Files
- `PLAN.md`: the plan and every change made before scoring. `dev.txt`, `test.txt`: written by Claude. `fresh.txt`: written by a separate Claude reviewer who had not seen the rest.
- `label.py` (ordinary models), `decide.py` (decision models), `rules.py`, `cascade.py`, `final.py` (all scores), `after.py` (looked at after scoring: ideas, not results).
- `answers/`: every saved answer with its chances and delay. `answers/early/`: first runs, before the fixed instructions were kept in memory, so their delays are too high.

## Run again
```bash
python3 get_model.py ai/qwen3.5 4b MODELS/qwen3.5-4b.gguf            # 2.74 GB
python3 get_model.py ai/qwen3.5 0.8b-q8_0 MODELS/q35-0.8b-q8_0.gguf  # 0.81 GB
bash run.sh MODELS LLAMA_FOLDER fresh.txt OUT qwen3.5-4b:2 q35-0.8b-q8_0:1
python3 final.py answers
```
`run.sh` is for Linux. For Glimmer, start llama-server with `--slot-save-path FOLDER -np 1`, then `python label.py PORT fresh.txt OUT.json 3`. Its thinking [cannot be turned off](https://dev.meta.ai/docs/muse-glimmer/settings), so option 3 starts the answer for it. Checked with Qwen3.5 0.8B only.

## Lessons
- Qwen3.5 rereads the whole prompt each time unless the fixed start is saved and restored (`/slots/0?action=save` and `restore`). That cut the 4B's middle delay on dev from 3,759 to 1,317 ms with the same score.
- Decision models (Kev, Laya, Julia-1) were poor at this out of the box, with two wordings each. Best on dev: Kev 4B, 29 of 60.
- With no job running, CHANGE is impossible, so code can turn it into NEW: +6 on test.txt, 0 on fresh.txt (seen after scoring).
- Rules written by the same author as the test looked good (74%) and fell to 53% on another author's text.
- Nothing here may be used to train a model: the sentences are Claude's.
- Glimmer's chat template puts today's date near the top of every prompt. A saved prompt start stops matching at midnight, so save it again when the date changes, or fix the date text (found by the cloud Glimmer thread, 2026-12-23 UTC).
- Option 3 does skip Glimmer's thinking: the template opens and closes an empty thinking part. On dev.txt Glimmer IQ3_XXS got 60 of 60 (cloud processor).

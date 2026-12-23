# Self-improving model loop, v0 (2026-12-22)

**Result, in one line:** a tiny model teaching itself from its own checked answers gets better on unseen problems (+4.0 points, measured). The outer loop, where a local model proposes better training recipes, **kept nothing** in 9 tries. Its acceptance rule was too strict for the noise, and the proposer was weak. Research map with links: `RESEARCH.md`. Chart: `chart.png`.

## What the loop does
```
 proposer (local Qwen2.5-1.5B, user "loop", no network)
   | writes a recipe JSON (only whitelisted keys, clamped to ranges)
   v
 builder (user "loop", no network, 25-min limit)
   SmolLM2-360M answers fresh arithmetic problems -> Python checks them ->
   keeps only correct answers -> trains a LoRA from the ORIGINAL base (STaR style), 1-2 rounds
   v
 frozen copy -> judge (user "judge", secret problem seeds, folder the loop cannot read)
   returns ONE number: accuracy on a 400-item selection set
   v
 controller (root = the person's side): keep only if the score beats the best by 2 points;
   stop after 3 misses in a row or 5 hours. A 600-item sealed test is run once, at the very end.
```
Tasks: 3-digit minus 3-digit, 3-digit times 1-digit, 4-digit plus 4-digit. All answers come from the local models; nothing from Claude. `bench/kit/tasks.json` is not used.

Guard checks (measured): the loop user got "Permission denied" reading the judge's secrets, "Network is unreachable" on the internet, and "Permission denied" writing the code folder.

## Results (measured: cloud CPU, 4 cores, torch 2.16.0+cpu, transformers 5.27.1, peft 0.22.0, 2026-12-22)
| Model | Selection set (400) | Sealed test (600) |
|---|---|---|
| SmolLM2-360M-Instruct, unchanged | 52.0% | 54.2% |
| Self-trained, default recipe, seed 1 | 57.8% | 58.5% |
| Self-trained, default recipe, seed 2 | 56.5% | 58.0% |
| Self-trained, default recipe, seed 3 | 54.0% | 58.2% |
| Best rejected proposal (no-memory try 3: 2 rounds, lr 1e-4)* | 58.3% | 61.2% |

\* Scored on the sealed test only after the loop had rejected it, to see if the rule threw away a real gain. One run, picked by its selection score, so it may be luck: the gap to the controls is about 3 points, and one 600-item score moves about ±2.

Outer-loop tries (selection set; the bar was 59.8% = best control 57.8 + 2):
- Proposer **with** memory of past tries: 55.8, 54.8, then it repeated an old recipe → stopped.
- Proposer **without** memory: 55.8 (same proposal as above, same score: builds repeat exactly), one over the 25-min limit, 58.3.
- **Random** recipes: two over the time limit, 55.3.

## What we learned
1. **Self-training with a checker works on a 360M model:** +4.0 points on the sealed test (54.2 → 58.0-58.5, three seeds), with no outside data.
2. **The rule was stricter than intended.** The same recipe gave 54.0-57.8 on the selection set (4-point spread) but 58.0-58.5 on the larger sealed set. The bar started from the *luckiest* of 3 control runs, so a 2-point margin over it was really about 4 points over the average. This is the winner's curse from RESEARCH.md, hitting the baseline.
3. **A 1.5B proposer is weak:** 4 usable proposals of 5, one repeat, and wrong reasoning ("decreased from 0.0002 to 0.0005"). Memory did not help in 2 builds. That is too few to judge; STOP (2310.02304) found the same with weak improvers.
4. **Budgets must kill the whole process tree.** In the first run the time limit stopped the wrapper but left the build running. The next build ran out of memory. Fixed with process groups, and checked: later over-limit builds stopped cleanly.
5. **Cost:** 8-25 minutes per build on 4 CPU cores. Jobs here stop at 2 hours, so the controller now runs in phases.

## Next (v1), proposed, not done
- Acceptance: compare paired per-item results against the *average* of the controls, with a 1,000+ item selection set.
- Let the proposer change **code** (a data filter or training step) inside the same sandbox, with the judge left as is.
- A stronger local proposer (Glimmer on a real GPU), and a coding task with unit tests as the checker.

## Rerun
```
# as root, cloud machine: users loop/judge, /opt/sil/code (copy of this folder), /srv/judge/secret.json (700, judge)
python3 orchestrate.py OUTDIR null
python3 orchestrate.py OUTDIR arm llm_memory      # also: llm_nomemory, random
python3 orchestrate.py OUTDIR test
```
Raw logs: `results-2026-12-22/` (log.jsonl, judge-scores.jsonl, each recipe and build log).

## v1: fixed keep-rule (measured 2026-12-23, same machine and builds)
New rule (`rule.py`): score item by item on a **fresh 1,200-item** selection set. Keep a candidate only if it beats the **average of the 3 control builds** by at least 1 point **and** by 2 standard errors of the paired gain. The paired standard error came out at 0.5 to 1.0 points, so the rule can now see gains of about 2 points, where v0 effectively needed about 4.

Rescored on the new selection set: controls 54.5 / 52.75 / 53.75%. Earlier tries, as gain over the controls' average: memory try 1 +0.58 (z 0.77), memory try 2 -0.42, no-memory try 3 +0.92 (z 1.48), random try 3 +0.17. **Nothing kept.**
- Correction to v0: the "best rejected" try (61.2% sealed) gains only +0.9 points on 1,200 fresh items. Its v0 sealed score was mostly luck, and v0 was right to reject it.

Fresh 1,000-item sealed set, never used before. Only base and controls were scored, because nothing was kept: base 50.6%, controls 54.2 / 55.5 / 55.4%. The paired gain of self-training over base is **+3.6, +4.9, +4.8 points (SE about 1.0 each)**. The self-training gain holds on fresh items. Recipe search has shown no gain yet.
Raw: `results-v1-2026-12-23/` (per-item results in items/).

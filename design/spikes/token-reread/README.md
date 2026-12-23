# token-reread: how much does re-reading cost?
Counts prompt tokens read and reused in a made-up 40-turn session. Script: `reread.py`.

    $env:LLAMA_API_KEY="k1"; .\llama-server.exe -m MODEL.gguf -c 45056 -np 1 --port 18600 --host 127.0.0.1
    python reread.py http://127.0.0.1:18600 MODEL k1 A B C E

**Measured 2026-12-22**, llama.cpp build 12939, Linux, no GPU, a tiny random model (2,300 words of instructions, 600 words added per turn, last turn about 27,000 tokens; the server also needed `--override-kv llama.context_length=int:65536`):

| Case | Read | Reused |
|---|---|---|
| A. No reuse | 590,480 | 0 |
| B. Reuse on | 23,713 | 566,767 |
| C. Reuse on, a clock at the very top | 590,487 | 151 |
| E. As B, 150 words per turn instead of 600 | 8,618 | 212,862 |

Case D (16,200 words of instructions, no reuse) was not run. Predicted: about 1,146,000.
Limits: one run each (counts, not speeds). The text is random words. Glimmer keeps only 2,048 tokens in most layers, so its reuse relies on checkpoints and needs its own run.

# Testing Threadinator's models

> `kit/tasks.json`, the 20 unseen coding tasks, is not in this repo, so that no model can train on it. The PC check, speed, drafting and timeline tests do not use it. `bench.py`'s coding part does.

One command checks the PC, then measures both models. It is in `bench/kit/`. The PC check has run on the **laptop** (RAM to GPU copy 14.36 GB/s, RAM read 70.9 GB/s, 14,642 MiB of VRAM free). The desktop and both models are still **not measured**.

## Run it (Windows PowerShell, in the unzipped `kit` folder)

```powershell
# 1. PC check only: under a minute, no download
powershell -NoProfile -ExecutionPolicy Bypass -File .\pc-check.ps1

# 2. Short Glimmer trial: about 1 hour (predicted), downloads 14.95 GB the first time
powershell -NoProfile -ExecutionPolicy Bypass -File .\run-tests.ps1 glimmer --quick

# 3. Full test of both models: overnight
powershell -NoProfile -ExecutionPolicy Bypass -File .\run-tests.ps1
```

- It lists every download with its size and waits for a typed `yes`.
- Ctrl+C stops it. The same command carries on from there.
- Results: `results/REPORT.md` (tables), plus one folder per model with exact commands, the model file's SHA-256 and every raw answer.
- Needs Python 3.9 or newer, and an NVIDIA driver of 580 or newer. The script never touches drivers, clocks or power settings. It asks Windows not to sleep while it runs.

## What is tested

| | First model | Second model |
|---|---|---|
| File | Muse Glimmer 1.5 30B GSQ-RCO IQ3_XXS | Qwen4-35B-A3B GSQ-RCO IQ3_XXS |
| Download | 12.63 GB + 1.65 GB drafter | 15.54 GB + **40.96 GB n-gram table** |
| Weights on the GPU | 9.94 GB | 14.03 GB |
| Drafter | separate file, `draft-dflash`, up to 15 tokens | built in, `draft-mtp`, up to 3 tokens |
| Settings | temperature 1.0, top-p 0.95, top-k 64, effort xhigh | same, top-k 20 |

Sources, read 2026-12-22 as copies from 20 and 21 December: [Glimmer card](https://huggingface.co/ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF), [Qwen4 card](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF).

Engine: llama.cpp **b13598** (2026-12-22), Windows CUDA 13.5 build. A 16 GB Windows user reports that Glimmer 1.5 needs [b13526 or newer](https://huggingface.co/Jfish123/Muse-Glimmer-1.5-30B-16GB-GGUF).

| Measurement | How |
|---|---|
| Reading and writing speed | `llama-bench`, 5 runs, with an empty chat, 8,192 tokens and 32,000 tokens |
| Real chat speed | `llama-server`, drafter off and on, short chats and chats of about 8,000 and 30,000 tokens |
| 1 to 4 chats at once | `race.py`, drafter off and on |
| VRAM | `nvidia-smi` twice a second: before loading, and the peak |
| Coding | 20 new tasks with 447 hidden checks, each asked with no system prompt and with `prompts/coding.md` |

Layout is left to llama.cpp's own `--fit` with 1 GB spare, which is the best existing automatic setup and so the fair rival for our tuner.

The exact server command, with `PORT` picked at run time:

```
llama-server -m Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf -c 32768 -np 1 --fit on --fit-target 1024 -fa on --jinja --host 127.0.0.1 --port PORT --reasoning-effort xhigh -md dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf -ngld 99 --spec-type draft-dflash --spec-draft-n-max 15
```

## Predictions to check

| | Predicted | From |
|---|---|---|
| Glimmer VRAM at 32K, no drafter | 11 to 12 GB | An RTX 3080 Ti run of another IQ3_XXS Glimmer file used [11.4 to 11.6 GB](https://llm-bench.io/models/muse-glimmer-1-5-30b-uncensored-iq3-xxs) |
| Glimmer writing speed, no drafter | 35 to 40 tokens/s | Same run: 37.4 to 38.7. Both cards have about 900 GB/s of memory speed |
| Qwen4 fits fully on the GPU | Uncertain | 14.03 GB of weights leaves under 2 GB for chat memory, Windows and the 1 GB spare. `--fit` may move some experts to RAM |

## Bonsai 2.5, for comparison

This is one 7.91 GB file. It is only tested when you name it, so a plain `python bench.py` never downloads it.

```powershell
python bench.py bonsai --quick
python bench.py bonsai
```

Bonsai uses its maker's sampling (top-k 20, min-p 0). Glimmer uses its own (top-k 64) with llama.cpp's default min-p of 0.05. The drafter setting (`draft-mtp`, 3 words) is untested with this file. Older llama.cpp builds load it and write garbage, so read one short answer first. The quick run's 10 answers are too few to rank the models: compare the full runs.

## Test a new version the same way

```powershell
python bench.py glimmer --file C:\path\ours.gguf --tag ours-v1
```

It keeps results apart by tag and refuses to mix two different files under one tag.

**Rival engine, Basalt.** Start Basalt with its model first, then:

```powershell
python bench.py glimmer --server http://127.0.0.1:8080 --tag basalt
```

The pack Basalt's docs list for 16 GB is [`Muse-Glimmer-1.5-30B-STQ-3.00bpw-Attn3.50`](https://github.com/jesdga95/basalt/blob/main/docs/models/museglimmer.md), 13.86 GiB. It is community-made. It is a different compression of the same model, so this compares whole packages, not engines alone. LM Studio and Ollama work the same way, adding `--served-name NAME`.

## Find the fastest drafting setting

Run `sweep.py` after the Glimmer test; it uses the same files, so there is nothing new to download.

```powershell
python sweep.py --quick
python sweep.py
```

It compares 8 settings (plain engine, drafter at 7 or 15 words, copying from the chat, and mixes) on new code, editing a file and a story, and checks that the answers stay the same. The table is `results/sweep-glimmer/SPEED.md` (`sweep-glimmer-quick` for the quick run).

One extra run tests an engine switch that is off by default in b13598 (an engine option, not a driver setting). It is on for this command only; compare it with the same two settings above:

```powershell
$env:GGML_CUDA_GRAPH_OPT=1; python sweep.py --quick --only off d15 --tag graphopt; Remove-Item Env:GGML_CUDA_GRAPH_OPT
```

`bench.py`'s long-chat test uses filler text, so it shows less gain from the drafter than editing real code would. Use `sweep.py` to judge drafting.

First Glimmer numbers, from a cloud processor (measured 2026-12-22, words per pass only): 3.56 on new code, 6.33 on a file edit and 2.20 on a story with 15 drafted words, against 1.0 without the drafter. Speed on a PC is words per pass divided by the time per pass, and that time is not measured yet.

## See where the time goes

Run `timeline.py` after the drafting test; nothing new to download.

```powershell
python timeline.py start effort
python timeline.py agent
```

It times loading, then reading, thinking and writing for 12 coding tasks at 5 thinking settings, each with a score, then a small bug-fixing job with tools. The table is `results/timeline-glimmer/TIMELINE.md`. Predicted: about 1 hour 20 minutes, a rough guess. `dev_tasks.json` is for choosing settings and shares no task with the unseen test in `tasks.json`.

## Waiting: Qwen4 expert-cache test (for the navigator)

Needs the Qwen4 download first (56.5 GB). **Untried on a GPU.** Run it after the Qwen4 test, on the desktop or with other programs closed, because it keeps about 13 GB of experts in RAM (estimate). It uses llama.cpp's own tuner, `experiments/navigator/moe-cache-tune.py`, copied into the `kit` folder:

```powershell
$srv = (Get-ChildItem engine -Recurse -Filter llama-server.exe)[0].FullName
$m = "models/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"
python moe-cache-tune.py --out results/qwen4-cache --markdown -- $srv -m $m -ngl 99 -cmoe -c 8192
python moe-cache-tune.py --out results/qwen4-cache-8000 --max-mib 8000 --markdown -- $srv -m $m -ngl 99 -cmoe -c 8192
```

## What this test cannot show

- **Small quality losses.** With 20 tasks, 18 passes means a true rate anywhere from about 70% to 97%. It catches a broken file or prompt, not a 2-point loss.
- **Quality against the original.** Phase 6 needs KL and top-word match against the full model. `llama-perplexity --kl-divergence-base` does it, but the reference needs a machine that can load the 53 GB original, or the 29.61 GB Q8_0 file as a stand-in ([KL 0.0005 from the original](https://atomic.chat/blog/guides/how-to-run-muse-glimmer-1-5-30b-locally)). The saved scores would take about 6.6 GB for 16,384 scored tokens (predicted: 202,048 words, 2 bytes each).
- **The authors' LiveCodeBench score.** Their 91.62% equals 481 of 525, which fits the 175 newest v6 problems asked 3 times (my arithmetic, not stated by them). Repeating it takes WSL, because the [official grader](https://github.com/LiveCodeBench/LiveCodeBench) uses Linux-only timers, and probably more than a day of GPU time. Worth doing once, when a shrunk Glimmer is ready to compare.

## How the kit was checked (cloud machine, no GPU)

- The answer key was compared with separate brute-force versions on 300 random cases for 11 of the 20 tasks, and with second versions, Python's own tools or published lists for 7 more. I read the other two (`parse_size`, `config_diff`) through by hand. All 20 reference answers pass the grader, and 20 wrong ones fail it.
- The runner went from start to finish with the real llama.cpp b13598 (Linux build) and a tiny random model, including a cut-off run that was resumed.
- The coding test ran on a real small model, to check that it is neither too easy nor broken: Granite 4.0 H Tiny 7B Q4_K_M ([Docker's copy](https://hub.docker.com/r/ai/granite-4.0-h-tiny)), measured 2026-12-22 on a cloud CPU with llama.cpp b13598. It passed 4 of 20 with no system prompt and 5 of 20 with ours. That gap is luck-sized, but its answers were less than half as long (259 against 610 tokens, middle value). Whether Glimmer reacts the same way is not known.
- `pc-check` ran with a stand-in for the NVIDIA driver. That caught a real bug: its first RAM loop read about 4 times too slowly. It now measures its own limit and warns when it gets close.
- `sweep.py --quick`, 2026-12-22 (repeated on short chats after a fix): all 8 settings ran to the end with llama.cpp b13598 on a tiny random model on a cloud CPU, 6 of 6 answers identical for each. This shows that the script works, not that any setting is faster. Not run on Windows, a GPU or Glimmer, and Glimmer's own drafter type (`draft-dflash`) was replaced by `draft-simple` here.
- `timeline.py`, 2026-12-22: loading and the bug-fixing job ran to the end on the tiny random model. The rest was tested on Qwen3-0.6B. Not run on Windows, a GPU or Glimmer.
- Downloads, 2026-12-22: the laptop slept and later closed during the first download, so `bench.py` now keeps the PC awake while it downloads and carries on by itself for about 20 minutes after a dropped connection. Tested here against a server that cuts the connection twice: the finished file was identical. The keep-awake part is not tested on Windows.
- **Not tested:** `bench.py` with a real NVIDIA card, and the two real models. (The PC check itself has run on the laptop.)

Model-written code runs in a separate process with a 20-second limit, in a temporary folder, with file deletion, programs and network calls blocked. That guards against accidents. It is not a security wall.

# Navigator side track

Run 2026-12-22 on a cloud CPU. **The expert choices are recorded from a real model. All times are simulated.** No GPU was used.

## The answer

The navigator works, but it buys little if the CPU can already help quickly with missing experts.
- At the low dial (25% of experts on the GPU) with the laptop's link, it beats llama.cpp's own tuned cache by **5.1%**. At 60% it is 1.0%, and at 85% or more it is nothing.
- It never lost in the 20 settings tried. It misses the +10% pass mark in the main settings.
- It passes +10% at the low dial if the CPU is half as fast as assumed (+12.3%) or the GPU is twice as fast (+14.1%).

So one number from the PC decides it: **how fast the CPU gets through missing experts.**

## What was compared

Granite 4.0 H Tiny (Q4_K_M, Docker Hub, 4.23 GB; 40 layers, 64 experts each, 6 used) wrote 32 answers, 11,898 words, mostly coding. 20 chats trained the navigator, 4 chose every setting, 8 were scored once.

1. **llama.cpp b13598**: a copy of its real cache logic, with the best CPU share picked on the tuning chats.
2. **No guessing**: missing experts go to the CPU or the link, whichever ends the layer sooner. Spare link time copies recently used experts in the background.
3. **Navigator**: the same, but the background copies follow its guesses. It has 922,624 numbers and learns only from the model's own expert choices.
4. **Perfect guess**: the same with the right answer. This is the ceiling.

None of these changes what the model computes: a wrong guess only costs time.

| Laptop link, 14.4 GB/s | On GPU | llama.cpp, ms per word | Navigator | Total gain | Part that comes from guessing | Perfect guess |
|---|---|---|---|---|---|---|
| Main assumptions | 25% | 11.67 | 11.10 | +5.1% | +1.6% | +5.8% |
| Main assumptions | 60% | 11.11 | 11.00 | +1.0% | 0.0% | +1.0% |
| CPU half as fast | 25% | 13.40 | 11.93 | +12.3% | +7.1% | +18.1% |
| CPU 1.6 times as fast | 25% | 11.26 | 11.01 | +2.3% | +0.1% | +2.4% |
| GPU twice as fast | 25% | 7.22 | 6.33 | +14.1% | +7.5% | +20.7% |
| CPU work never overlaps GPU work | 25% | 14.37 | 13.20 | +8.8% | +6.6% | +20.3% |
| CPU half as fast | 60% | 11.43 | 11.04 | +3.5% | +0.9% | +3.9% |
| GPU twice as fast | 60% | 5.87 | 5.54 | +6.0% | +1.1% | +6.5% |

Faster links gain less: at 25% on the GPU, +4.5% at 25 GB/s and +3.5% at 50 GB/s. Every row: `data/results-granite.txt`.

Share of needed experts guessed right: navigator 61.9%, same as last word 49.5%, always the popular ones 29.6%.

## What this does not prove

- **Granite is not Qwen4.** Qwen4 has 256 experts per layer and uses 8, so its choices may be easier or harder to guess. I gave each word Qwen4's 409 MB of experts, spread over Granite's choices.
- Assumed: 11 ms per word on the GPU, half of it in experts, and a CPU that works through experts at 60% of the measured RAM read speed. The table shows how much these matter.
- Measured on the laptop: link 14.36 GB/s, RAM read 70.9 GB/s, about 10 us to start a copy.
- The navigator's own running time and the extra RAM traffic of background copies are not counted. Both would lower the gain.
- Only 8 test chats, one random start, no error bars.

**Changed after a first run:** at first my timing let copies hide behind GPU work, and every gain was about 0. `docs/moe-cache.md` and the engine's own time model say the GPU waits for its copies, so I corrected that for all four versions.

## What to do on the PC

No custom engine is needed yet. When Qwen4 is tested, run llama.cpp's own tuner once. It measures the copy speed and the CPU speed, and records the expert choices as numbers, not text. This command has not been tried on a GPU. From the kit folder, with this folder's `moe-cache-tune.py` beside it:

```
python moe-cache-tune.py --out results/qwen4-cache --markdown -- <path to llama-server.exe> -m models/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf -ngl 99 -cmoe -c 8192
```

Then replay it here, after putting the measured speeds at the top of `nav.py`:

```
python nav.py results/qwen4-cache/run-A.trace,results/qwen4-cache/run-B.trace moe-cache-tune.py out.json
```

These traces hold no words, so the navigator guesses from expert choices alone. All runs use one prompt, so it is a check, not a final score.

**Go on** to an engine change only if the replay gives +10% or more at the medium or low dial. **Stop** if even the perfect guess stays under +10%.
If the "no guessing" version gets most of the gain, build only that: it is simpler and needs no trained model.

## Files

- `trace.cpp` records expert choices. `prompts.txt` holds the 32 prompts. `data/granite-4.0-h-tiny.routing.bin` is the recording.
- `nav.py` trains the navigator and runs the simulation (numpy only, about 3 minutes on 4 cores):
  `OMP_NUM_THREADS=1 python nav.py data/granite-4.0-h-tiny.routing.bin moe-cache-tune.py out.json 4`
- `moe-cache-tune.py` is llama.cpp's own script, unchanged (MIT, `LICENSE-llama.cpp`).

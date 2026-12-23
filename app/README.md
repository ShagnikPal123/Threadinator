# Threadinator

Runs AI models on your own PC. It finds the models you already have, says which ones fit, and chats with them. Nothing leaves the PC.

**Early.** The parts below work in our tests on Linux. The Windows version builds, but nobody has used it on a real Windows PC yet.

| Folder | What it is |
|---|---|
| `crates/thr-check` | First checks: what the PC has, which models are on it, which of them fit |
| `crates/thr-engine` | Starts one llama.cpp server per model and streams the answers. Can also start a small second one for search by meaning |
| `crates/thr-watch` | Sees when another program needs the PC, and says when the AI should make room |
| `crates/thr-app` | The window (Tauri 2): Chat, Models and This PC |

## Run on Windows

1. Get llama.cpp build b13598 for Windows and unpack it into one folder. For an NVIDIA card take both the [engine](https://github.com/ggml-org/llama.cpp/releases/download/b13598/llama-b13598-bin-win-cuda-13.5-x64.zip) (0.24 GB) and its [CUDA files](https://github.com/ggml-org/llama.cpp/releases/download/b13598/cudart-llama-bin-win-cuda-13.5-x64.zip) (0.43 GB).
2. Build the app with the commands below, then start `thr-app.exe` from `target\release`. There is no ready-made download yet. The program is not signed, so Windows may warn about it.
3. Paste the engine folder when it asks, pick a model, press Load.

`thr-check.exe --help` shows the same checks without a window. `thr-watch.exe 10` shows for 10 seconds how hard other programs work and how important each one looks.

## Build and test

    cargo test
    cargo build --release --workspace

The engine tests show as "ignored" there, because they need a real engine and small models:

    THR_ENGINE=folder THR_MODEL=file.gguf THR_SEARCH_MODEL=embeddinggemma.gguf cargo test -p thr-engine -- --include-ignored

## How it keeps to its limits

- The engine listens on 127.0.0.1 only, on a free port, with a new key at each start. The key is passed in the environment, not on the command line.
- The dial decides how much graphics memory stays free. The engine puts the rest of the model in RAM.
- The dial also limits RAM: a share of what is free right now, up to a fixed amount. What other programs use is never counted as free.
- If a model does not fit, the app first reads in smaller steps (saves about 0.4 GB) and then halves the chat length, down to 8,192 tokens. The label says so.
- Sizes come from llama.cpp, plus 0.15 GB that the engine needs for itself. Tested with real memory limits on Linux with four small models: exactly at the reported size, one wrote 0.6 instead of 12 tokens/s; with 0.12 GB more, all four ran at full speed.
- Unloading, closing the window or stopping a load ends the engine, so its memory comes back.
- Chats are kept in memory only and are gone when the window closes. The two folders and the programs you choose are saved in the app's settings file.
- Model names, file names and answers are always shown as plain text, never run as part of the page.

## Making room for other programs

Being a game is not a reason to unload the model. The app asks how hard a program works and how important it is, read from its maker's description, file name and folder.

| Priority | Light | Heavy, room for both | Heavy, memory short |
|---|---|---|---|
| High: rendering, video, 3D, CAD, recording, calls, training, games | Nothing | Keeps going, with a note | Unloads now. A reply gets 3 more seconds |
| Normal: everything else | Nothing | Keeps going, with a note | Unloads once the chat has rested for a minute |
| Low: updaters, launchers, sync, backup | Nothing | Keeps going, with a note | Keeps going, with a note |

- Heavy means 30% of the graphics chip or 40% of the processor for 5 seconds in a row. For high priority, holding 1.5 GB of graphics memory is enough.
- Short means under 1.1 GB of graphics memory or 2 GB of RAM is free, wherever the model sits.
- The model comes back after 30 quiet seconds, if it fits again. The chat stays in the window.
- "Always make room" and "Never" for one program, on the This PC page, beat all of this. So does loading a model yourself while the program runs.
- It reads names, folders, descriptions and loads. Never window titles, keys or the screen.

All limits are starting guesses, to be tuned on real use.

## Checked on 2026-12-23 (cloud machine, processor only)

- 38 tests pass on Linux, 5 of them for the engine part, with llama.cpp b13598 and SmolLM2 360M.
- Making room, rule: 20 made-up program lists written by a helper that had the rules but not the code. First run: 18 right, pass mark 18. The two misses (a Chinese meeting app, model training in Python) were then fixed.
- Making room, real window on Linux with Gemma 3 1B: a stand-in heavy program started during an answer and the engine was gone after 8.8 seconds (mark: 10). It came back 30.2 seconds after that program closed. The short memory was a made-up reading, because really filling it would have crashed the test machine.
- In the real window on Linux: choose the engine, load, chat, follow-up, stop, turn the dial, engine crash, close during an answer, close during a load. Models: Gemma 3 1B and Qwen3 0.6B, both Q4_K_M.
- As Windows programs under Wine: every test except the chat one passes. The engine's own web server does not answer under Wine, so that test needs a real PC. `windows-check.ps1` runs it. It expects `thr-check.exe`, `thr-watch.exe` and the engine test, renamed to `engine-test.exe`, beside it.

## Not there yet

- Any graphics card. The labels, the memory limit and the measured size have not been tried on one.
- Reading the load of other programs on a graphics card. The Windows code for it builds, but no test machine had a card.
- Drafter, several chats at once, saved chats and the coding agent. Until then, making room means unloading the whole model.
- Descriptions in other languages than English mostly count as normal priority.
- On Linux, a crash of the window (not a normal close) leaves the engine running. On Windows a job object should end it, but that is untested.
- Models with a sliding window can say "Not sure" until an engine folder is chosen.

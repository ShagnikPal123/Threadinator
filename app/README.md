# Threadinator

Runs AI models on your own PC. It finds the models you already have, says which ones fit, and chats with them. Nothing leaves the PC.

**Early.** The parts below work in our tests on Linux. The Windows version builds, but nobody has used it on a real Windows PC yet.

| Folder | What it is |
|---|---|
| `crates/thr-check` | First checks: what the PC has, which models are on it, which of them fit |
| `crates/thr-engine` | Starts one llama.cpp server per model and streams the answers |
| `crates/thr-app` | The window (Tauri 2): Chat, Models and This PC |

## Run on Windows

1. Get llama.cpp build b13598 for Windows and unpack it into one folder. For an NVIDIA card take both the [engine](https://github.com/ggml-org/llama.cpp/releases/download/b13598/llama-b13598-bin-win-cuda-13.5-x64.zip) (0.24 GB) and its [CUDA files](https://github.com/ggml-org/llama.cpp/releases/download/b13598/cudart-llama-bin-win-cuda-13.5-x64.zip) (0.43 GB).
2. Build the app with the commands below, then start `thr-app.exe` from `target\release`. There is no ready-made download yet. The program is not signed, so Windows may warn about it.
3. Paste the engine folder when it asks, pick a model, press Load.

`thr-check.exe --help` shows the same checks without a window.

## Build and test

    cargo test
    cargo build --release --workspace

The engine tests need a real engine and any small model:

    THR_ENGINE=folder THR_MODEL=file.gguf cargo test -p thr-engine

## How it keeps to its limits

- The engine listens on 127.0.0.1 only, on a free port, with a new key at each start. The key is passed in the environment, not on the command line.
- The dial decides how much graphics memory stays free. The engine puts the rest of the model in RAM.
- Unloading, closing the window or stopping a load ends the engine, so its memory comes back.
- Chats are kept in memory only and are gone when the window closes. The two folders you choose are saved in the app's settings file.
- Model names, file names and answers are always shown as plain text, never run as part of the page.

## Checked on 2026-12-23 (cloud machine, processor only)

- 22 tests pass on Linux, 5 of them for the engine part, with llama.cpp b13598 and SmolLM2 360M.
- In the real window on Linux: choose the engine, load, chat, follow-up, stop, turn the dial, engine crash, close during an answer, close during a load. Models: Gemma 3 1B and Qwen3 0.6B, both Q4_K_M.
- As Windows programs under Wine: every test except the chat one passes. The engine's own web server does not answer under Wine, so that test needs a real PC. `windows-check.ps1` runs it. It expects `thr-check.exe` and the engine test, renamed to `engine-test.exe`, beside it.

## Not there yet

- Any graphics card. The labels, the memory limit and the measured size have not been tried on one.
- Drafter, several chats at once, saved chats, coding agent, and backing off when another program needs the PC.
- On Linux, a crash of the window (not a normal close) leaves the engine running. On Windows a job object should end it, but that is untested.
- Models with a sliding window can say "Not sure" until an engine folder is chosen.

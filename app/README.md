# Threadinator (first piece)

Shows what this PC has, finds the AI models already on it, and says which ones fit. It only reads: nothing is loaded, moved, changed or sent anywhere.

| Crate | What it is |
|---|---|
| `crates/thr-check` | First checks, as a library and a command |
| `crates/thr-app` | The window (Tauri 2), with a Models page and a This PC page |

There is no chat yet.

## Run on Windows

Unpack `threadinator-windows.zip`, open a terminal in that folder, then:

    .\thr-check.exe
    .\thr-check.exe --dial medium D:\models
    .\thr-app.exe

Keep `WebView2Loader.dll` beside `thr-app.exe`. The programs are not signed, so Windows may warn about them.
For the engine's own sizes in place of our estimate, name the llama.cpp folder: `--engine C:\path\to\llama.cpp`, or set `THR_ENGINE` for the window.

## Build it yourself

    cargo test
    cargo build --release --workspace

## What was checked (2026-12-22, cloud machine without a graphics card)

- 16 tests pass on Linux. The same 16 pass as Windows programs under Wine, which is not real Windows.
- The window was opened on Linux: it found models, took an extra folder and changed the dial. The Windows window builds but has not been opened.
- Two real files were read: SmolLM2 360M and Gemma 3 1B, both Q4_K_M. llama.cpp build 12939 reserved this much chat memory (measured, CPU):

| Model, context | Our estimate | llama.cpp |
|---|---|---|
| SmolLM2, 8,192 | 320 MiB | 320 MiB |
| Gemma 3 1B, 32,768 | 13 to 832 MiB | 150 MiB |

## Not proven yet

- Graphics card reading (through the `sysinfo` crate), and any label on a real card. The phase 2 pass mark, 5 of 5 labels right, needs the PC.
- `--engine` on a build with graphics card support. Only the CPU build was tried.
- Models with a sliding window get a wide range, so they can say "Not sure". `--engine` narrows it.
- We set aside 0.5 GB for scratch work. Gemma 3 1B needed 0.58 GB, so labels very close to the limit can be wrong.
- The Jan and `%LOCALAPPDATA%\llama.cpp` folders are from memory. A moved LM Studio folder has to be added by hand.
- The window forgets the added folder when it closes.

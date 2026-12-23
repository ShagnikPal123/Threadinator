# Threadinator

A Rust app on llama.cpp that aims to run local AI models on less hardware. It measures your PC, tunes GPU and RAM use with one dial, and tests smaller model files for answer quality.

**Status: early research.** There is a first chat window, tested on Linux only, and no speed claim. Every number in this repo is labelled measured or predicted, and failed ideas are kept with their results.

## What works today

| Part | State |
|---|---|
| `app/` | Reads what a PC has, finds the AI models already on it, says which ones fit, chats with them through llama.cpp, and makes room when a heavy, important program needs the PC. Tested on Linux without a graphics card. Not confirmed on real Windows or any graphics card yet. |
| `bench/` | A test kit for Windows: PC check, writing speed, drafting settings and coding score. |
| `experiments/` | Small tests of single ideas. Each folder with a README has its result, limits and commands. |
| `design/spikes/` | A small throwaway test made while designing the app. |

## Try it

```
cd app
cargo test -p thr-check
cargo run --release -p thr-check
```

This check only reads. Nothing is loaded, moved, changed or sent anywhere. For the chat window, see [app/README.md](app/README.md). To test a model on Windows, see [bench/README.md](bench/README.md).

## Experiments

| Folder | Question |
|---|---|
| [shrink-small](experiments/shrink-small/README.md) | Can a file of the same size stay closer to the original model? |
| [navigator](experiments/navigator/README.md) | Does guessing the next experts beat llama.cpp's own cache? |
| [beyond-shrinking](experiments/beyond-shrinking/README.md) | Can a model skip work instead of storing less? |
| [combine](experiments/combine/README.md) | Blend several models, or pick one per job? |
| [memory](experiments/memory/README.md) | Find the right note, and keep secrets out of saved notes. |
| [long-chat](experiments/long-chat/README.md) | Keep long chats without replacing them with summaries. |
| [curious](experiments/curious/README.md) | Does exploring help a small model solve tasks? |
| [self-improve](experiments/self-improve/README.md) | Can a small model improve itself in a sandbox? |
| [voice-control](experiments/voice-control/README.md) | Tell a spoken order from a tangent, quickly. |
| [open-weights](experiments/open-weights/README.md) | What do released low-bit weights look like inside? |

Raw outputs, plans, model files and test sets are not included, so some READMEs name files that are kept outside this repo.

## Licence

Apache 2.0, see [LICENSE](LICENSE). `experiments/navigator/moe-cache-tune.py` is llama.cpp's own script under the MIT licence, in the same folder.

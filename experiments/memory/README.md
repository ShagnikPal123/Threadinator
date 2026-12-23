# Memory search and secret filter: first test

> **Correction, 2026-12-23: two of the three checks below do not pass.** Do not use this filter to decide what is safe to save.
> - **Secret filter: fails.** The 0 of 40 came from very short texts. The 6 hardest of those secrets were then each hidden in 4 notes of normal length (770 to 1,490 characters). With both checks on, 6 of 24 were saved whole and 8 of 24 in part.
> - **Search time at 1,950 files: fails.** Three repeats had a slowest search of 57 to 58 ms. The mark is under 50 ms.
> - **Right file in first place: holds.** The repeat also gave 18 of 20.
>
> The repeats used the same code, the same models and the same kind of cloud machine. The numbers further down are the first results, unchanged.

2026-12-22, cloud machine (4 CPU cores, no GPU). Every number is measured there, not on a home PC. All notes and secrets are made up.

| Check | Pass mark | First result, on text the program had never seen | Pass, after the repeats? |
|---|---|---|---|
| Right file in first place | 18 of 20 | 18 of 20 | yes, with nothing to spare |
| Search time | under 50 ms | 39 files: middle 12.6, slowest 21.0. 1,950 files: middle 28.5, slowest 48.7 | **no**, 57 to 58 ms at 1,950 files in three repeats |
| Planted secrets saved | 0 | newest version, set D: patterns alone 6 of 40, patterns plus a small local model **0 of 40** | **no**, it leaks in notes of normal length |

## How it was kept fair
- Set A (written first, used for tuning): 25 files, 20 questions, 31 secrets, 30 harmless lines.
- Sets B, C and D were each written by a helper that never saw the code. Each was run once on frozen code (`results/FROZEN.txt`) before anyone read it.
- 20 questions is a small test. 18 of 20 could easily be 16 or 20 with other questions.

## Search
SQLite word search plus a small model (EmbeddingGemma 300M, 334 MB, on the CPU through llama-server) that compares meaning.

| Way of searching | Set A, first place | Set B (unseen), first place | Set B, top 3 |
|---|---|---|---|
| Words only | 11 | 14 | 17 |
| **Words + 4 x meaning, EmbeddingGemma** (chosen before B) | 19 | **18** | 19 |
| Meaning only, EmbeddingGemma | 20 | 18 | 19 |
| Words + 4 x meaning, Qwen3-Embedding 0.6B | 18 | 15 | 19 |
| Words + 4 x meaning, bge-small | 16 | 14 | 18 |
| Words + 4 x meaning, word table (potion-base-8M, no model) | 16 | 13 | 15 |

Word search fails when the question uses other words than the note. The two misses on set B:
- "anything a friend cooking me dinner needs to leave out?" wanted profile.md, which came 6th.
- "at work can someone start a really huge job while lectures are still on" wanted projects/print-farm-queue.md, which came 3rd.

EmbeddingGemma used about 750 MB of RAM here and has Google's own Gemma licence. Read it before Threadinator goes public. The best Apache 2.0 option tried, Qwen3-Embedding, missed the mark (15).

## Secret filter
| Unseen set | Secrets that got past the patterns | Past patterns and model | Harmless lines the patterns changed | Changed by the model |
|---|---|---|---|---|
| B, filter version 1 | 3 of 40 | 0 | 4 of 40 | 2 of 40 |
| C, filter version 2 | 7 of 40 | 2 | 0 of 40 | 4 of 40 |
| **D, filter version 3 (the code here)** | 6 of 40 | **0** | 2 of 40 | 4 of 40 |

- Got past version 1: a password in a login file with no `=` sign, a list of backup codes, an unusual driving licence.
- Got past version 2: a UK, an Indian and a Brazilian ID number, a bike lock code, a German password sentence, an AWS key ID, a `redis-cli -a` password.
- Got past version 3, all caught by the model: a wifi and a Netflix password told in a sentence, a Spanish password sentence, a password on its own line, a UK ID number, a made-up IBAN with a wrong check digit.
- Got past both layers, on set C only: the AWS key ID and the `redis-cli` password.
- Version 3 fixes every leak from B and C, so it passes 111 of 111 on sets A, B and C, yet 6 of 40 still got past it on set D. Adding patterns does not close the gap. The second check closed it for these short texts, but not in notes of normal length.
- 0 of 40 did not mean never: see the correction at the top. Version 3 was left unchanged after set D.
- Cost of both checks: 6 of 40 harmless lines on set D were changed, such as `changeme`, a parcel number and a `user_id`. The app should let the owner undo a removal.
- Second check: Qwen3-4B Q4_K_M, about 4 s per note with 4 at once on this CPU. On its own on set A it missed 3 of 31, but different ones from the patterns, which is why two layers help. Its prompt was fixed before it saw B, C or D.
- Existing Rust scanner `secrets_scanner` 0.2.3: removed 14 of 40 on B, 14 on C and 12 on D. It is made for keys in code (12 of 14 on C), not for cards, IDs or sentences.
- Version 3 on 172 real project files (789 KB): one false alarm. An earlier version treated `muse-glimmer-1-5-30b...` as a GitLab key, so model names are now a standing check.

## What this does not show
- Nothing ran on Windows or on a home PC, and there is no folder watcher yet.
- The notes are invented and in English. Real notes will be messier.
- One clean set of 40 is not a promise. The app needs both layers, a list of what was removed with undo, and "forget this chat".

## Run it
```
cd thr-mem-proto && cargo build --release
./target/release/thr-mem-proto test ../set-a                       # words only, plus the filter
./target/release/thr-mem-proto clean < note.txt
llama-server -m embeddinggemma-300M-Q8_0.gguf --embedding --pooling mean -b 2048 -ub 2048 --host 127.0.0.1 --port 9942
./target/release/thr-mem-proto test ../set-b-blind 127.0.0.1:9942,gemma
./target/release/thr-mem-proto speed ../set-b-blind 127.0.0.1:9942,gemma
```
`model_check.py` is the second check. llama.cpp build b13598. Raw output, the frozen file hashes and the older filters are in `results/`. To rerun an older filter, copy `results/filter-v1.rs` or `filter-v2.rs` over `src/filter.rs`.

Models: [EmbeddingGemma](https://huggingface.co/ggml-org/embeddinggemma-300M-GGUF), [Qwen3-Embedding](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B-GGUF), [bge-small](https://huggingface.co/CompendiumLabs/bge-small-en-v1.5-gguf), [potion-base-8M](https://huggingface.co/minishlab/potion-base-8M), [Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B-GGUF). All fetched 2026-12-22.

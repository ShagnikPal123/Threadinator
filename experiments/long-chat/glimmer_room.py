"""PREDICTED, not measured: how long a chat fits beside Glimmer on a 16 GB card.
Facts used: 9.94 GB model on the GPU, 1.65 GB drafter. 52 KiB of chat memory per token until the 2,048-token
windows are full, then 13 KiB, at 16 bits (sebastianraschka.com/llm-architecture-gallery/models/muse-glimmer-1-5-30b.md)."""
def kv_gb(n): return (min(n, 2048) * 52 + max(0, n - 2048) * 13) * 1024 / 1e9
CARD = {"laptop RTX 5080, measured free": 14642 * 2**20 / 1e9}
for n in (32768, 65536, 100000, 131072, 200000, 262144): print(f"{n:7d} tokens: chat {kv_gb(n):4.2f} GB, with model + drafter {9.94 + 1.65 + kv_gb(n):5.2f} GB, 8-bit chat memory {9.94 + 1.65 + kv_gb(n) / 2:5.2f} GB")
for k, v in CARD.items():
    for work in (1.0, 1.5): print(k, f"{v:.2f} GB, keeping {work} GB for the engine: room for about", int((v - 9.94 - 1.65 - work) * 1e9 / 1024 / 13 - 2048 * 3), "tokens")

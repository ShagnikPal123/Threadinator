"""Predictions only: what the ideas could give Glimmer 1.5 30B on a card with 896 GB/s memory. Sources of the inputs are in the report."""
W, H, F, L = 6656, 32 * 128, 19968, 52; kv = 2 * 128                    # width, query width, feed-forward width, layers (arXiv 2610.24628, first Muse Glimmer 30B)
q, k, v, o, ff = W * H, W * kv, W * kv, H * W, 3 * W * F; lay = q + k + v + o + ff
print(f"one layer: {lay/1e6:.0f}M numbers, feed-forward {ff/lay:.1%}, attention {1-ff/lay:.1%}, the 'who looks at whom' part (query+key) {(q+k)/lay:.1%}")
print(f"-> replacing EVERY attention pattern by free code: at most {1/(1-(q+k)/lay):.2f}x")
B = 896                                                                   # 912 for the RTX 3080 Ti row, which gives 41%
for name, gb, ms in [("llama.cpp, IQ3_XXS, no drafter, 38 tok/s reported", 9.94, 1000 / 38), ("Basalt, 3.09-bit pack, no drafter, 60 tok/s reported", 11.24, 1000 / 60)]:
    fl = gb / B * 1000; print(f"{name}: memory floor {fl:.1f} ms, takes {ms:.1f} ms = {fl/ms:.0%} of the limit; at 62% (Cohere) {620/fl:.0f}, at 78% (Hazy) {780/fl:.0f} tok/s")
pk = 11.24 - .76; print(f"Basalt without the word table (0.76 GB, estimated): {pk/B*1000/16.7:.0%} of the limit with no drafter; with the 1.65 GB drafter, 25 ms a pass: {(pk+1.65)/B*1000/25:.0%}")
print("skip 25% of reading, no drafter, IQ3_XXS, everything else equal: at most", f"{1/.75:.2f}x; the drafter gives 2x to 3x for the same pass")

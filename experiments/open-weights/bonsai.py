"""How was the 5.93 GB Bonsai made? Compare its -1/0/+1 values with Qwen3.8-27B, and version 2 with version 2.5."""
from hub import *; from ternary import *
import json
F = Safe("Qwen/Qwen3.8-27B")
B25 = Gguf("prism-ml/Ternary-Bonsai-2.5-27B-GGUF", "Ternary-Bonsai-2.5-27B-Q2_0.gguf")
B2 = Gguf("prism-ml/Ternary-Bonsai-2-27B-gguf", "Ternary-Bonsai-2-27B-Q2_0.gguf")
W = list(B25.kv["prism.hadamard.sign_widths"]); V = B25.kv["prism.hadamard.sign_values"]; S = {}; o = 0
for w in W: S[int(w)] = V[o:o + w].astype("f4"); o += w
assert np.array_equal(V, B2.kv["prism.hadamard.sign_values"])
P = [("ffn_down", "mlp.down_proj"), ("ffn_up", "mlp.up_proj"), ("ffn_gate", "mlp.gate_proj"), ("attn_q", "self_attn.q_proj"), ("attn_output", "self_attn.o_proj")]
R = 256; out = []
for L in (3, 11, 23, 31, 43, 55, 63):
    for g, h in P:
        w = F.rows(f"model.language_model.layers.{L}.{h}.weight", 512, 512 + R).astype("f4"); n = w.shape[1]
        rot = rotate(w, S[n]); q, qd = tern(rot); a = {}
        a["plain_error_unrotated"] = relerr(w, val(*tern(w))); a["plain_error_rotated"] = relerr(rot, val(q, qd))
        ts = {}
        for tag, G in (("2", B2), ("2.5", B25)):
            t, d = G.q2_0(f"blk.{L}.{g}.weight", 512, 512 + R); assert t.max() <= 1
            assert np.allclose(d[:, ::2], d[:, 1::2])               # one scale per 128
            v = val(t, d[:, ::2]); ts[tag] = t
            a[f"same_trit_{tag}"] = float((t == q).mean()); a[f"cos_{tag}"] = cos(v, rot); a[f"zeros_{tag}"] = float((t == 0).mean())
            a[f"flipped_{tag}"] = float((t * q == -1).mean()); a[f"error_{tag}"] = relerr(rot, v)
        a["cos_plain"] = cos(val(q, qd), rot); a["zeros_plain"] = float((q == 0).mean())
        a["changed_2_to_2.5"] = float((ts["2"] != ts["2.5"]).mean()); a["flipped_2_to_2.5"] = float((ts["2"] * ts["2.5"] == -1).mean())
        out.append(dict(layer=L, part=g, **{k: round(x, 4) for k, x in a.items()})); print(json.dumps(out[-1]), flush=True)
json.dump(out, open("results-bonsai.json", "w"), indent=0)
print({k: round(float(np.mean([r[k] for r in out])), 4) for k in out[0] if k not in ("layer", "part")}); print(BYTES[0] / 1e6, "MB")

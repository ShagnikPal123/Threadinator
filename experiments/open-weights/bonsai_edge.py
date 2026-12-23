"""Which numbers did Bonsai's training change? Compare with the simplest rule: zero the 42 smallest of every 128."""
from hub import *; from ternary import *
import json
F = Safe("Qwen/Qwen3.8-27B")
B25 = Gguf("prism-ml/Ternary-Bonsai-2.5-27B-GGUF", "Ternary-Bonsai-2.5-27B-Q2_0.gguf"); B2 = Gguf("prism-ml/Ternary-Bonsai-2-27B-gguf", "Ternary-Bonsai-2-27B-Q2_0.gguf")
W = B25.kv["prism.hadamard.sign_widths"]; V = B25.kv["prism.hadamard.sign_values"]; S = {}; o = 0
for w in W: S[int(w)] = V[o:o + w].astype("f4"); o += w
P = [("ffn_down", "mlp.down_proj"), ("ffn_up", "mlp.up_proj"), ("ffn_gate", "mlp.gate_proj"), ("attn_q", "self_attn.q_proj"), ("attn_output", "self_attn.o_proj")]
acc = {}; R = 256; chg = {t: np.zeros(128) for t in ("2", "2.5", "step")}; tot = 0; zh = {}
def add(k, v): acc.setdefault(k, []).append(float(v))
for L in (3, 11, 23, 31, 43, 55, 63):
    for g, h in P:
        w = F.rows(f"model.language_model.layers.{L}.{h}.weight", 512, 512 + R).astype("f4"); rot = rotate(w, S[w.shape[1]])
        x = rot.reshape(-1, 128); o = np.argsort(np.abs(x), 1); rank = np.empty_like(o); np.put_along_axis(rank, o, np.broadcast_to(np.arange(128), o.shape), 1)
        base = np.where(rank >= 42, np.sign(x), 0).astype("i1"); s0 = (x * base).sum(1) / 86; add("simple_error", ((x - base * s0[:, None]) ** 2).sum() / (x ** 2).sum()); T = {}
        for tag, G in (("2", B2), ("2.5", B25)):
            t, d = G.q2_0(f"blk.{L}.{g}.weight", 512, 512 + R); t = t.reshape(-1, 128); d = d[:, ::2].reshape(-1); T[tag] = t
            add(f"differs_from_simple_{tag}", (t != base).mean()); chg[tag] += np.bincount(rank[t != base], minlength=128)
            z = (t == 0).sum(1); zh[tag] = zh.get(tag, 0) + np.bincount(z, minlength=129)
            ls = (x * t).sum(1) / np.maximum((t != 0).sum(1), 1); add(f"scale_vs_best_{tag}", np.median(d / ls)); add(f"scale_vs_best_spread_{tag}", np.std(d / ls))
        c = T["2"] != T["2.5"]; chg["step"] += np.bincount(rank[c], minlength=128); tot += len(x)
res = {k: round(float(np.mean(v)), 4) for k, v in acc.items()}
for t in chg: p = chg[t] / tot; res[f"changed_share_by_size_rank_{t}"] = [round(float(p[i:i + 8].mean()), 4) for i in range(0, 128, 8)]
for t in zh: h = zh[t]; res[f"zeros_per_128_{t}"] = {int(i): round(float(h[i] / h.sum()), 3) for i in np.argsort(-h)[:5]}
json.dump(res, open("results-bonsai-edge.json", "w"), indent=1); print(json.dumps(res, indent=1))

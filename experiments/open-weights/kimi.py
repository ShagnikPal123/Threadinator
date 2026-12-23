"""Kimi K3 against K3.1 Pro: how many of the stored 4-bit numbers changed, and is there unused room in the format?"""
from hub import *
import json
from concurrent.futures import ThreadPoolExecutor
A, B = Safe("moonshotai/Kimi-K3"), Safe("moonshotai/Kimi-K3.1-Pro")
rng = np.random.default_rng(0); M = np.array([0, .5, 1, 1.5, 2, 3, 4, 6] + [-0., -.5, -1, -1.5, -2, -3, -4, -6], "f4")
def nib(x): return np.stack([x & 15, x >> 4], -1).reshape(x.shape[0], -1)
layers = [2, 12, 24, 40, 56, 72, 84, 92]; jobs = [(L, int(e), p) for L in layers for e in rng.choice(896, 6, False) for p in ("w1", "w2", "w3")]
def one(j):
    L, e, p = j; n = f"language_model.model.layers.{L}.block_sparse_moe.experts.{e}.{p}."
    a, b = nib(A.rows(n + "weight_packed", 0, 512)), nib(B.rows(n + "weight_packed", 0, 512))
    sa, sb = A.rows(n + "weight_scale", 0, 512).astype("i2"), B.rows(n + "weight_scale", 0, 512).astype("i2")
    va = M[a] * np.repeat(np.exp2(sa.astype("f4") - 127), 32, 1); vb = M[b] * np.repeat(np.exp2(sb.astype("f4") - 127), 32, 1)
    return dict(layer=L, expert=e, part=p, value_changed=float((va != vb).mean()), scale_changed=float((sa != sb).mean()),
        flipped=float((va * vb < 0).mean()), rel=float(((va - vb) ** 2).sum() / (va ** 2).sum()), cos=float((va * vb).sum() / np.sqrt((va ** 2).sum() * (vb ** 2).sum())),
        hist=np.bincount(b.ravel(), minlength=16).tolist(), shist=np.bincount(sb.ravel(), minlength=256).tolist())
for r in (A, B):
    for L in layers: r.head(r.map[f"language_model.model.layers.{L}.block_sparse_moe.experts.0.w1.weight_packed"])
with ThreadPoolExecutor(6) as ex: out = list(ex.map(one, jobs))
def ent(h): p = np.array(h, float); p = p[p > 0] / p.sum(); return float(-(p * np.log2(p)).sum())
H = np.sum([o["hist"] for o in out], 0); SH = np.sum([o["shist"] for o in out], 0)
res = {k: round(float(np.mean([o[k] for o in out])), 5) for k in ("value_changed", "scale_changed", "flipped", "rel", "cos")}
res["by_layer_value_changed"] = {L: round(float(np.mean([o["value_changed"] for o in out if o["layer"] == L])), 4) for L in layers}
res["entropy_bits_of_4"] = round(ent(H), 3); res["scale_entropy_bits_of_8"] = round(ent(SH), 3); res["value_share"] = (H / H.sum()).round(4).tolist()
res["stored_bits"] = 4.25; res["bits_if_packed_perfectly"] = round(ent(H) + ent(SH) / 32, 3); res["numbers_compared"] = int(H.sum())
# parts kept in 16 bit, and how evenly experts are used
oth = {}
for L in (12, 40, 84):
    for n in ("block_sparse_moe.shared_experts.up_proj.weight", "block_sparse_moe.gate.weight", "self_attn.o_proj.weight", "block_sparse_moe.gate.e_score_correction_bias"):
        k = f"language_model.model.layers.{L}.{n}"; a, b = A.rows(k, 0, 896).astype("f4"), B.rows(k, 0, 896).astype("f4")
        oth.setdefault(n, []).append([round(float(((a - b) ** 2).sum() / (a ** 2).sum()), 5), round(float((a != b).mean()), 3)])
res["16bit_parts_relative_change_and_share_changed"] = oth
json.dump(res, open("results-kimi.json", "w"), indent=1); print(json.dumps(res, indent=1)); print(BYTES[0] / 1e6, "MB")

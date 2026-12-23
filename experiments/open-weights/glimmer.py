"""Meta trained its own 4-bit Glimmer 1.5. How far is it from simply rounding the original? And would ternary fit Glimmer as well as Qwen3.8?"""
from hub import *; from ternary import *
import json, sys
from concurrent.futures import ThreadPoolExecutor
F, I = Safe("meta-models/Muse-Glimmer-1.5-30B"), Safe("meta-models/Muse-Glimmer-1.5-30B-INT4")
def nib(x): return np.stack([x & 15, x >> 4], -1).reshape(x.shape[0], -1)
def one(j):
    L, p = j; n = f"model.language_model.layers.{L}.{p}."; R = 256
    w = F.rows(n + "weight", 512, 512 + R).astype("f4"); q = nib(I.rows(n + "weight_packed", 512, 512 + R)).astype("f4")
    s = I.rows(n + "weight_scale", 512, 512 + R).astype("f4"); z = I.rows(n + "weight_offset", 512, 512 + R).astype("f4")
    x = w.reshape(R, -1, 256); Q = q.reshape(R, -1, 256)
    v = s[..., None] * (Q + z[..., None])                                     # layout from Meta's packed_quant_config.json
    pos = x / s[..., None] - z[..., None]; near = np.clip(np.round(pos), 0, 15); pl = s[..., None] * (near + z[..., None])
    lo, hi = x.min(-1, keepdims=True), x.max(-1, keepdims=True); st = (hi - lo) / 15; own = np.round((x - lo) / st) * st + lo
    c = w.shape[1]; pad = c - c % 512; r = w[:, :pad]; sg = np.random.default_rng(0).choice([-1, 1], pad).astype("f4")
    dif = np.abs(near - Q); frac = np.abs(pos - near)   # 0.5 = right on the border
    return dict(layer=L, part=p, meta_error=relerr(x, v), nearest_error_same_grid=relerr(x, pl), minmax_error=relerr(x, own), code_changed=float((dif > 0).mean()), changed_by_1=float((dif == 1).mean()),
        border_when_changed=float(frac[dif > 0].mean()), border_all=float(frac.mean()), tern_plain=relerr(r, val(*tern(r))), tern_rotated=relerr(rotate(r, sg, 512), val(*tern(rotate(r, sg, 512)))))
jobs = [(L, p) for L in (3, 11, 25, 39, 51) for p in ("mlp.down_proj", "mlp.up_proj", "mlp.gate_proj", "self_attn.q_proj", "self_attn.o_proj")]
with ThreadPoolExecutor(3) as ex: out = list(ex.map(one, jobs))
res = {k: round(float(np.mean([o[k] for o in out])), 4) for k in out[0] if k not in ("layer", "part")}
res["tern_plain_max"] = max(round(o["tern_plain"], 4) for o in out); res["code_changed_range"] = [round(min(o["code_changed"] for o in out), 3), round(max(o["code_changed"] for o in out), 3)]
json.dump(dict(mean=res, rows=out), open("results-glimmer.json", "w"), indent=0); print(json.dumps(res, indent=1)); print(BYTES[0] / 1e6, "MB")

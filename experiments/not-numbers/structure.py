"""How much of a model's stored numbers could a rule replace? usage: python structure.py model-bf16.gguf [out.json]
For each weight table: how many bits per number could a simple rule save, at the same rounding error?
A rule that explains a share p of the numbers' energy saves -0.5*log2(1-p) bits. To save 1 bit it must explain 75%.
"control" is the same table with its numbers shuffled: whatever it scores is a flaw of the test, not structure.
"""
import json, struct, sys
import numpy as np

SC = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}


def tables(path):
    f = open(path, "rb"); take = lambda c: struct.unpack("<" + c, f.read(struct.calcsize("<" + c)))
    text = lambda: f.read(take("Q")[0]).decode("utf-8", "replace")
    def value(t):
        if t == 8: return text()
        if t == 9:
            et, n = take("IQ"); return [value(et) for _ in range(n)]
        return take(SC[t])[0]
    assert f.read(4) == b"GGUF"; take("I"); nt, nk = take("QQ"); kv = {}
    for _ in range(nk): k = text(); kv[k] = value(take("I")[0])
    info = []
    for _ in range(nt): name = text(); d = take(f"{take('I')[0]}Q"); info.append((name, d, *take("IQ")))
    al = kv.get("general.alignment", 32); base = (f.tell() + al - 1) // al * al; raw = np.memmap(path, np.uint8, "r")
    def get(name):
        _, d, t, off = next(i for i in info if i[0] == name); assert t == 30, "needs a BF16 file"
        x = np.frombuffer(raw[base + off:base + off + 2 * int(np.prod(d))].tobytes(), "<u2").astype("<u4") << 16
        return x.view("<f4").reshape(d[::-1]).astype(np.float32)
    return get, sum(".ffn_up.weight" in i[0] for i in info)


def saved(p): return -.5 * np.log2(max(1 - p, 1e-9))


def scales(W):
    """a scale per row and per column (files already store scales per small block)"""
    r, c = (W ** 2).mean(1), (W ** 2).mean(0); m = r.mean()
    return .5 * (np.log2(m) - np.log2(r + 1e-20).mean() - np.log2(c + 1e-20).mean() + np.log2(m)), W / np.sqrt(np.outer(r, c) / m + 1e-20)


def shape(N):
    """packing: common values get short codes, against a bell curve"""
    x = N.ravel() / N.std(); h, e = np.histogram(x, 400, (-8, 8), density=True); w = e[1] - e[0]; q = h[h > 0]
    return .5 * np.log2(2 * np.pi * np.e) + float((q * np.log2(q)).sum() * w)


def smooth(N, bands=32):
    """a smooth formula of position: energy per frequency band"""
    P = np.abs(np.fft.rfft2(N)) ** 2; P = P[:P.shape[0] // bands * bands, :(P.shape[1] - 1) // bands * bands]
    b = P.reshape(bands, P.shape[0] // bands, bands, -1).mean((1, 3)); return .5 * float(np.log2(b.mean()) - np.log2(b).mean())


def product(N, bits=2.5, factor_bits=5):
    """number = hidden value of its row x hidden value of its column (low rank), and the rest stored. The factors cost bytes too"""
    m, n = N.shape; s = np.linalg.eigvalsh(N @ N.T if m < n else N.T @ N)[::-1]; left = 1 - np.cumsum(s) / s.sum(); r = np.arange(1, len(s) + 1)
    gain = -.5 * np.log2(np.maximum(left, 1e-9)) - r * (m + n) * factor_bits / (m * n); ok = r * (m + n) * factor_bits < bits * m * n
    i = int(np.where(ok, gain, -1).argmax()); return max(0., float(gain[i])), int(r[i]), float(1 - left[min(len(s) // 20, len(s) - 1)])


def neighbour(A, B, same):
    """each neuron = a scaled copy of the most similar one elsewhere"""
    a, b = (x / np.linalg.norm(x, axis=1, keepdims=True) for x in (A, B)); C = np.abs(a @ b.T)
    if same: np.fill_diagonal(C, 0)
    p = float((C.max(1) ** 2).mean()); return saved(p) - np.log2(len(B)) / A.shape[1], p


if __name__ == "__main__":
    get, L = tables(sys.argv[1]); g = np.random.default_rng(0); rows = []
    mix = lambda W: g.permutation(W.ravel()).reshape(W.shape)
    neuron = lambda i: np.hstack([get(f"blk.{i}.ffn_gate.weight"), get(f"blk.{i}.ffn_up.weight"), get(f"blk.{i}.ffn_down.weight").T])
    for i in sorted({1, L // 4, L // 2, 3 * L // 4, L - 2}):
        for part in ("attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down"):
            W = get(f"blk.{i}.{part}.weight"); P = get(f"blk.{i-1}.{part}.weight"); s, N = scales(W); R = mix(N)
            pr, rank, top = product(N); cr = product(R); c = float(np.corrcoef(W.ravel(), P.ravel())[0, 1])
            rows.append(dict(layer=i, part=part, scales=float(s), shape=shape(N), smooth=smooth(N), smooth_control=smooth(R), product=pr, rank=rank, product_control=cr[0],
                             top5pct=top, top5pct_control=cr[2], copy_previous_layer=saved(c * c)))
        A, B = neuron(i), neuron(i - 1); (x, p), (y, q), (z, k) = neighbour(A, B, 0), neighbour(A, A, 1), neighbour(mix(A), mix(B), 0)
        rows.append(dict(layer=i, part="neurons", like_previous_layer=max(0., x), explained=p, like_same_layer=max(0., y), explained_same=q, explained_control=k)); print("layer", i, flush=True)
    T = [r for r in rows if r["part"] != "neurons"]; mean = lambda k, R=T: float(np.mean([r[k] for r in R])); Z = [r for r in rows if r["part"] == "neurons"]
    print("\nBits saved per number, average of", len(T), "tables")
    for k in ("scales", "shape", "smooth", "smooth_control", "product", "product_control", "copy_previous_layer"): print(f"  {k:22} {mean(k):.3f}   largest {max(r[k] for r in T):.3f}")
    for k in ("like_previous_layer", "like_same_layer"): print(f"  {k:22} {mean(k, Z):.3f}   largest {max(r[k] for r in Z):.3f}")
    print("  energy explained by the most similar neuron:", {k: round(mean(k, Z), 4) for k in ("explained", "explained_same", "explained_control")})
    print("  energy in the top 5% of directions:", round(mean("top5pct"), 3), "shuffled:", round(mean("top5pct_control"), 3))
    for part in dict.fromkeys(r["part"] for r in T): print(" ", part, {k: round(mean(k, [r for r in T if r["part"] == part]), 3) for k in ("scales", "shape", "product", "top5pct")})
    if len(sys.argv) > 2: json.dump(rows, open(sys.argv[2], "w"), indent=1)

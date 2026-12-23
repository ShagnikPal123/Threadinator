"""Rotation and best ternary rounding (values -1, 0, +1 with one scale per 128 numbers)."""
import numpy as np
def fwht(x):
    """Walsh-Hadamard on the last axis (power of 2), normalised"""
    n = x.shape[-1]; x = x.copy(); h = 1
    while h < n:
        y = x.reshape(x.shape[:-1] + (n // (2 * h), 2, h)); a = y[..., 0, :] + y[..., 1, :]; b = y[..., 0, :] - y[..., 1, :]
        x = np.stack([a, b], -2).reshape(x.shape); h *= 2
    return x / np.sqrt(n).astype("f4")
def rotate(w, sign=None, block=1024):
    r, c = w.shape; w = w if sign is None else w * sign
    return fwht(w.reshape(r, c // block, block)).reshape(r, c)
def tern(w, g=128):
    """exact least-squares ternary per group: keep the k largest, k chosen to maximise (sum)^2/k"""
    r, c = w.shape; x = w.reshape(-1, g); a = np.abs(x); o = np.argsort(-a, 1); s = np.cumsum(np.take_along_axis(a, o, 1), 1)
    k = np.argmax(s * s / np.arange(1, g + 1, dtype="f4"), 1); d = s[np.arange(len(k)), k] / (k + 1)
    rank = np.empty_like(o); np.put_along_axis(rank, o, np.broadcast_to(np.arange(g), o.shape), 1)
    t = np.where(rank <= k[:, None], np.sign(x), 0).astype("i1")
    return t.reshape(r, c), np.repeat(d, 1).reshape(r, c // g).astype("f4")
def val(t, d, g=128): return (t.reshape(t.shape[0], -1, g) * d[:, :, None]).reshape(t.shape)
def relerr(w, q): return float(((w - q) ** 2).sum() / (w ** 2).sum())
def cos(a, b): return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))
if __name__ == "__main__":
    rng = np.random.default_rng(0); w = rng.standard_normal((64, 2048)).astype("f4")
    assert np.allclose(rotate(rotate(w)), w, atol=1e-4)            # its own inverse
    assert np.isclose((rotate(w) ** 2).sum(), (w ** 2).sum(), rtol=1e-4)
    t, d = tern(w); print("gaussian ternary error", relerr(w, val(t, d)), "(theory about 0.19)")

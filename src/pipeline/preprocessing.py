"""5. Trim only the edges and keep their offsets for transcript alignment."""
import numpy as np

from .quality import rms


def trim_edges(x, threshold=0.001):
    active = np.flatnonzero(np.abs(x) > threshold)
    if not active.size:
        return x[:0].copy(), 0, 0
    first, stop = int(active[0]), int(active[-1]) + 1
    return x[first:stop].copy(), first, stop


def normalize(x, mode="peak", target=0.95):
    if mode not in ("peak", "rms") or not 0 < target <= 1:
        raise ValueError("Invalid normalization policy")
    y = x.astype(np.float64)
    if not np.isfinite(y).all():
        raise ValueError("Nonfinite samples")
    peak = np.abs(y).max(initial=0)
    if peak:
        level = peak if mode == "peak" else rms(y)
        # RMS targets are best effort. Do not clip a high peak to reach one.
        y *= min(target / level, 1 / peak)
    return y.astype(np.float32)

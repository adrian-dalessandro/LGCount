"""The density target encoding, and its inverse.

The counter predicts a map in [-1, 1]. `decode` turns that back into a
density whose sum is the object count. The log transform is the deployed
setting; `peak` and `eps` are the values the released checkpoint was trained
with and changing either silently rescales every count.
"""
from __future__ import annotations

import numpy as np

PEAK = 0.2
EPS = 1e-6


def decode(t: np.ndarray, peak: float = PEAK, eps: float = EPS) -> np.ndarray:
    """Model output in [-1, 1] -> density. `density.sum()` is the count."""
    x = np.clip((np.asarray(t, dtype=np.float64) + 1.0) / 2.0, 0.0, 1.0)
    return (np.expm1(x * np.log1p(peak / eps)) * eps).astype(np.float32)


def encode(d: np.ndarray, peak: float = PEAK, eps: float = EPS) -> np.ndarray:
    """Density -> [-1, 1]. Provided for round-trip tests, not needed to infer."""
    x = np.clip(np.log1p(np.asarray(d) / eps) / np.log1p(peak / eps), 0.0, 1.0)
    return (x * 2.0 - 1.0).astype(np.float32)

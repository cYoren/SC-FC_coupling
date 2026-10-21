"""Geometry helpers on canonical node order."""
from __future__ import annotations

import numpy as np


def euclidean(centroids: np.ndarray) -> np.ndarray:
    """N x N Euclidean distance (mm) between centroids; exact zero diagonal, symmetric."""
    c = np.asarray(centroids, dtype=float)
    if c.ndim != 2 or c.shape[1] != 3:
        raise ValueError("centroids must be N x 3")
    d = np.sqrt(((c[:, None, :] - c[None, :, :]) ** 2).sum(-1))
    d = (d + d.T) / 2
    np.fill_diagonal(d, 0.0)
    return d


def hemi_pair(hemi) -> np.ndarray:
    """N x N int: 0 for within-hemisphere pairs (incl. diagonal), 1 for between."""
    h = np.asarray(hemi).astype(str)
    if not set(np.unique(h)) <= {"L", "R"}:
        raise ValueError("hemi must contain only 'L'/'R'")
    return (h[:, None] != h[None, :]).astype(int)


def upper_tri_values(m: np.ndarray, k: int = 1) -> np.ndarray:
    iu = np.triu_indices(m.shape[0], k)
    return m[iu]

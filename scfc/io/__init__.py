"""Data I/O for scfc v0.2 (DATA track).

All loaders return :class:`Connectome` objects in canonical node order
(Schaefer-2018 7-network label order, cortex only; see :mod:`scfc.atlas`).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Connectome:
    dataset: str
    subject: str
    atlas: str
    sc: np.ndarray                 # N x N float64, symmetric, zero diagonal, raw weights (no log)
    fc: np.ndarray                 # N x N Pearson r, symmetric, diagonal 1
    length: np.ndarray | None      # tractography mean streamline length (mm); NaN where sc == 0 and on diagonal
    gd: np.ndarray | None          # geodesic distance (mm); NaN where unavailable (between hemispheres, diagonal set 0)
    labels: list
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        validate(self)

    @property
    def n(self) -> int:
        return self.sc.shape[0]


def validate(c: "Connectome", atol: float = 1e-10) -> None:
    n = len(c.labels)
    for name in ("sc", "fc"):
        m = getattr(c, name)
        if m.shape != (n, n):
            raise ValueError(f"{name} shape {m.shape} != ({n},{n})")
        if m.dtype != np.float64:
            raise ValueError(f"{name} must be float64")
        if not np.allclose(m, m.T, atol=atol, equal_nan=True):
            raise ValueError(f"{name} not symmetric")
    if np.any(np.diag(c.sc) != 0):
        raise ValueError("sc diagonal must be zero")
    if np.any(c.sc < 0) or not np.isfinite(c.sc).all():
        raise ValueError("sc must be finite and non-negative")
    if not np.allclose(np.diag(c.fc), 1.0, atol=1e-6):
        raise ValueError("fc diagonal must be 1")
    if not np.isfinite(c.fc).all() or np.abs(c.fc).max() > 1 + 1e-6:
        raise ValueError("fc must be finite Pearson r")
    for name in ("length", "gd"):
        m = getattr(c, name)
        if m is not None:
            if m.shape != (n, n):
                raise ValueError(f"{name} shape {m.shape} != ({n},{n})")
            if not np.allclose(m, m.T, atol=atol, equal_nan=True):
                raise ValueError(f"{name} not symmetric")

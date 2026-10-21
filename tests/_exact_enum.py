"""Helpers for exact enumeration of admissible rewired graphs (tiny problems only)."""
import itertools
import numpy as np
from scfc import nulls as Nl


def setup(seed=5, N=8, M=8, nb=2):
    rng = np.random.default_rng(seed)
    xyz = rng.normal(0, 20, (N, 3))
    D = np.sqrt(((xyz[:, None] - xyz[None]) ** 2).sum(-1))
    iu = np.triu_indices(N, 1)
    sel = rng.choice(len(iu[0]), M, replace=False)
    A = np.zeros((N, N))
    A[iu[0][sel], iu[1][sel]] = np.arange(1, M + 1)
    A = A + A.T
    cls, _ = Nl.length_classes(D, D[iu][sel], nb, clip_range=True)
    return D, A, iu, cls


def enumerate_admissible(A, iu, cls):
    """All edge sets with the same degree sequence and the same per-length-class edge counts."""
    N = A.shape[0]
    m0 = A[iu] > 0
    deg0 = (A > 0).sum(1)
    c = cls[iu]
    cnt0 = np.bincount(c[m0], minlength=c.max() + 1)
    out = []
    for comb in itertools.combinations(np.flatnonzero(c >= 0), int(m0.sum())):
        comb = np.array(comb)
        if not np.array_equal(np.bincount(c[comb], minlength=cnt0.size), cnt0):
            continue
        d = np.bincount(iu[0][comb], minlength=N) + np.bincount(iu[1][comb], minlength=N)
        if np.array_equal(d, deg0):
            out.append(comb)
    return out

"""scfc.nulls_wperm — length-binned weight-permutation nulls for dense weighted SC (benchmark v1).

Motivation: at SC densities of ~0.8–0.98 (MICA-MICs SIFT2, Domhof counts) a degree- and length-preserving
*binary* rewiring has almost no admissible swaps, so its null distribution collapses onto the observed SC.  In a
dense weighted SC the information is in the weights.  This null keeps the binary graph fixed and permutes the
SC weights among edges that lie in the same (hemisphere-pair stratum × edge-length quantile bin) group.

Exactly preserved (tested): the binary graph (hence degrees), symmetry, zero diagonal, and the weight multiset of
every (stratum, bin) group, hence the whole weight multiset and the binned weight–length relation.
Destroyed: any association between a weight and its specific node pair beyond the group (node fitness /
strength structure, homophily, any SC→FC-relevant arrangement).

``strength_preserving=True`` additionally runs within-group weight *swaps* (which keep every group multiset)
that are accepted only when they reduce Σ_i (s_i − s_i^obs)² (greedy descent), restoring node strengths
approximately.  It is a variant of the strength-preserving randomisation idea (e.g. Milisav et al. 2024,
simulated annealing) restricted to length-bin groups.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numba
import numpy as np

__all__ = ["WPermResult", "length_bin_groups", "weight_permute_binned"]


@dataclass
class WPermResult:
    sc: np.ndarray
    frac_changed: float          # fraction of edges whose weight changed
    n_groups: int
    min_group_size: int
    corr_logw: float             # Pearson(log w_new, log w_obs) over edges
    strength_rel_rmse: float     # RMS of (s_new - s_obs) / s_obs over nodes
    strength_spearman: float     # Spearman(s_new, s_obs)
    n_swaps_accepted: int = 0
    params: dict = field(default_factory=dict)


def length_bin_groups(sc, D, n_bins=32, strata=None):
    """Upper-triangle edges (w > 0) and their group labels: quantile bins of D computed *within* each stratum
    over that stratum's existing edges.  Returns (ii, jj, group) with group in 0..G-1."""
    sc = np.asarray(sc, float)
    N = sc.shape[0]
    ii, jj = np.triu_indices(N, 1)
    m = sc[ii, jj] > 0
    ii, jj = ii[m], jj[m]
    d = np.asarray(D, float)[ii, jj]
    st = np.zeros(ii.size, int) if strata is None else np.asarray(strata)[ii, jj].astype(int)
    group = np.empty(ii.size, int)
    g0 = 0
    for s in np.unique(st):
        sel = np.where(st == s)[0]
        nb = int(max(1, min(n_bins, sel.size)))
        r = np.argsort(np.argsort(d[sel], kind="stable"), kind="stable")
        b = (r * nb) // sel.size                     # equal-count quantile bins (ties broken by order)
        group[sel] = g0 + b
        g0 += nb
    _, group = np.unique(group, return_inverse=True)
    return ii, jj, group


@numba.njit(cache=True)
def _greedy_strength_swaps(w, ii, jj, members, starts, sizes, s_target, s_cur, n_iter, u1, u2, u3):
    acc = 0
    G = sizes.size
    for t in range(n_iter):
        g = int(u1[t] * G)
        n = sizes[g]
        if n < 2:
            continue
        a = members[starts[g] + int(u2[t] * n)]
        b = members[starts[g] + int(u3[t] * n)]
        if a == b:
            continue
        dw = w[b] - w[a]                 # edge a gains dw, edge b loses dw
        if dw == 0.0:
            continue
        i, j, k, l = ii[a], jj[a], ii[b], jj[b]
        # change in squared strength error
        old = 0.0
        new = 0.0
        # nodes may coincide; accumulate deltas per node via small loop
        nodes = (i, j, k, l)
        deltas = (dw, dw, -dw, -dw)
        for x in range(4):
            nx = nodes[x]
            seen = False
            for y in range(x):
                if nodes[y] == nx:
                    seen = True
            if seen:
                continue
            tot = 0.0
            for y in range(4):
                if nodes[y] == nx:
                    tot += deltas[y]
            e0 = s_cur[nx] - s_target[nx]
            old += e0 * e0
            e1 = e0 + tot
            new += e1 * e1
        if new < old:
            w[a], w[b] = w[b], w[a]
            s_cur[i] += dw
            s_cur[j] += dw
            s_cur[k] -= dw
            s_cur[l] -= dw
            acc += 1
    return acc


def weight_permute_binned(sc, D, rng, n_bins=32, strata=None, strength_preserving=False, swaps_per_edge=20):
    """Length-binned (× stratum) weight permutation with the binary graph fixed.  See module docstring."""
    if not isinstance(rng, np.random.Generator):
        raise TypeError("rng must be a numpy.random.Generator")
    if n_bins < 1:
        raise ValueError("n_bins >= 1")
    sc = np.asarray(sc, float)
    N = sc.shape[0]
    ii, jj, grp = length_bin_groups(sc, D, n_bins, strata)
    w0 = sc[ii, jj]
    w = w0.copy()
    order = np.argsort(grp, kind="stable")
    sizes = np.bincount(grp)
    starts = np.concatenate([[0], np.cumsum(sizes)[:-1]])
    for g in range(sizes.size):                      # permute within each group
        idx = order[starts[g]:starts[g] + sizes[g]]
        w[idx] = w0[idx[rng.permutation(idx.size)]]
    n_acc = 0
    s_obs = sc.sum(1)
    if strength_preserving:
        s_cur = np.bincount(ii, w, N) + np.bincount(jj, w, N)
        n_iter = int(swaps_per_edge * w.size)
        n_acc = int(_greedy_strength_swaps(w, ii.astype(np.int64), jj.astype(np.int64), order.astype(np.int64),
                                           starts.astype(np.int64), sizes.astype(np.int64), s_obs.copy(), s_cur,
                                           n_iter, rng.random(n_iter), rng.random(n_iter), rng.random(n_iter)))
    out = np.zeros_like(sc)
    out[ii, jj] = w
    out = out + out.T
    s_new = out.sum(1)
    from scipy import stats
    okn = s_obs > 0
    return WPermResult(
        sc=out, frac_changed=float(np.mean(w != w0)), n_groups=int(sizes.size), min_group_size=int(sizes.min()),
        corr_logw=float(np.corrcoef(np.log(w), np.log(w0))[0, 1]) if w.size > 2 else np.nan,
        strength_rel_rmse=float(np.sqrt(np.mean(((s_new[okn] - s_obs[okn]) / s_obs[okn]) ** 2))),
        strength_spearman=float(stats.spearmanr(s_new, s_obs)[0]), n_swaps_accepted=n_acc,
        params={"n_bins": n_bins, "stratified": strata is not None, "strength_preserving": strength_preserving,
                "swaps_per_edge": swaps_per_edge})

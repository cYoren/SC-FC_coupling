"""scfc.empirical — empirical-data layer: SC weight nulls for dense SC, group-level inference, map-vs-annotation
tests with fixed target surrogates, subject bootstrap and held-out-subject global ΔR².

Why a weight null (design note)
-------------------------------
Binary degree- and length-preserving rewiring (``scfc.nulls.rewire_degree_length``) needs non-edges to swap into.
At ~95 % density (MICA-MICs SIFT2, Domhof counts at Schaefer-200) almost no admissible double-edge swap exists, so
the "null" SC is nearly identical to the real SC.  For dense weighted SC the information is in the weights.
``length_binned_weight_permutation`` therefore keeps the binary graph exactly and permutes the weights among edges
that share a distance bin (quantile bins computed separately within each hemisphere-pair stratum).  This keeps the
binned weight–distance relationship and the weight multiset of every (bin, stratum) class exactly; it destroys
any node-specific weight pattern that is not explained by distance bin and stratum, including node strength.
The optional ``strength='anneal'`` variant then performs within-class weight swaps by simulated annealing to bring
node strengths back towards the observed strengths (exact class multisets are kept; strength is approximate).

Nothing here attaches biological meaning to an estimate; these are operations on matrices.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numba
import numpy as np
from scipy import stats

__all__ = [
    "WeightPermResult", "edge_classes", "length_binned_weight_permutation", "count_changed",
    "fisher_z", "bh_fdr", "group_node_stats", "SpatialNullTester", "bootstrap_rho",
    "heldout_delta_r2", "random_derangement",
]


# =============================================================================================== weight nulls
@dataclass
class WeightPermResult:
    sc: np.ndarray
    n_edges: int
    n_classes: int
    min_class_size: int
    frac_weight_changed: float      # fraction of edges whose weight value differs from the original
    frac_edges_moved: float         # binary graph changes (always 0 for this null)
    corr_logw_orig: float           # Pearson r(log w_new, log w_orig) over edges
    strength_corr: float            # Pearson r(node strength new, original)
    strength_rel_err: float         # ||s_new - s||_2 / ||s||_2
    params: dict = field(default_factory=dict)


def edge_classes(D, ei, ej, strata=None, n_bins=32):
    """Class label per edge: quantile distance bin computed *within* each stratum (e.g. hemisphere pair).

    Returns (cls (M,), info dict).  If a stratum has fewer than 2*n_bins edges its bin count is reduced to
    max(1, n_edges//2) (recorded in info['bins_per_stratum'])."""
    d = np.asarray(D, float)[ei, ej]
    s = np.zeros(ei.size, np.int64) if strata is None else np.asarray(strata)[ei, ej].astype(np.int64)
    cls = np.empty(ei.size, np.int64)
    info = {"bins_per_stratum": {}}
    off = 0
    for st in np.unique(s):
        ix = np.flatnonzero(s == st)
        nb = int(min(n_bins, max(1, ix.size // 2)))
        q = np.quantile(d[ix], np.linspace(0, 1, nb + 1))
        b = np.clip(np.searchsorted(q[1:-1], d[ix], side="right"), 0, nb - 1)
        cls[ix] = off + b
        info["bins_per_stratum"][int(st)] = nb
        off += nb
    return cls, info


@numba.njit(cache=True)
def _anneal_kernel(ei, ej, w, inv_scale, cls_order, cls_start, cls_cnt, cls, err, n_iter, T0, T1, u):
    """Within-class weight swaps; energy = sum_i err_i^2 with err = s_cur - s_target (already normalised).
    Swaps are exact value exchanges (class multisets stay exact). Modifies w and err in place.  Returns number of accepted swaps."""
    M = ei.size
    acc = 0
    ln_ratio = math.log(T1 / T0)
    for it in range(n_iter):
        T = T0 * math.exp(ln_ratio * it / max(n_iter - 1, 1))
        a = int(u[it, 0] * M)
        if a >= M:
            a = M - 1
        c = cls[a]
        n_c = cls_cnt[c]
        if n_c < 2:
            continue
        b = cls_order[cls_start[c] + min(int(u[it, 1] * n_c), n_c - 1)]
        if b == a:
            continue
        if w[b] == w[a]:
            continue
        dw = (w[b] - w[a]) * inv_scale
        # nodes of a gain dw, nodes of b lose dw
        nodes = (ei[a], ej[a], ei[b], ej[b])
        ch = (dw, dw, -dw, -dw)
        dE = 0.0
        # combine duplicates
        for x in range(4):
            dup = False
            for y in range(x):
                if nodes[y] == nodes[x]:
                    dup = True
            if dup:
                continue
            tot = 0.0
            for y in range(4):
                if nodes[y] == nodes[x]:
                    tot += ch[y]
            e = err[nodes[x]]
            dE += (e + tot) * (e + tot) - e * e
        if dE <= 0.0 or u[it, 2] < math.exp(-dE / T):
            tmp = w[a]
            w[a] = w[b]
            w[b] = tmp
            for x in range(4):
                err[nodes[x]] += ch[x]
            acc += 1
    return acc


def _class_tables(cls):
    order = np.argsort(cls, kind="stable").astype(np.int64)
    nc = int(cls.max()) + 1
    cnt = np.bincount(cls, minlength=nc).astype(np.int64)
    start = np.concatenate([[0], np.cumsum(cnt)[:-1]]).astype(np.int64)
    return order, start, cnt


def length_binned_weight_permutation(sc, D, rng, strata=None, n_bins=32, strength="none",
                                     anneal_iter_per_edge=50, anneal_T=(1e-3, 1e-8)):
    """Permute SC weights among existing edges within (distance-bin x stratum) classes; binary graph unchanged.

    Parameters
    ----------
    sc : N×N symmetric non-negative, zero diagonal.  Edges = upper-triangle pairs with sc > 0.
    D : N×N distance (mm).  strata : N×N int (e.g. hemisphere pair), or None.
    rng : numpy Generator.  n_bins : quantile bins per stratum (>= 32 recommended).
    strength : 'none' (pure within-class permutation) or 'anneal' (then within-class swaps by simulated annealing
               minimising sum_i (s_i' - s_i)^2 / sum_i s_i^2; class multisets stay exact).
    """
    if not isinstance(rng, np.random.Generator):
        raise TypeError("rng must be a numpy Generator")
    if strength not in ("none", "anneal"):
        raise ValueError(strength)
    sc = np.asarray(sc, float)
    N = sc.shape[0]
    iu = np.triu_indices(N, 1)
    m = sc[iu] > 0
    ei = iu[0][m].astype(np.int64)
    ej = iu[1][m].astype(np.int64)
    w0 = sc[ei, ej].copy()
    M = ei.size
    cls, cinfo = edge_classes(D, ei, ej, strata, n_bins)
    order, start, cnt = _class_tables(cls)
    w = w0.copy()
    for c in range(cnt.size):
        ix = order[start[c]:start[c] + cnt[c]]
        w[ix] = w0[ix][rng.permutation(ix.size)]
    s_target = sc.sum(1)
    n_acc = 0
    if strength == "anneal":
        scale = math.sqrt(float((s_target ** 2).sum()))
        cur = np.bincount(ei, w, N) + np.bincount(ej, w, N)
        err = (cur - s_target) / scale
        n_iter = int(anneal_iter_per_edge * M)
        u = rng.random((n_iter, 3))
        n_acc = int(_anneal_kernel(ei, ej, w, 1.0 / scale, order, start, cnt, cls, err, n_iter,
                                   float(anneal_T[0]), float(anneal_T[1]), u))
    R = np.zeros_like(sc)
    R[ei, ej] = w
    R = R + R.T
    s_new = R.sum(1)
    return WeightPermResult(
        sc=R, n_edges=int(M), n_classes=int(cnt.size), min_class_size=int(cnt.min()),
        frac_weight_changed=float(np.mean(w != w0)), frac_edges_moved=0.0,
        corr_logw_orig=float(np.corrcoef(np.log(w), np.log(w0))[0, 1]),
        strength_corr=float(np.corrcoef(s_new, s_target)[0, 1]),
        strength_rel_err=float(np.linalg.norm(s_new - s_target) / np.linalg.norm(s_target)),
        params=dict(n_bins=n_bins, strength=strength, stratified=strata is not None,
                    bins_per_stratum=cinfo["bins_per_stratum"], anneal_accepted=n_acc,
                    anneal_iter_per_edge=anneal_iter_per_edge if strength == "anneal" else 0))


def count_changed(sc0, sc1):
    """Edge-level change summary between two SC matrices (upper triangle)."""
    sc0, sc1 = np.asarray(sc0, float), np.asarray(sc1, float)
    iu = np.triu_indices(sc0.shape[0], 1)
    a, b = sc0[iu], sc1[iu]
    e0, e1 = a > 0, b > 0
    both = e0 & e1
    return dict(n_edges=int(e0.sum()), n_edges_new=int(e1.sum()),
                frac_binary_moved=float(1 - both.sum() / max(e0.sum(), 1)),
                frac_weight_changed=float(np.mean(a[e0] != b[e0])),
                corr_logw_on_common=float(np.corrcoef(np.log(a[both]), np.log(b[both]))[0, 1]) if both.sum() > 2
                else float("nan"))


def random_derangement(n, rng):
    """Uniform random derangement by rejection (expected ~e draws)."""
    while True:
        p = rng.permutation(n)
        if not np.any(p == np.arange(n)):
            return p


# =============================================================================================== group stats
def fisher_z(x, clip=1e-7):
    return np.arctanh(np.clip(np.asarray(x, float), -1 + clip, 1 - clip))


def bh_fdr(p):
    """Benjamini–Hochberg q-values; NaN p stay NaN and are excluded from m."""
    p = np.asarray(p, float)
    q = np.full_like(p, np.nan)
    v = np.isfinite(p)
    pv = p[v]
    m = pv.size
    if m == 0:
        return q
    o = np.argsort(pv)
    r = pv[o] * m / np.arange(1, m + 1)
    r = np.minimum.accumulate(r[::-1])[::-1]
    out = np.empty(m)
    out[o] = np.minimum(r, 1.0)
    q[v] = out
    return q


def group_node_stats(maps, transform="fisher"):
    """maps: (S, N) subject × node.  Returns dict of (N,) arrays: mean (transformed scale), t, p (two-sided
    one-sample t vs 0, df = n_valid - 1), q (BH over nodes), n (valid subjects per node), and the group map
    (mean on transformed scale)."""
    X = np.asarray(maps, float)
    Z = fisher_z(X) if transform == "fisher" else X
    n = np.isfinite(Z).sum(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        mu = np.nanmean(Z, 0)
        sd = np.nanstd(Z, 0, ddof=1)
        t = mu / (sd / np.sqrt(n))
        p = 2 * stats.t.sf(np.abs(t), n - 1)
    p = np.where(n >= 3, p, np.nan)
    return dict(mean=mu, t=t, p=p, q=bh_fdr(p), n=n)


def _std_ranks(x):
    r = stats.rankdata(x, axis=-1)
    r = r - r.mean(-1, keepdims=True)
    return r / r.std(-1, keepdims=True)


class SpatialNullTester:
    """Two-sided Spearman test of a map against a fixed target with fixed target surrogates.

    Equivalent to ``scfc.nulls.map_null_test`` (|null| >= |rho| convention, p = (1+#)/(P+1)) but with the
    surrogate ranks precomputed, so thousands of maps can be tested cheaply.  Maps with NaN fall back to the
    reference implementation on the finite subset."""

    def __init__(self, target, surrogates: dict):
        self.target = np.asarray(target, float)
        self.surr = {k: np.asarray(v, float) for k, v in surrogates.items()}
        self._R = {k: _std_ranks(v) for k, v in self.surr.items()}
        self._t = _std_ranks(self.target)

    def test(self, m):
        m = np.asarray(m, float)
        v = np.isfinite(m)
        out = {}
        if v.all():
            rm = _std_ranks(m)
            out["rho"] = float((rm * self._t).mean())
            for k, R in self._R.items():
                null = R @ rm / m.size
                out[f"p_{k}"] = float((1 + np.sum(np.abs(null) >= abs(out["rho"]) - 1e-12)) / (null.size + 1))
        else:
            from .nulls import map_null_test
            out["rho"] = float(stats.spearmanr(m[v], self.target[v])[0])
            for k, S in self.surr.items():
                out[f"p_{k}"] = map_null_test(m, self.target, S)[1]
        out["n_nodes"] = int(v.sum())
        return out


def bootstrap_rho(maps, target, rng, n_boot=2000, transform="fisher", level=0.95):
    """Subject bootstrap of Spearman rho(group map, target); group map = nanmean over resampled subjects on the
    transformed scale.  Uses scipy.stats.bootstrap (resampling subjects, axis 0).

    Returns (lo, hi, boot, extra): (lo, hi) = BCa interval; boot = bootstrap distribution; extra = dict with the
    percentile interval and the bootstrap mean.  Note: resampling with replacement duplicates subjects, which
    makes the resampled group map noisier and attenuates rho; the percentile interval is therefore biased towards
    0 (the BCa interval corrects for this median bias)."""
    X = np.asarray(maps, float)
    Z = fisher_z(X) if transform == "fisher" else X
    tr = np.asarray(target, float)

    def stat(ix):
        g = np.nanmean(Z[np.asarray(ix, dtype=np.int64)], 0)
        v = np.isfinite(g)
        return stats.spearmanr(g[v], tr[v])[0]

    idx = np.arange(Z.shape[0], dtype=float)          # resample subject indices (1-D sample)
    res = stats.bootstrap((idx,), stat, n_resamples=n_boot, vectorized=False, paired=False,
                          confidence_level=level, method="BCa", rng=rng)
    b = np.asarray(res.bootstrap_distribution)
    a = (1 - level) / 2
    extra = dict(pct_lo=float(np.quantile(b, a)), pct_hi=float(np.quantile(b, 1 - a)), boot_mean=float(b.mean()))
    return float(res.confidence_interval.low), float(res.confidence_interval.high), b, extra


# =============================================================================================== held-out ΔR²
def heldout_delta_r2(scs, fcs, D, hemi_pair=None, df=5, interaction="full", center="none"):
    """Leave-one-subject-out global incremental R² of FC (Fisher z) from log10 SC over the geometry design.

    Model 0: z(FC) ~ geometry_design(D, hemi_pair)  ([1, ns(D), h, h·ns(D)] for interaction='full').
    Model 1: model 0 + log10 SC.  Pairs: upper triangle with SC > 0 in the respective subject (mask rule; the
    same pairs are used by both models).  Knots: from all upper-triangle D (common to every subject).
    Fit pooled OLS on n-1 subjects; score R² = 1 - SSE/SST (SST about the held-out subject's own mean) on the
    held-out subject.  center='subject' demeans z(FC) and log10 SC within each subject (over its used pairs) before
    fitting/scoring, so between-subject offsets in mean FC / SC scale do not enter either model (added because with
    center='none' the pooled intercept mismatches subjects with atypical mean FC and R² can be negative).
    Descriptive only (no p-value).  Returns list of dicts, one per held-out subject."""
    from .estimators import geometry_design
    N = D.shape[0]
    iu = np.triu_indices(N, 1)
    d = np.asarray(D, float)[iu]
    h = None if hemi_pair is None else np.asarray(hemi_pair)[iu]
    _, info = geometry_design(d, h, df, None, interaction)
    X0, _ = geometry_design(d, h, df, info["knots"], info["interaction_used"], min_between=0)
    parts = []
    for sc, fc in zip(scs, fcs):
        s = np.asarray(sc, float)[iu]
        msk = s > 0
        y = fisher_z(np.asarray(fc, float)[iu])[msk]
        ls = np.log10(s[msk])
        if center == "subject":
            y = y - y.mean()
            ls = ls - ls.mean()
        elif center != "none":
            raise ValueError(center)
        A0 = X0[msk]
        A1 = np.column_stack([A0, ls])
        parts.append((A0, A1, y))
    res = []
    S = len(parts)
    G0 = [(A0.T @ A0, A0.T @ y) for A0, _, y in parts]
    G1 = [(A1.T @ A1, A1.T @ y) for _, A1, y in parts]
    for k in range(S):
        out = {}
        for name, G, col in (("geo", G0, 0), ("geo_logsc", G1, 1)):
            XtX = sum(G[j][0] for j in range(S) if j != k)
            Xty = sum(G[j][1] for j in range(S) if j != k)
            beta = np.linalg.lstsq(XtX, Xty, rcond=None)[0]
            A, y = parts[k][col], parts[k][2]
            sse = float(((y - A @ beta) ** 2).sum())
            sst = float(((y - y.mean()) ** 2).sum())
            out[f"r2_{name}"] = 1 - sse / sst
            if name == "geo_logsc":
                out["beta_logsc"] = float(beta[-1])
        out["delta_r2"] = out["r2_geo_logsc"] - out["r2_geo"]
        out["n_pairs"] = int(parts[k][2].size)
        out["interaction_used"] = info["interaction_used"]
        out["center"] = center
        res.append(out)
    return res

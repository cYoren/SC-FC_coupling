"""scfc.estimators — regional and global structure–function coupling (SFC) estimators.

Contract
--------
Regional estimators: ``f(sc, fc, D, hemi_pair=None, **kw) -> RegionalResult(values (N,), pvalues (N,)|None, meta)``.
Global estimators:   ``f(sc, fc, D, hemi_pair=None, **kw) -> GlobalResult(value, pvalue|None, meta)``.

* ``sc``: raw weights (N×N, symmetric, zero diagonal, >= 0). Log transforms happen *inside* estimators.
* ``fc``: Pearson r (N×N, symmetric, diagonal 1). Fisher-z happens inside where specified.
* ``D``: Euclidean inter-centroid distance (mm). ``hemi_pair``: N×N int, 0 within / 1 between hemispheres.

Zero handling in SC (argument ``zero``)
---------------------------------------
``'mask'``        log10(w) on w > 0; pairs with w == 0 are *excluded* (repository behaviour).
``'pseudocount'`` log10(w + c) on all off-diagonal pairs; c defaults to half the smallest positive weight.
``'log1p'``       log(1 + w / s) on all off-diagonal pairs; s defaults to the median positive weight.

Default for gSFC is ``'mask'``.  Reasons: (i) it is the variant whose type-I rate was near nominal in every pilot
null; (ii) with 80–90 % zeros the two all-pairs transforms put a point mass on one value, so the per-node Pearson
is dominated by the binary existence indicator; the estimate then depends on the arbitrary constant (c or s), and
so does its geometric content, because P(edge | D) is the strongest distance effect in SC; (iii) existence is the
quantity most affected by distance-dependent tractography false negatives/positives (scenario S11).  The cost of
masking is that a node's sample is its neighbour set (k_i varies; nodes with k_i < ``min_neighbours`` -> NaN), and
that SC topology itself is not used.  Sensitivity to this choice is measured in the benchmark (``gsfc_spline`` with
``zero='log1p'`` is registered as ``gsfc_spline_log1p``) and in tests.

Spline basis
------------
Natural cubic spline (linear beyond the boundary knots; constructed from constrained cubic B-splines for numerical
conditioning — see ``ns_basis``), ``df`` columns excluding the intercept: boundary knots at min/max of the fitted distances, ``df-1`` interior knots at the
j/df quantiles (same placement as R ``splines::ns(x, df)``).  Geometry design = [1, ns(D), h, h·ns(D)] with
h = hemi_pair (``interaction='full'``), [1, ns(D), h] (``'intercept'``) or [1, ns(D)] (``'none'``).  If fewer than
``10·(df+1)`` between-hemisphere pairs are present in a fit, ``'full'`` falls back to ``'intercept'``, and to
``'none'`` below 5 (pre-specified, recorded in ``meta``).

Default ``df = 5``.  Justification: the distance dependence of both SC and FC is smooth and monotone over most of the
range; the pilot used 5 basis functions; ``df`` is fixed in advance (not data-selected) so that the estimator is
pre-registrable; and the parameter cost is negligible (12 parameters in the full-interaction model against ~3000
SC edges / ~20000 FC pairs at N = 200, density 0.15).  Sensitivity to df ∈ {2, 3, 5, 8} is part of the smoke run.

Parametric p for gSFC
---------------------
Per-node Pearson of the residual rows, t-test with df = k_i − 2.  This is exact when one residual vector is
i.i.d. Gaussian and independent of the other; it ignores (a) the O(p/M) dependence induced by the global
residualisation and (b) any residual dependence across targets j (e.g. spatially autocorrelated SC or FC
residuals).  (a) is negligible at the sizes used; (b) is not, which is what the benchmark tests.

No biological interpretation is attached to any estimator here; they are functions of matrices.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Callable

import numba
import numpy as np
from scipy import stats
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path

__all__ = [
    "RegionalResult", "GlobalResult", "EstimatorSpec", "REGIONAL", "GLOBAL",
    "transform_sc", "transform_fc", "ns_basis", "geometry_design", "spline_residualise",
    "path_length", "communicability", "SCContext",
    "raw_pearson_nonzero", "raw_spearman_nonzero", "raw_pearson_all", "partial_corr_distance",
    "gsfc_spline", "dR2_insample", "dR2_cv", "vr_r2", "vr_dR2_spline",
    "g_raw_pearson_nonzero", "g_raw_spearman_nonzero", "g_raw_pearson_all", "g_partial_corr_distance",
    "g_gsfc_spline", "g_dR2_insample", "g_dR2_cv", "g_vr_r2", "g_vr_dR2_spline",
]


# ============================================================================ results
@dataclass
class RegionalResult:
    values: np.ndarray
    pvalues: np.ndarray | None
    meta: dict = field(default_factory=dict)


@dataclass
class GlobalResult:
    value: float
    pvalue: float | None
    meta: dict = field(default_factory=dict)


# ============================================================================ input checks / transforms
def _check(sc, fc=None, D=None):
    sc = np.asarray(sc, dtype=float)
    if sc.ndim != 2 or sc.shape[0] != sc.shape[1]:
        raise ValueError("sc must be square")
    if not np.allclose(sc, sc.T):
        raise ValueError("sc must be symmetric")
    off = ~np.eye(sc.shape[0], dtype=bool)
    if np.any(sc[off] < 0):
        raise ValueError("sc weights must be >= 0")
    out = [sc]
    for M, name in ((fc, "fc"), (D, "D")):
        if M is None:
            out.append(None)
            continue
        M = np.asarray(M, dtype=float)
        if M.shape != sc.shape:
            raise ValueError(f"{name} shape {M.shape} != sc shape {sc.shape}")
        out.append(M)
    return out


def transform_sc(sc, zero="mask", pseudocount=None, scale=None):
    """Transform raw SC weights. Returns (L, mask, info); ``mask`` marks the off-diagonal pairs that are used."""
    sc = np.asarray(sc, float)
    N = sc.shape[0]
    off = ~np.eye(N, dtype=bool)
    pos = (sc > 0) & off
    if not pos.any():
        raise ValueError("sc has no positive off-diagonal weights")
    info = {"zero": zero}
    L = np.zeros_like(sc)
    if zero == "mask":
        L[pos] = np.log10(sc[pos])
        mask = pos
    elif zero == "pseudocount":
        c = 0.5 * sc[pos].min() if pseudocount is None else float(pseudocount)
        if c <= 0:
            raise ValueError("pseudocount must be > 0")
        L[off] = np.log10(sc[off] + c)
        mask = off.copy()
        info["pseudocount"] = c
    elif zero == "log1p":
        s = float(np.median(sc[pos])) if scale is None else float(scale)
        if s <= 0:
            raise ValueError("scale must be > 0")
        L[off] = np.log1p(sc[off] / s)
        mask = off.copy()
        info["scale"] = s
    else:
        raise ValueError(f"unknown zero rule {zero!r}")
    return L, mask, info


def transform_fc(fc, how="none", clip=1e-7):
    F = np.array(fc, dtype=float, copy=True)
    if how == "fisher":
        F = np.arctanh(np.clip(F, -1 + clip, 1 - clip))
    elif how != "none":
        raise ValueError(f"unknown fc transform {how!r}")
    np.fill_diagonal(F, 0.0)
    return F


# ============================================================================ natural spline + geometry design
def ns_basis(x, df=5, knots=None):
    """Natural cubic spline basis without intercept. Returns (B (n, df), knots (df+1,)).

    Function space: natural cubic splines with knots ``knots`` (linear outside the boundary knots), with the
    constant removed (f(lo) = 0), so that [1, B] spans the full natural-spline space (ESL §5.2.1; same space as
    R ``splines::ns`` / patsy ``cr``).  Construction (numerically well conditioned): cubic B-splines on the
    clamped knot vector, restricted to the null space of the constraints f''(lo) = f''(hi) = 0 and f(lo) = 0
    (orthonormal null-space basis via SVD); explicit linear extrapolation outside [lo, hi].  ``knots`` (full
    vector incl. boundary knots) overrides ``df``.
    (v0.2.0.dev0 history: an ESL truncated-power construction spans the same space but gave per-node design
    condition numbers ~1e8 and unstable numerical rank; replaced after a reviewer finding.)"""
    from scipy.interpolate import BSpline
    x = np.asarray(x, float)
    if knots is None:
        if int(df) < 1:
            raise ValueError("df must be >= 1")
        knots = np.quantile(x, np.linspace(0.0, 1.0, int(df) + 1))
    knots = np.asarray(knots, float)
    if np.any(np.diff(knots) <= 0):
        raise ValueError("knots must be strictly increasing (ties in x?)")
    K = knots.size
    lo, hi = knots[0], knots[-1]
    xs = (x - lo) / (hi - lo)
    if K == 2:
        return xs[:, None], knots
    ks = (knots - lo) / (hi - lo)
    t = np.r_[np.zeros(4), ks[1:-1], np.ones(4)]
    nb = t.size - 4                                           # K + 2 cubic B-splines
    bs = BSpline(t, np.eye(nb), 3, extrapolate=True)
    d1, d2 = bs.derivative(1), bs.derivative(2)
    C = np.vstack([d2(0.0), d2(1.0), bs(0.0)])               # constraints on the coefficient vector
    _, _, Vt = np.linalg.svd(C)
    Nn = Vt[3:].T                                             # (K+2, K-1) orthonormal null space
    B = bs(np.clip(xs, 0.0, 1.0)) @ Nn
    for edge, m in ((0.0, xs < 0), (1.0, xs > 1)):
        if m.any():
            B[m] = (bs(edge) @ Nn)[None, :] + (xs[m] - edge)[:, None] * (d1(edge) @ Nn)[None, :]
    return B, knots


def _interaction_rule(hp, interaction, df, min_between=None):
    if hp is None or interaction == "none":
        return "none"
    nb = int(np.sum(hp))
    thr = 10 * (df + 1) if min_between is None else int(min_between)
    if interaction == "full" and nb < thr:
        interaction = "intercept"
    if nb < 5:
        interaction = "none"
    return interaction


def geometry_design(d, hp=None, df=5, knots=None, interaction="full", min_between=None):
    """Design matrix for E[y | D, hemi_pair]. Returns (X, info)."""
    d = np.asarray(d, float)
    B, knots = ns_basis(d, df, knots)
    used = _interaction_rule(None if hp is None else np.asarray(hp), interaction, B.shape[1], min_between)
    cols = [np.ones((d.size, 1)), B]
    if used != "none":
        h = np.asarray(hp, float)[:, None]
        cols.append(h)
        if used == "full":
            cols.append(B * h)
    return np.column_stack(cols), {"knots": knots, "interaction_used": used, "df": B.shape[1]}


def spline_residualise(y, d, hp=None, df=5, interaction="full", knots=None, min_between=None):
    """OLS residuals of y on the geometry design. Returns (resid, info)."""
    X, info = geometry_design(d, hp, df, knots, interaction, min_between)
    beta, _, rank, _ = np.linalg.lstsq(X, y, rcond=None)
    info.update(rank=int(rank), p=X.shape[1], n=int(y.size), beta=beta)
    return y - X @ beta, info


# ============================================================================ graph features (VR model)
@numba.njit(cache=True)
def _floyd_warshall(L):
    N = L.shape[0]
    S = L.copy()
    for i in range(N):
        S[i, i] = 0.0
    for k in range(N):
        Sk = S[k].copy()
        for i in range(N):
            sik = S[i, k]
            if sik == np.inf:
                continue
            for j in range(N):
                v = sik + Sk[j]
                if v < S[i, j]:
                    S[i, j] = v
    return S


PATH_METHOD = "fw"                    # 'fw' (numba Floyd–Warshall) | 'D' (scipy Dijkstra, v0.2)


def path_length(sc, transform="inverse", disconnected="2max", method=None):
    """Weighted shortest-path length.

    Weight -> length transform, after normalising by the maximum weight (w' = w / max w):
      'inverse' : l = 1 / w'      (pilot; length 1 for the strongest edge)
      'neglog'  : l = -log(w' / (1 + 1e-9))   (strictly positive; additive in log-weight)
    Disconnected pairs ('2max'): set to 2 × the largest finite path length (pilot convention); 'inf' keeps inf.
    """
    method = PATH_METHOD if method is None else method
    sc = np.asarray(sc, float)
    pos = sc > 0
    Wn = np.where(pos, sc / sc.max(), 0.0)
    if transform == "inverse":
        Lm = np.where(pos, 1.0 / np.where(pos, Wn, 1.0), 0.0)
    elif transform == "neglog":
        Lm = np.where(pos, -np.log(np.where(pos, Wn, 1.0) / (1 + 1e-9)), 0.0)
    else:
        raise ValueError(transform)
    # explicit sparse structure: scipy's dense input treats near-zero lengths (e.g. the strongest edge under
    # 'neglog', ~1e-9) as missing edges
    if method == "fw":                  # v1 speed path: numba Floyd–Warshall on the explicit edge set (same
        S = _floyd_warshall(np.where(pos, Lm, np.inf))   # shortest paths; summation order may differ ~1e-15)
    else:
        ii, jj = np.nonzero(pos)
        S = shortest_path(csr_matrix((Lm[ii, jj], (ii, jj)), shape=Lm.shape), method="D", directed=False)
    fin = np.isfinite(S)
    if disconnected == "2max" and not fin.all():
        S[~fin] = 2.0 * S[fin].max()
    return S


def communicability(sc):
    """Weighted communicability (Crofts & Higham 2009): expm(S^-1/2 W S^-1/2), S = diag(strength).
    Computed via the eigendecomposition of the symmetric normalised matrix."""
    sc = np.asarray(sc, float)
    s = sc.sum(1)
    s = np.where(s > 0, s, 1.0)
    M = sc / np.sqrt(np.outer(s, s))
    ev, V = np.linalg.eigh((M + M.T) / 2)
    return (V * np.exp(ev)) @ V.T


# ============================================================================ caches
_GEO_CACHE: dict = {}


def _fingerprint(*arrays):
    h = hashlib.sha1()
    for a in arrays:
        if a is None:
            h.update(b"none")
        else:
            a = np.ascontiguousarray(a)
            h.update(str(a.shape).encode())
            h.update(a.tobytes())
    return h.hexdigest()


def _geo_cached(key, fn):
    if key not in _GEO_CACHE:
        if len(_GEO_CACHE) > 64:
            _GEO_CACHE.clear()
        _GEO_CACHE[key] = fn()
    return _GEO_CACHE[key]


class SCContext:
    """Memo of SC-side quantities for repeated evaluation with different FC (edge-shuffle nulls).

    Construct once per SC matrix; it verifies the SC/D fingerprint on every use."""

    def __init__(self, sc, D, hemi_pair=None):
        self.fp = _fingerprint(np.asarray(sc, float), np.asarray(D, float), None if hemi_pair is None else np.asarray(hemi_pair))
        self.memo = {}

    def check(self, sc, D, hemi_pair):
        fp = _fingerprint(np.asarray(sc, float), np.asarray(D, float), None if hemi_pair is None else np.asarray(hemi_pair))
        if fp != self.fp:
            raise ValueError("SCContext was built for a different (sc, D, hemi_pair)")

    def get(self, key, fn):
        if key not in self.memo:
            self.memo[key] = fn()
        return self.memo[key]


def _memo(ctx, sc, D, hp, key, fn):
    if ctx is None:
        return fn()
    ctx.check(sc, D, hp)
    return ctx.get(key, fn)


# ============================================================================ packed row operations
def _pack(mask):
    k = mask.sum(1)
    K = max(int(k.max()), 1)
    idx = np.argsort(~mask, axis=1, kind="stable")[:, :K]
    V = np.arange(K)[None, :] < k[:, None]
    return idx, V, k


def _take(M, idx, V):
    return np.where(V, np.take_along_axis(M, idx, 1), 0.0)


def _rowcorr(x, y, V, k):
    kf = np.maximum(k, 1).astype(float)
    mx = (x * V).sum(-1) / kf
    my = (y * V).sum(-1) / kf
    xc = (x - mx[..., None]) * V
    yc = (y - my[..., None]) * V
    with np.errstate(invalid="ignore", divide="ignore"):
        return (xc * yc).sum(-1) / np.sqrt((xc ** 2).sum(-1) * (yc ** 2).sum(-1))


def _rowrank(x, V):
    xx = np.where(V, x, np.inf)
    r = stats.rankdata(xx, axis=-1)          # average ranks for ties; invalid entries rank above valid ones
    return np.where(V, r, 0.0)


def _r_p(r, df):
    r = np.asarray(r, float)
    df = np.asarray(df, float)
    with np.errstate(invalid="ignore", divide="ignore"):
        t = r * np.sqrt(df / np.clip(1 - r ** 2, 1e-300, None))
        p = 2 * stats.t.sf(np.abs(t), np.where(df >= 1, df, np.nan))
    return np.where(np.isfinite(r) & (df >= 1), p, np.nan)


def _partial(rxy, rxz, ryz):
    with np.errstate(invalid="ignore", divide="ignore"):
        return (rxy - rxz * ryz) / np.sqrt((1 - rxz ** 2) * (1 - ryz ** 2))


def _batched_ols(X, y, V, press=False):
    """Batched OLS per row group via one thin SVD per group (rank tolerance = numpy default,
    s_max·max(K,p)·eps, so rank-deficient designs are handled exactly as np.linalg.lstsq / matrix_rank do).
    X (N,K,p), y (N,K), V (N,K) bool.  Returns dict(rss, sst, rank, k[, press])."""
    Vf = V.astype(float)
    Xv = X * Vf[..., None]
    yv = y * Vf
    U, sv, _ = np.linalg.svd(Xv, full_matrices=False)          # U (N,K,p)
    tol = sv[:, :1] * max(Xv.shape[1], Xv.shape[2]) * np.finfo(float).eps
    keep = sv > tol                                              # (N,p)
    Ur = U * keep[:, None, :]
    fit = Ur @ (np.swapaxes(Ur, 1, 2) @ yv[..., None])
    e = (yv - fit[..., 0]) * Vf
    k = Vf.sum(-1)
    ym = yv.sum(-1) / np.maximum(k, 1)
    out = {"rss": (e ** 2).sum(-1), "sst": (((yv - ym[..., None]) * Vf) ** 2).sum(-1), "rank": keep.sum(1), "k": k}
    if press:
        h = (Ur ** 2).sum(-1)
        with np.errstate(invalid="ignore", divide="ignore"):
            loo = np.where(V, e / (1 - h), 0.0)
        out["press"] = (loo ** 2).sum(-1)
    return out


def _finish(vals, k, min_nb, pvals=None):
    bad = k < min_nb
    vals = np.where(bad, np.nan, vals)
    if pvals is not None:
        pvals = np.where(bad | ~np.isfinite(vals), np.nan, pvals)
    return vals, pvals


# ============================================================================ shared preparations
def _prep_sc(sc, D, hp, zero, pseudocount, scale, ctx):
    def f():
        L, mask, info = transform_sc(sc, zero, pseudocount, scale)
        idx, V, k = _pack(mask)
        return dict(L=L, mask=mask, info=info, idx=idx, V=V, k=k,
                    Lp=_take(L, idx, V), Dp=_take(np.asarray(D, float), idx, V))
    return _memo(ctx, sc, D, hp, ("sc", zero, pseudocount, scale), f)


def _sc_resid(sc, D, hp, zero, pseudocount, scale, df, interaction, ctx):
    def f():
        pre = _prep_sc(sc, D, hp, zero, pseudocount, scale, ctx)
        N = sc.shape[0]
        iu = np.triu_indices(N, 1)
        m = pre["mask"][iu]
        hpv = None if hp is None else np.asarray(hp)[iu][m]
        r, info = spline_residualise(pre["L"][iu][m], np.asarray(D)[iu][m], hpv, df, interaction)
        RS = np.zeros((N, N))
        RS[iu[0][m], iu[1][m]] = r
        RS = RS + RS.T
        return RS, info
    return _memo(ctx, sc, D, hp, ("scres", zero, pseudocount, scale, df, interaction), f)


def _fc_resid(F, D, hp, df, interaction):
    """Residualise FC (already transformed) on the geometry design over all upper-triangle pairs."""
    N = F.shape[0]
    iu = np.triu_indices(N, 1)
    key = ("fcX", _fingerprint(np.asarray(D, float), None if hp is None else np.asarray(hp)), df, interaction)

    def f():
        X, info = geometry_design(np.asarray(D)[iu], None if hp is None else np.asarray(hp)[iu], df, None, interaction)
        return X, np.linalg.pinv(X), info
    X, Xp, info = _geo_cached(key, f)
    y = F[iu]
    r = y - X @ (Xp @ y)
    RF = np.zeros((N, N))
    RF[iu] = r
    RF = RF + RF.T
    return RF, dict(info, p=X.shape[1], n=int(y.size))


def _vr_features(sc, D, hp, length_transform, ctx):
    return _memo(ctx, sc, D, hp, ("vr", length_transform),
                 lambda: (path_length(sc, length_transform), communicability(sc)))


def _offdiag_pack(N):
    return _geo_cached(("offpack", N), lambda: _pack(~np.eye(N, dtype=bool)))


def _vr_geometry_cols(D, hp, df, interaction):
    """Per-node packed geometry design (without the intercept) over all j != i, knots from all upper pairs."""
    N = D.shape[0]
    key = ("vrgeo", _fingerprint(np.asarray(D, float), None if hp is None else np.asarray(hp)), df, interaction)

    def f():
        iu = np.triu_indices(N, 1)
        _, info = geometry_design(D[iu], None if hp is None else hp[iu], df, None, interaction)
        Xall, _ = geometry_design(D.ravel(), None if hp is None else np.asarray(hp).ravel(), df, info["knots"],
                                  info["interaction_used"], min_between=0)
        idx, V, _ = _offdiag_pack(N)
        cols = [_take(Xall[:, c].reshape(N, N), idx, V) for c in range(1, Xall.shape[1])]
        return np.stack(cols, -1), info
    return _geo_cached(key, f)


# ============================================================================ regional estimators
def raw_pearson_nonzero(sc, fc, D=None, hemi_pair=None, min_neighbours=5, ctx=None):
    """Repository estimator (commit 6482d64): per-node Pearson of log10 SC and FC over SC > 0 neighbours."""
    sc, fc, D = _check(sc, fc, D)
    Dz = np.zeros_like(sc) if D is None else D
    pre = _prep_sc(sc, Dz, hemi_pair, "mask", None, None, ctx)
    Fp = _take(fc, pre["idx"], pre["V"])
    r = _rowcorr(pre["Lp"], Fp, pre["V"], pre["k"])
    v, p = _finish(r, pre["k"], min_neighbours, _r_p(r, pre["k"] - 2))
    return RegionalResult(v, p, {"k": pre["k"], "zero": "mask", "df": pre["k"] - 2})


def raw_spearman_nonzero(sc, fc, D=None, hemi_pair=None, min_neighbours=5, ctx=None):
    """Rank version of the repository estimator (average ranks for ties; t-approximation p)."""
    sc, fc, D = _check(sc, fc, D)
    Dz = np.zeros_like(sc) if D is None else D
    pre = _prep_sc(sc, Dz, hemi_pair, "mask", None, None, ctx)
    V = pre["V"]
    Rs = _memo(ctx, sc, Dz, hemi_pair, ("rank_sc",), lambda: _rowrank(pre["Lp"], V))
    r = _rowcorr(Rs, _rowrank(_take(fc, pre["idx"], V), V), V, pre["k"])
    v, p = _finish(r, pre["k"], min_neighbours, _r_p(r, pre["k"] - 2))
    return RegionalResult(v, p, {"k": pre["k"]})


def raw_pearson_all(sc, fc, D=None, hemi_pair=None, zero="pseudocount", pseudocount=None, scale=None,
                    min_neighbours=5, ctx=None):
    """Per-node Pearson of transformed SC and FC over all j != i (zeros handled by ``zero``)."""
    sc, fc, D = _check(sc, fc, D)
    if zero == "mask":
        raise ValueError("raw_pearson_all needs an all-pairs zero rule ('pseudocount' or 'log1p')")
    Dz = np.zeros_like(sc) if D is None else D
    pre = _prep_sc(sc, Dz, hemi_pair, zero, pseudocount, scale, ctx)
    r = _rowcorr(pre["Lp"], _take(fc, pre["idx"], pre["V"]), pre["V"], pre["k"])
    v, p = _finish(r, pre["k"], min_neighbours, _r_p(r, pre["k"] - 2))
    return RegionalResult(v, p, {"k": pre["k"], **pre["info"]})


def partial_corr_distance(sc, fc, D, hemi_pair=None, zero="mask", pseudocount=None, scale=None,
                          fc_transform="none", min_neighbours=5, ctx=None):
    """Per-node partial correlation of transformed SC and FC given linear D (with intercept); t-test df = k - 3."""
    sc, fc, D = _check(sc, fc, D)
    pre = _prep_sc(sc, D, hemi_pair, zero, pseudocount, scale, ctx)
    V, k = pre["V"], pre["k"]
    Fp = _take(transform_fc(fc, fc_transform), pre["idx"], V)
    rsf = _rowcorr(pre["Lp"], Fp, V, k)
    rsd = _rowcorr(pre["Lp"], pre["Dp"], V, k)
    rfd = _rowcorr(Fp, pre["Dp"], V, k)
    pr = _partial(rsf, rsd, rfd)
    v, p = _finish(pr, k, min_neighbours, _r_p(pr, k - 3))
    return RegionalResult(v, p, {"k": k, "r_fd": rfd, "r_sd": rsd, "df": k - 3})


def gsfc_spline(sc, fc, D, hemi_pair=None, df=5, zero="mask", pseudocount=None, scale=None,
                fc_transform="fisher", interaction="full", min_neighbours=5, ctx=None):
    """Geometry-residualised regional SFC (gSFC).

    1. log SC (``zero`` rule) regressed on the geometry design over the used upper-triangle pairs (within subject).
    2. FC (Fisher z by default) regressed on the geometry design over all upper-triangle pairs.
    3. Per node i: Pearson of the residual rows over the used pairs j != i; t-test with df = k_i - 2.
    """
    sc, fc, D = _check(sc, fc, D)
    pre = _prep_sc(sc, D, hemi_pair, zero, pseudocount, scale, ctx)
    RS, sinfo = _sc_resid(sc, D, hemi_pair, zero, pseudocount, scale, df, interaction, ctx)
    RF, finfo = _fc_resid(transform_fc(fc, fc_transform), D, hemi_pair, df, interaction)
    V, k = pre["V"], pre["k"]
    RSp = _memo(ctx, sc, D, hemi_pair, ("RSp", zero, pseudocount, scale, df, interaction),
                lambda: _take(RS, pre["idx"], V))
    r = _rowcorr(RSp, _take(RF, pre["idx"], V), V, k)
    v, p = _finish(r, k, min_neighbours, _r_p(r, k - 2))
    meta = {"k": k, "df_t": k - 2, "spline_df": df, "zero": pre["info"], "fc_transform": fc_transform,
            "sc_fit": {kk: sinfo[kk] for kk in ("knots", "interaction_used", "rank", "p", "n")},
            "fc_fit": {kk: finfo[kk] for kk in ("knots", "interaction_used", "p", "n")},
            "resid_sc": RS, "resid_fc": RF}
    return RegionalResult(v, p, meta)


def dR2_insample(sc, fc, D, hemi_pair=None, baseline="linear", df=5, interaction="full", zero="mask",
                 pseudocount=None, scale=None, fc_transform="none", min_neighbours=5, ctx=None):
    """Per-node in-sample ΔR² of FC ~ baseline vs FC ~ baseline + log SC (one-sided F(1, k - p0 - 1)).

    baseline='linear' -> [1, D]; ΔR² = partial_r² (1 - r_FD²) and the F-test equals the partial-correlation t-test.
    baseline='spline' -> per-node geometry design columns (global knots) + log SC.
    """
    sc, fc, D = _check(sc, fc, D)
    pre = _prep_sc(sc, D, hemi_pair, zero, pseudocount, scale, ctx)
    V, k = pre["V"], pre["k"]
    F = transform_fc(fc, fc_transform)
    Fp = _take(F, pre["idx"], V)
    if baseline == "linear":
        pc = partial_corr_distance(sc, fc, D, hemi_pair, zero, pseudocount, scale, fc_transform, min_neighbours, ctx)
        v = pc.values ** 2 * (1 - pc.meta["r_fd"] ** 2)
        return RegionalResult(v, pc.pvalues, {"k": k, "baseline": "linear", "partial_r": pc.values})
    if baseline != "spline":
        raise ValueError(baseline)
    N = sc.shape[0]
    iu = np.triu_indices(N, 1)
    _, info = geometry_design(D[iu], None if hemi_pair is None else hemi_pair[iu], df, None, interaction)
    Xall, _ = geometry_design(D.ravel(), None if hemi_pair is None else np.asarray(hemi_pair).ravel(), df,
                              info["knots"], info["interaction_used"], min_between=0)
    X0 = np.stack([_take(Xall[:, c].reshape(N, N), pre["idx"], V) for c in range(Xall.shape[1])], -1)
    X0[..., 0] = V
    # pre-specified hemisphere-interaction fallback applied PER NODE (same rule as the global fits): with few
    # between-hemisphere neighbours the h·ns(D) (and h) columns are dropped by exact zeroing, so the numerical
    # rank — and hence the F-test df — does not depend on an SVD tolerance.
    used_node = np.array(["none"] * N, dtype=object)
    if hemi_pair is not None and info["interaction_used"] != "none":
        q = info["df"]
        hp_p = _take(np.asarray(hemi_pair, float), pre["idx"], V)
        for i in range(N):
            u = _interaction_rule(hp_p[i][V[i]], interaction, q)
            used_node[i] = u
            if u in ("intercept", "none") and info["interaction_used"] == "full":
                X0[i, :, 2 + q:] = 0.0
            if u == "none":
                X0[i, :, 1 + q] = 0.0
    X1 = np.concatenate([X0, pre["Lp"][..., None]], -1)
    o0, o1 = _batched_ols(X0, Fp, V), _batched_ols(X1, Fp, V)
    with np.errstate(invalid="ignore", divide="ignore"):
        v = (o0["rss"] - o1["rss"]) / o0["sst"]
        dfe = k - o1["rank"]
        Fst = (o0["rss"] - o1["rss"]) / (o1["rss"] / dfe)
        p = stats.f.sf(Fst, 1, np.where(dfe >= 1, dfe, np.nan))
    v, p = _finish(v, np.where(dfe >= 2, k, 0), min_neighbours, p)
    return RegionalResult(v, p, {"k": k, "baseline": "spline", "df_resid": dfe, "interaction_used_node": used_node})


def _block_folds(D, n_folds):
    """Deterministic spatial blocks: farthest-point seeds (start = most peripheral node), nearest-seed assignment."""
    seeds = [int(np.argmax(D.sum(1)))]
    dmin = D[seeds[0]].copy()
    for _ in range(n_folds - 1):
        s = int(np.argmax(dmin))
        seeds.append(s)
        dmin = np.minimum(dmin, D[s])
    return np.argmin(D[:, seeds], axis=1)


def dR2_cv(sc, fc, D, hemi_pair=None, radius_mm=20.0, zero="mask", pseudocount=None, scale=None,
           fc_transform="none", min_neighbours=5, min_train_frac=0.5, ctx=None):
    """Per-node leave-neighbours-out cross-validated ΔR² (FC ~ [1, D] vs FC ~ [1, D, log SC]).

    For node i and each held-out target j, both models are fitted on the targets l with D[j, l] > ``radius_mm``
    (j and its spatial neighbours are left out), and FC_ij is predicted.  ΔR²_cv = (SSE0 - SSE1) / SST over the
    targets whose training set has >= 4 points.  Nodes where fewer than ``min_train_frac`` of targets are usable
    -> NaN.  No p-value: "ΔR²_cv > 0" is a decision rule, not a calibrated test (pvalues = None).
    """
    sc, fc, D = _check(sc, fc, D)
    pre = _prep_sc(sc, D, hemi_pair, zero, pseudocount, scale, ctx)
    F = transform_fc(fc, fc_transform)
    N = sc.shape[0]
    idx, V = pre["idx"], pre["V"]
    K = idx.shape[1]
    y_all = _take(F, idx, V)
    X1_all = np.stack([V.astype(float), pre["Dp"], pre["Lp"]], -1)   # (N,K,3); model 0 = first two columns
    out = np.full(N, np.nan)
    used = np.zeros(N)
    step = max(1, int(2e7 // max(K * K * 9, 1)))
    for c0 in range(0, N, step):
        sl = slice(c0, min(N, c0 + step))
        ii = idx[sl]
        Vc = V[sl]
        Dt = D[ii[:, :, None], ii[:, None, :]]                       # (n,K,K) target-target distances
        W = ((Dt > radius_mm) & Vc[:, :, None] & Vc[:, None, :]).astype(float)
        ok = (W.sum(2) >= 4) & Vc
        y = y_all[sl]
        sse = []
        for p_ in (2, 3):
            X = X1_all[sl][..., :p_]
            n_, K_ = X.shape[:2]
            XX = (X[..., :, None] * X[..., None, :]).reshape(n_, K_, p_ * p_)
            XtWX = (W @ XX).reshape(n_, K_, p_, p_)
            XtWy = W @ (X * y[..., None])
            beta = (np.linalg.pinv(XtWX, hermitian=True) @ XtWy[..., None])[..., 0]
            pred = (X * beta).sum(-1)
            sse.append((((y - pred) ** 2) * ok).sum(1))
        kk = Vc.sum(1)
        ym = (y * Vc).sum(1) / np.maximum(kk, 1)
        sst = (((y - ym[:, None]) ** 2) * ok).sum(1)
        u = ok.sum(1) / np.maximum(kk, 1)
        used[sl] = u
        with np.errstate(invalid="ignore", divide="ignore"):
            v = (sse[0] - sse[1]) / sst
        out[sl] = np.where((kk >= min_neighbours) & (u >= min_train_frac), v, np.nan)
    return RegionalResult(out, None, {"k": pre["k"], "radius_mm": radius_mm, "usable_frac": used,
                                      "note": "no calibrated test; sign rule only"})


def vr_r2(sc, fc, D, hemi_pair=None, length_transform="inverse", fc_transform="none", ctx=None):
    """Vázquez-Rodríguez-style multilinear model per node over all j != i: FC ~ 1 + D + SPL + COM.

    Returns adjusted R²; p = overall F(3, k - 4) (shown in the pilot to be invalid as SFC inference).
    SPL: ``path_length(sc, length_transform)``; COM: ``communicability(sc)``."""
    sc, fc, D = _check(sc, fc, D)
    N = sc.shape[0]
    SPL, COM = _vr_features(sc, D, hemi_pair, length_transform, ctx)
    idx, V, k = _offdiag_pack(N)
    X = np.stack([V.astype(float), _take(D, idx, V), _take(SPL, idx, V), _take(COM, idx, V)], -1)
    y = _take(transform_fc(fc, fc_transform), idx, V)
    o = _batched_ols(X, y, V)
    p_ = o["rank"]
    with np.errstate(invalid="ignore", divide="ignore"):
        adj = 1 - (o["rss"] / (k - p_)) / (o["sst"] / (k - 1))
        Fst = ((o["sst"] - o["rss"]) / (p_ - 1)) / (o["rss"] / (k - p_))
        p = stats.f.sf(Fst, p_ - 1, k - p_)
    return RegionalResult(adj, p, {"k": k, "length_transform": length_transform, "rank": p_})


def vr_dR2_spline(sc, fc, D, hemi_pair=None, df=5, interaction="full", length_transform="inverse",
                  fc_transform="none", ctx=None):
    """Increment in adjusted R² of [geometry design] + SPL + COM over the geometry design alone (per node, all j).

    p = partial F(2, k - p1).  Pilot: this parametric p is invalid; use with a validated rewiring null."""
    sc, fc, D = _check(sc, fc, D)
    N = sc.shape[0]
    SPL, COM = _vr_features(sc, D, hemi_pair, length_transform, ctx)
    idx, V, k = _offdiag_pack(N)
    G, ginfo = _vr_geometry_cols(D, hemi_pair, df, interaction)
    one = V.astype(float)[..., None]
    X0 = np.concatenate([one, G], -1)
    X1 = np.concatenate([X0, _take(SPL, idx, V)[..., None], _take(COM, idx, V)[..., None]], -1)
    y = _take(transform_fc(fc, fc_transform), idx, V)
    o0, o1 = _batched_ols(X0, y, V), _batched_ols(X1, y, V)
    p0, p1 = o0["rank"], o1["rank"]
    with np.errstate(invalid="ignore", divide="ignore"):
        a0 = 1 - (o0["rss"] / (k - p0)) / (o0["sst"] / (k - 1))
        a1 = 1 - (o1["rss"] / (k - p1)) / (o1["sst"] / (k - 1))
        q = p1 - p0
        Fst = ((o0["rss"] - o1["rss"]) / q) / (o1["rss"] / (k - p1))
        p = stats.f.sf(Fst, np.where(q > 0, q, np.nan), k - p1)
    return RegionalResult(a1 - a0, p, {"k": k, "spline_df": df, "interaction_used": ginfo["interaction_used"],
                                       "parametric_p_note": "invalid in pilot; use rewiring null"})


# ============================================================================ global estimators
def _upper(sc, mask):
    iu = np.triu_indices(sc.shape[0], 1)
    m = mask[iu]
    return iu, m


def _pearson(a, b):
    a = a - a.mean()
    b = b - b.mean()
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))


def g_raw_pearson_nonzero(sc, fc, D=None, hemi_pair=None, ctx=None):
    """Repository ``global_coupling``: Pearson(log10 SC, FC) over upper-triangle SC > 0 edges; t-test n - 2."""
    sc, fc, D = _check(sc, fc, D)
    L, mask, _ = transform_sc(sc, "mask")
    iu, m = _upper(sc, mask)
    r = _pearson(L[iu][m], fc[iu][m])
    return GlobalResult(r, float(_r_p(r, m.sum() - 2)), {"n": int(m.sum())})


def g_raw_spearman_nonzero(sc, fc, D=None, hemi_pair=None, ctx=None):
    sc, fc, D = _check(sc, fc, D)
    L, mask, _ = transform_sc(sc, "mask")
    iu, m = _upper(sc, mask)
    r = _pearson(stats.rankdata(L[iu][m]), stats.rankdata(fc[iu][m]))
    return GlobalResult(r, float(_r_p(r, m.sum() - 2)), {"n": int(m.sum())})


def g_raw_pearson_all(sc, fc, D=None, hemi_pair=None, zero="pseudocount", pseudocount=None, scale=None, ctx=None):
    sc, fc, D = _check(sc, fc, D)
    L, mask, info = transform_sc(sc, zero, pseudocount, scale)
    iu, m = _upper(sc, mask)
    r = _pearson(L[iu][m], fc[iu][m])
    return GlobalResult(r, float(_r_p(r, m.sum() - 2)), {"n": int(m.sum()), **info})


def g_partial_corr_distance(sc, fc, D, hemi_pair=None, zero="mask", fc_transform="none", ctx=None):
    """Partial correlation of log SC and FC given linear D over the used upper-triangle pairs; t-test n - 3."""
    sc, fc, D = _check(sc, fc, D)
    L, mask, _ = transform_sc(sc, zero)
    iu, m = _upper(sc, mask)
    s, f, d = L[iu][m], transform_fc(fc, fc_transform)[iu][m], D[iu][m]
    pr = float(_partial(_pearson(s, f), _pearson(s, d), _pearson(f, d)))
    return GlobalResult(pr, float(_r_p(pr, m.sum() - 3)),
                        {"n": int(m.sum()), "r_sf": _pearson(s, f), "r_sd": _pearson(s, d), "r_fd": _pearson(f, d)})


def g_gsfc_spline(sc, fc, D, hemi_pair=None, df=5, zero="mask", pseudocount=None, scale=None,
                  fc_transform="fisher", interaction="full", ctx=None):
    """Whole-matrix gSFC: Pearson of the SC and FC geometry residuals over the used upper-triangle pairs; t n - 2."""
    sc, fc, D = _check(sc, fc, D)
    _, mask, _ = transform_sc(sc, zero, pseudocount, scale)
    RS, _ = _sc_resid(sc, D, hemi_pair, zero, pseudocount, scale, df, interaction, ctx)
    RF, _ = _fc_resid(transform_fc(fc, fc_transform), D, hemi_pair, df, interaction)
    iu, m = _upper(sc, mask)
    r = _pearson(RS[iu][m], RF[iu][m])
    return GlobalResult(r, float(_r_p(r, m.sum() - 2)), {"n": int(m.sum())})


def g_dR2_insample(sc, fc, D, hemi_pair=None, df=5, zero="mask", fc_transform="fisher", interaction="full", ctx=None):
    """FC ~ geometry design vs + log SC over the used upper-triangle pairs: ΔR² and F(1, n - p - 1) p."""
    sc, fc, D = _check(sc, fc, D)
    L, mask, _ = transform_sc(sc, zero)
    iu, m = _upper(sc, mask)
    f = transform_fc(fc, fc_transform)[iu][m]
    X0, info = geometry_design(D[iu][m], None if hemi_pair is None else hemi_pair[iu][m], df, None, interaction)
    X1 = np.column_stack([X0, L[iu][m]])
    rss = []
    for X in (X0, X1):
        b, *_ = np.linalg.lstsq(X, f, rcond=None)
        rss.append(((f - X @ b) ** 2).sum())
    sst = ((f - f.mean()) ** 2).sum()
    n, p1 = f.size, np.linalg.matrix_rank(X1)
    Fst = (rss[0] - rss[1]) / (rss[1] / (n - p1))
    return GlobalResult(float((rss[0] - rss[1]) / sst), float(stats.f.sf(Fst, 1, n - p1)),
                        {"n": n, "p1": int(p1), "interaction_used": info["interaction_used"]})


def g_dR2_cv(sc, fc, D, hemi_pair=None, df=5, zero="mask", fc_transform="fisher", interaction="full",
             n_folds=10, ctx=None):
    """Leave-spatial-block-out ΔR²: nodes split into ``n_folds`` deterministic spatial blocks; for block b the test
    edges are those with an endpoint in b and training edges those with no endpoint in b.  No p-value."""
    sc, fc, D = _check(sc, fc, D)
    L, mask, _ = transform_sc(sc, zero)
    iu, m = _upper(sc, mask)
    ei, ej = iu[0][m], iu[1][m]
    f = transform_fc(fc, fc_transform)[iu][m]
    hp = None if hemi_pair is None else hemi_pair[iu][m]
    X0, info = geometry_design(D[iu][m], hp, df, None, interaction)
    X1 = np.column_stack([X0, L[iu][m]])
    blk = _block_folds(D, n_folds)
    sse0 = sse1 = sst = 0.0
    for b in range(n_folds):
        te = (blk[ei] == b) | (blk[ej] == b)
        tr = ~te
        if te.sum() == 0 or tr.sum() < X1.shape[1] + 2:
            continue
        b0 = np.linalg.lstsq(X0[tr], f[tr], rcond=None)[0]
        b1 = np.linalg.lstsq(X1[tr], f[tr], rcond=None)[0]
        sse0 += ((f[te] - X0[te] @ b0) ** 2).sum()
        sse1 += ((f[te] - X1[te] @ b1) ** 2).sum()
        sst += ((f[te] - f[tr].mean()) ** 2).sum()
    return GlobalResult(float((sse0 - sse1) / sst), None, {"n": int(f.size), "n_folds": n_folds,
                                                         "note": "no calibrated test"})


def g_vr_r2(sc, fc, D, hemi_pair=None, length_transform="inverse", fc_transform="none", ctx=None):
    """Whole-matrix VR model over all upper-triangle pairs: adjusted R² of FC ~ 1 + D + SPL + COM; F(3, n - 4)."""
    sc, fc, D = _check(sc, fc, D)
    SPL, COM = _vr_features(sc, D, hemi_pair, length_transform, ctx)
    iu = np.triu_indices(sc.shape[0], 1)
    f = transform_fc(fc, fc_transform)[iu]
    X = np.column_stack([np.ones(f.size), D[iu], SPL[iu], COM[iu]])
    b, *_ = np.linalg.lstsq(X, f, rcond=None)
    rss = ((f - X @ b) ** 2).sum()
    sst = ((f - f.mean()) ** 2).sum()
    n, p_ = f.size, 4
    adj = 1 - (rss / (n - p_)) / (sst / (n - 1))
    Fst = ((sst - rss) / 3) / (rss / (n - p_))
    return GlobalResult(float(adj), float(stats.f.sf(Fst, 3, n - p_)), {"n": n})


def g_vr_dR2_spline(sc, fc, D, hemi_pair=None, df=5, interaction="full", length_transform="inverse",
                    fc_transform="none", ctx=None):
    """Whole-matrix increment in adjusted R² of geometry design + SPL + COM over the geometry design; F(2, n - p1)."""
    sc, fc, D = _check(sc, fc, D)
    SPL, COM = _vr_features(sc, D, hemi_pair, length_transform, ctx)
    iu = np.triu_indices(sc.shape[0], 1)
    f = transform_fc(fc, fc_transform)[iu]
    X0, _ = geometry_design(D[iu], None if hemi_pair is None else hemi_pair[iu], df, None, interaction)
    X1 = np.column_stack([X0, SPL[iu], COM[iu]])
    rss = []
    for X in (X0, X1):
        b, *_ = np.linalg.lstsq(X, f, rcond=None)
        rss.append(((f - X @ b) ** 2).sum())
    sst = ((f - f.mean()) ** 2).sum()
    n = f.size
    p0, p1 = np.linalg.matrix_rank(X0), np.linalg.matrix_rank(X1)
    a0 = 1 - (rss[0] / (n - p0)) / (sst / (n - 1))
    a1 = 1 - (rss[1] / (n - p1)) / (sst / (n - 1))
    Fst = ((rss[0] - rss[1]) / (p1 - p0)) / (rss[1] / (n - p1))
    return GlobalResult(float(a1 - a0), float(stats.f.sf(Fst, p1 - p0, n - p1)), {"n": n})


# ============================================================================ registries
@dataclass(frozen=True)
class EstimatorSpec:
    fn: Callable
    sided: str               # 'two' (correlation-type) or 'greater' (R²-type)
    parametric: bool         # returns a parametric p-value
    kwargs: tuple = ()       # fixed keyword overrides (name, value) pairs
    uses_sc_topology_only: bool = False

    def __call__(self, sc, fc, D, hemi_pair=None, **kw):
        return self.fn(sc, fc, D, hemi_pair, **{**dict(self.kwargs), **kw})


REGIONAL = {
    "raw_pearson_nonzero": EstimatorSpec(raw_pearson_nonzero, "two", True),
    "raw_spearman_nonzero": EstimatorSpec(raw_spearman_nonzero, "two", True),
    "raw_pearson_all": EstimatorSpec(raw_pearson_all, "two", True),
    "partial_corr_distance": EstimatorSpec(partial_corr_distance, "two", True),
    "gsfc_spline": EstimatorSpec(gsfc_spline, "two", True),
    "gsfc_spline_log1p": EstimatorSpec(gsfc_spline, "two", True, (("zero", "log1p"),)),
    "dR2_insample": EstimatorSpec(dR2_insample, "greater", True),
    "dR2_cv": EstimatorSpec(dR2_cv, "greater", False),
    "vr_r2": EstimatorSpec(vr_r2, "greater", True),
    "vr_dR2_spline": EstimatorSpec(vr_dR2_spline, "greater", True),
}

GLOBAL = {
    "g_raw_pearson_nonzero": EstimatorSpec(g_raw_pearson_nonzero, "two", True),
    "g_raw_spearman_nonzero": EstimatorSpec(g_raw_spearman_nonzero, "two", True),
    "g_raw_pearson_all": EstimatorSpec(g_raw_pearson_all, "two", True),
    "g_partial_corr_distance": EstimatorSpec(g_partial_corr_distance, "two", True),
    "g_gsfc_spline": EstimatorSpec(g_gsfc_spline, "two", True),
    "g_dR2_insample": EstimatorSpec(g_dR2_insample, "greater", True),
    "g_dR2_cv": EstimatorSpec(g_dR2_cv, "greater", False),
    "g_vr_r2": EstimatorSpec(g_vr_r2, "greater", True),
    "g_vr_dR2_spline": EstimatorSpec(g_vr_dR2_spline, "greater", True),
}

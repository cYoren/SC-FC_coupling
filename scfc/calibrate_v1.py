"""scfc.calibrate_v1 — benchmark-v1 geometry (real Schaefer centroids + Sydnor S-A axis) and calibration of
G1/G2 to the EXPLORATION subjects of one dataset (never confirmatory; the loaders enforce the firewall).

Calibrated quantities (targets are subject means over exploration subjects):
  SC  density, mean edge length, interhemispheric edge fraction, SD log degree (EDR existence; existing
      G1/G2 ``calibrate`` bisection), empirical log-weight–distance curve per hemisphere stratum (piecewise linear),
      node weight fitness SD (additive node effects, least squares), standardised residual quantile function and
      residual SD (``w_model='empirical'``).
  FC  exponential-plus-floor distance kernel with between-hemisphere multiplier, structured (non-distance)
      residual variance via an SC-independent network input component, and sampling noise (effective T, from
      split-half (MICA) or run-pair (Domhof) Fisher-z differences).
  g_cal  coupling strength at which the simulated mean regional gSFC equals the empirical exploration mean.
"""
from __future__ import annotations

import json
from dataclasses import asdict, replace

import numpy as np
from scipy import optimize, stats
from scipy.spatial.distance import cdist

from . import estimators as E
from . import simulate as S

IU_CACHE = {}


def _iu(n):
    if n not in IU_CACHE:
        IU_CACHE[n] = np.triu_indices(n, 1)
    return IU_CACHE[n]


# ============================================================================ geometry
def _nodes(n):
    import pandas as pd
    from importlib.resources import files
    return pd.read_csv(files("scfc.data") / f"schaefer{n}_nodes.csv")


def sphere_from_fsa5_centroids(xyz, hemi):
    """Approximate fsaverage5 sphere coordinates: nearest mid-thickness ((pial+white)/2) vertex of the parcel's
    fsaverage5 surface centroid, taken on the sphere and normalised.  Used where no projected-atlas sphere
    centroids exist (Schaefer 100/400)."""
    from nilearn import datasets, surface
    fs = datasets.fetch_surf_fsaverage("fsaverage5")
    out = np.zeros((len(hemi), 3))
    for h, pial, white, sph in (("L", fs.pial_left, fs.white_left, fs.sphere_left),
                                ("R", fs.pial_right, fs.white_right, fs.sphere_right)):
        mid = (surface.load_surf_mesh(pial).coordinates + surface.load_surf_mesh(white).coordinates) / 2
        sc = surface.load_surf_mesh(sph).coordinates
        ix = np.flatnonzero(np.asarray(hemi) == h)
        nn = cdist(xyz[ix], mid).argmin(1)
        v = sc[nn]
        out[ix] = v / np.linalg.norm(v, axis=1, keepdims=True)
    return out


def load_sa_axis_csv(path, labels):
    import pandas as pd
    sa = pd.read_csv(path)
    if list(sa["label"]) != list(labels):
        raise ValueError("S-A axis label order differs from geometry labels")
    r = sa["sa_axis_rank"].to_numpy(float)
    return (r - 1) / (len(r) - 1), sa["sa_axis_value"].to_numpy(float)


def real_geometry(n, npz_path, sa_csv):
    """Schaefer-n geometry.  n = 200: npz volumetric 1 mm centroids and projected sphere centroids; S-A axis =
    Sydnor 2021 ranks scaled to [0, 1].  n = 100/400: 1 mm centroids from the package node table, sphere from
    ``sphere_from_fsa5_centroids`` and the S-A axis transferred from the nearest Schaefer-200 centroid in the
    same hemisphere (approximation; re-ranked)."""
    z = np.load(npz_path, allow_pickle=False)
    labels200 = [str(x) for x in z["labels"]]
    sa200, _ = load_sa_axis_csv(sa_csv, labels200)
    if n == 200:
        g = S.geometry_from_arrays(z["centroids"], z["hemi"].astype(str), sa_axis=sa200, sphere=z["sphere"],
                                   labels=labels200, name="schaefer200_real")
        g.meta["sa_axis"] = "sydnor2021_rank01"
        return g
    nd = _nodes(n)
    xyz = nd[["x_1mm", "y_1mm", "z_1mm"]].to_numpy(float)
    hemi = nd["hemi"].astype(str).to_numpy()
    c200, h200 = z["centroids"], z["hemi"].astype(str)
    sa = np.zeros(n)
    for h in ("L", "R"):
        ix, jx = np.flatnonzero(hemi == h), np.flatnonzero(h200 == h)
        sa[ix] = sa200[jx[cdist(xyz[ix], c200[jx]).argmin(1)]]
    sa = (stats.rankdata(sa, method="ordinal") - 1) / (n - 1)
    sph = sphere_from_fsa5_centroids(nd[["x_fsa5", "y_fsa5", "z_fsa5"]].to_numpy(float), hemi)
    g = S.geometry_from_arrays(xyz, hemi, sa_axis=sa, sphere=sph, labels=list(nd["label"]),
                               name=f"schaefer{n}_real")
    g.meta["sa_axis"] = "sydnor2021_nearest200_transfer"
    return g


# ============================================================================ SC weight model
def fit_weight_model(scs, geom, n_knots=24, bw=6.0):
    """Empirical log-weight model on existing edges (subject-mean-centred log w):
    f(D, h) by Gaussian-kernel smoothing (bandwidth ``bw`` mm) evaluated at quantile knots, per stratum;
    node effects s by least squares r_ij = s_i + s_j; residual e = r - s_i - s_j.  Returns a dict of G-params
    plus diagnostics."""
    N = geom.n
    iu = _iu(N)
    d_all, h_all, r_all = [], [], []
    for sc in scs:
        w = sc[iu]
        m = w > 0
        lw = np.log(w[m])
        d_all.append(geom.D[iu][m]); h_all.append(geom.hemi_pair[iu][m]); r_all.append(lw - lw.mean())
    d, h, lw = map(np.concatenate, (d_all, h_all, r_all))
    knots = np.unique(np.quantile(d, np.linspace(0, 1, n_knots)))
    curves = {}
    for s in (0, 1):
        ds, ys = d[h == s], lw[h == s]
        vals = np.empty(knots.size)
        for k, x in enumerate(knots):
            wk = np.exp(-0.5 * ((ds - x) / bw) ** 2)
            if wk.sum() < 50:                    # outside the stratum's support: nearest supported value
                vals[k] = np.nan
            else:
                vals[k] = (wk * ys).sum() / wk.sum()
        ok = np.isfinite(vals)
        vals[~ok] = np.interp(knots[~ok], knots[ok], vals[ok])
        curves[s] = vals
    s_sd, e_all, s_maps = [], [], []
    for sc in scs:
        w = sc[iu]
        m = w > 0
        lw = np.log(w[m]); lw = lw - lw.mean()
        ii, jj = iu[0][m], iu[1][m]
        dd, hh = geom.D[ii, jj], geom.hemi_pair[ii, jj]
        f = np.where(hh == 1, np.interp(dd, knots, curves[1]), np.interp(dd, knots, curves[0]))
        r = lw - f
        A = np.zeros((N, N)); A[ii, jj] = 1; A[jj, ii] = 1
        b = np.bincount(ii, r, N) + np.bincount(jj, r, N)
        s = np.linalg.lstsq(np.diag(A.sum(1)) + A, b, rcond=None)[0]
        e = r - s[ii] - s[jj]
        s_sd.append(s.std()); e_all.append(e); s_maps.append(s)
    e = np.concatenate(e_all)
    sig = float(e.std())
    q = np.quantile(e / sig, np.linspace(0, 1, 201))
    S_ = np.array(s_maps)
    mean_s = S_.mean(0)
    rel = float(np.mean([np.corrcoef(S_[a], S_[b])[0, 1] for a in range(len(scs)) for b in range(a)]))
    return {"w_model": "empirical", "w_knots_d": tuple(map(float, knots)),
            "w_knots_intra": tuple(map(float, curves[0])), "w_knots_inter": tuple(map(float, curves[1])),
            "w_resid_q": tuple(map(float, q)), "sigma_w": sig, "sigma_str": float(np.mean(s_sd))}, {
            "node_effect_between_subject_r": rel, "node_effect_sa_spearman": float(stats.spearmanr(mean_s, geom.sa_axis)[0]),
            "resid_skew": float(stats.skew(e)), "resid_kurtosis": float(stats.kurtosis(e))}


# ============================================================================ FC targets
def _fz(r):
    return np.arctanh(np.clip(r, -0.999999, 0.999999))


def fit_exp_floor(fc, geom):
    """FC_ij ≈ a exp(-D/λ)·(c between hemispheres, 1 within) + f.  Returns params and residual variance."""
    iu = _iu(geom.n)
    f, d, h = fc[iu], geom.D[iu], geom.hemi_pair[iu]

    def model(X, a, l, b, c):
        return a * np.exp(-X[0] / l) * np.where(X[1] == 1, c, 1.0) + b
    p, _ = optimize.curve_fit(model, (d, h), f, p0=(0.5, 20, 0.2, 0.9), bounds=([0, 1, -0.5, 0], [1, 300, 1, 1]))
    res = f - model((d, h), *p)
    return {"a": float(p[0]), "lam": float(p[1]), "floor": float(p[2]), "c": float(p[3]),
            "resid_var": float(res.var()), "r2": float(1 - res.var() / f.var())}


def fc_noise_var_pairs(pairs, geom, scale=1.0):
    """Mean over pairs of Var(z1 - z2)/2 (per-half noise variance of Fisher z), times ``scale`` (e.g. 1/2 for a
    full series from halves, 1/4 for 4-run concatenation)."""
    iu = _iu(geom.n)
    return float(np.mean([np.var(_fz(a[iu]) - _fz(b[iu])) / 2 for a, b in pairs]) * scale)


def fc_targets_dataset(fcs, geom, noise_var_z):
    fits = [fit_exp_floor(f, geom) for f in fcs]
    t = {k: float(np.mean([x[k] for x in fits])) for k in fits[0]}
    # structured residual variance in r units: residual minus sampling noise (delta method var(r) ≈ (1-ρ²)² var(z))
    iu = _iu(geom.n)
    att = float(np.mean([np.mean((1 - f[iu] ** 2) ** 2) for f in fcs]))
    t["noise_var_z"] = noise_var_z
    t["noise_var_r"] = noise_var_z * att
    t["struct_var_r"] = max(t["resid_var"] - t["noise_var_r"], 0.0)
    return t, fits


def calibrate_fc_population(geom, tgt, rng, scale=1.0, net_k=10, net_ell=40.0, n_draw=6):
    """Find (alpha, sigma_k, k_floor, interhemi_input, net_gamma) such that the exp-floor fit of the population
    input correlation (averaged over network draws, common random numbers) matches the dataset targets
    (a, lam, floor, c, struct_var).  ``scale`` = 1 + meas_noise² for G2 (population FC = Σ_in / scale)."""
    nets = [S.network_component(geom, np.random.default_rng([int(rng.integers(1 << 31)), k]), net_k, net_ell)
            for k in range(n_draw)]
    iu = _iu(geom.n)
    hp = geom.hemi_pair[iu]

    def unpack(x):
        tot, fr, lam, c, gm = x
        return tot * fr, lam, tot * (1 - fr), c, gm

    def fit_pop(x):
        a, lam, fl, c, gm = unpack(x)
        Q0 = S.input_covariance(geom, a, lam, c, "exp_floor", fl)
        fs = []
        for C in nets:
            Q = ((1 - gm) * Q0 + gm * C) / scale
            np.fill_diagonal(Q, 1.0)
            fs.append(fit_exp_floor(Q, geom))
        return {k: np.mean([f[k] for f in fs]) for k in fs[0]}

    tv = np.array([tgt["a"], tgt["lam"], tgt["floor"], tgt["c"], tgt["struct_var_r"]])
    sc_ = np.array([0.02, 5.0, 0.02, 0.05, 0.002])

    def resid(x):
        f = fit_pop(x)
        return (np.array([f["a"], f["lam"], f["floor"], f["c"], f["resid_var"]]) - tv) / sc_
    tot0 = min((tgt["a"] + tgt["floor"]) * scale, 0.95)
    x0 = np.array([tot0, tgt["a"] / (tgt["a"] + tgt["floor"]), min(tgt["lam"], 250.0), min(tgt["c"], 0.99), 0.3])
    lo = [0.05, 0.0, 1.0, 0.0, 0.0]
    hi = [0.98, 1.0, 300.0, 1.0, 0.95]
    sol = optimize.least_squares(resid, x0, bounds=(lo, hi), diff_step=0.02, max_nfev=150)
    a, lam, fl, c, gm = unpack(sol.x)
    fit = fit_pop(sol.x)
    return {"fc_kernel": "exp_floor", "alpha": float(a), "sigma_k": float(lam), "k_floor": float(fl),
            "interhemi_input": float(c), "net_gamma": float(gm), "net_k": int(net_k), "net_ell": float(net_ell)}, \
        {"pop_fit": {k: float(v) for k, v in fit.items()}, "targets": {k: float(v) for k, v in zip(
            ["a", "lam", "floor", "c", "struct_var_r"], tv)}, "cost": float(sol.cost)}


def sim_noise_var(gen, geom, rng, n_pair=3):
    """Per-edge Fisher-z sampling-noise variance of a generator's FC at g = 0: two FC samples sharing the
    same SC and the same network draw (same seed for the input stage is not possible in general, so the
    population matrix is held fixed by re-using the generator's RNG state for the input draw)."""
    iu = _iu(geom.n)
    v = []
    for k in range(n_pair):
        s = int(rng.integers(1 << 31))
        r0 = np.random.default_rng([s, 0])
        sc = S.g1_sc(geom, gen.params, r0)[0] if gen.name == "G1" else S.g2_sc(geom, gen.params, r0)
        # identical input-stage draws: same seed prefix; time-series noise differs via a second generator
        f1 = _fc_with_split_seed(gen, geom, sc, s, 1)
        f2 = _fc_with_split_seed(gen, geom, sc, s, 2)
        v.append(np.var(_fz(f1[iu]) - _fz(f2[iu])) / 2)
    return float(np.mean(v))


class _SplitRNG:
    """RNG proxy: the first call (the network-component draw in fc_input_cov) comes from a fixed stream; all
    later calls from a second stream.  Gives two FC samples with the same population matrix."""

    def __init__(self, s, k):
        self.a = np.random.default_rng([s, 99])
        self.b = np.random.default_rng([s, 100 + k])
        self.first = True

    def standard_normal(self, *a, **kw):
        if self.first:
            self.first = False
            return self.a.standard_normal(*a, **kw)
        return self.b.standard_normal(*a, **kw)

    def __getattr__(self, name):
        return getattr(self.b, name)


def _fc_with_split_seed(gen, geom, sc, s, k):
    p = gen.params
    r = _SplitRNG(s, k)
    if not getattr(p, "net_gamma", 0) > 0:
        r.first = False
    if gen.name == "G1":
        return S.g1_fc_ou(sc, geom, p, r, 0.0)[0]
    if p.fc == "rate_hrf":
        return S.g2_fc_rate_hrf(sc, geom, p, r, 0.0)[0]
    return S.g2_fc_communicability(sc, geom, p, r, 0.0)[0]


def calibrate_T(gen, geom, target_noise_var_z, rng, T_lo=50, T_hi=8000, n_iter=9, field_name="T"):
    """Bisection on log T so that the simulated per-edge Fisher-z noise variance matches the target."""
    lo, hi = np.log(T_lo), np.log(T_hi)
    seed = int(rng.integers(1 << 31))
    for _ in range(n_iter):
        mid = 0.5 * (lo + hi)
        gen.params = replace(gen.params, **{field_name: int(round(np.exp(mid)))})
        v = sim_noise_var(gen, geom, np.random.default_rng(seed), n_pair=2)
        if v > target_noise_var_z:
            lo = mid
        else:
            hi = mid
    T = int(round(np.exp(0.5 * (lo + hi))))
    gen.params = replace(gen.params, **{field_name: T})
    return T, sim_noise_var(gen, geom, np.random.default_rng(seed + 1), n_pair=2)


# ============================================================================ effect-size calibration
def mean_gsfc(sc, fc, geom):
    v = E.gsfc_spline(sc, fc, geom.D, geom.hemi_pair, df=5).values
    return float(np.nanmean(v))


def calibrate_g(gen, geom, target, rng, n_rep=4, g_hi=0.95, n_iter=10):
    """Bisection on g so that the mean over replicates of the node-mean gSFC equals ``target`` (common
    random numbers across g).  Returns (g_cal, achieved, value at g_hi)."""
    seeds = [int(x) for x in rng.integers(1 << 31, size=n_rep)]

    def f(g):
        return float(np.mean([mean_gsfc(*(lambda r: (r.sc, r.fc))(gen.generate(geom, np.random.default_rng(s), g)),
                                        geom) for s in seeds]))
    f0, fh = f(0.0), f(g_hi)
    if target <= f0:
        return 0.0, f0, fh
    if target >= fh:
        return g_hi, fh, fh
    lo, hi = 0.0, g_hi
    for _ in range(n_iter):
        mid = 0.5 * (lo + hi)
        if f(mid) < target:
            lo = mid
        else:
            hi = mid
    g = 0.5 * (lo + hi)
    return float(g), f(g), fh


def to_jsonable(p):
    d = asdict(p) if hasattr(p, "__dataclass_fields__") else dict(p)
    return {k: (list(v) if isinstance(v, tuple) else v) for k, v in d.items()}

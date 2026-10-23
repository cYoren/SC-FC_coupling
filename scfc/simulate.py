"""scfc.simulate — synthetic SC/FC generators with an explicit SC→FC dependence parameter ``g`` (g = 0: none).

G1  Pilot generator.  SC: exponential distance rule (EDR) with exact density, optional hemisphere penalty and
    optional spatially organised hub fitness.  FC: linear Ornstein–Uhlenbeck process, exact discretisation,
    spatially autocorrelated input covariance (optional between-hemisphere attenuation); or the static kernel FC
    used in pilot scenario S1.
G2  Generative-network SC (geometry × homophily; Betzel et al. 2016 matching-index growth model, with optional
    hemisphere penalty).  FC forward model differs from G1: (a) 'rate_hrf' — nonlinear rate model with saturating
    (tanh) coupling, Euler–Maruyama integration, canonical double-gamma HRF convolution, TR sampling and i.i.d.
    measurement noise; or (b) 'communicability' — Gaussian frames with covariance Σ_geo + g·K_com.
G3  Empirical-surrogate interfaces taking real (here: synthetic stand-in) SC/FC arrays: SC rewired with fine
    length bins; FC surrogates matching the distance-dependence of FC (Shinn et al. 2023 SA-λ / SA-∞ model) and
    lag-1 temporal autocorrelation, optionally coupled to the paired SC through ``g``.

All stochastic functions take an explicit ``np.random.Generator``.  ``calibrate`` functions fit generator
parameters to exploration data (distance–SC and distance–FC decay, density, degree spread, interhemispheric
fraction, FC kernel); they are tested on synthetic data with known parameters.

The S-A-like axis of the synthetic geometry is a smooth function of position.  It is a *test axis*, not a model
of any biological gradient.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace

import numba
import numpy as np
import scipy.linalg as sla
from scipy import optimize, signal, stats
from scipy.spatial.distance import cdist

from . import nulls

__all__ = ["Geometry", "make_synthetic_geometry", "geometry_from_atlas", "geometry_from_arrays",
           "gaussian_random_field", "SimResult", "G1Params", "G1", "G2Params", "G2", "G3Params", "G3",
           "corrupt_sc", "smooth_fc", "g_map", "sc_targets", "fc_targets", "fit_fc_kernel", "fit_sa_params",
           "canonical_hrf", "GENERATORS"]


# ============================================================================ geometry
@dataclass
class Geometry:
    name: str
    centroids: np.ndarray
    hemi: np.ndarray                       # 'L' / 'R'
    D: np.ndarray
    hemi_pair: np.ndarray                  # 0 within, 1 between
    sa_axis: np.ndarray                    # S-A-like test axis in [0, 1]
    sphere: np.ndarray | None = None       # per-hemisphere sphere coordinates (spin test), or None
    labels: list | None = None
    network7: np.ndarray | None = None
    gd: np.ndarray | None = None
    meta: dict = field(default_factory=dict)

    @property
    def n(self):
        return self.D.shape[0]


def _fibonacci_sphere(n):
    i = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * i / n)
    th = np.pi * (1 + 5 ** 0.5) * i
    return np.column_stack([np.cos(th) * np.sin(phi), np.sin(th) * np.sin(phi), np.cos(phi)])


def _hemi_pair(hemi):
    h = np.asarray(hemi)
    return (h[:, None] != h[None, :]).astype(np.int64)


def make_synthetic_geometry(n=200, centre_x=34.0, radii=(30.0, 65.0, 50.0), name=None):
    """Deterministic two-hemisphere geometry: n/2 quasi-uniform points per hemisphere on ellipsoids centred at
    x = ∓centre_x (medial gap = 2·(centre_x − radii[0]) mm); RH is the mirror of LH.  Sphere coordinates are the
    unit-sphere preimages (so spin tests are exact).  S-A-like axis: rank-normalised minimum angular distance to
    three 'primary' poles (central-superior, occipital, lateral-temporal), identical in both hemispheres."""
    if n % 2:
        raise ValueError("n must be even")
    u = _fibonacci_sphere(n // 2)
    uL = u                                                       # full sphere per hemisphere (closed shell)
    xyzL = np.array([-centre_x, 0, 0]) + uL * np.asarray(radii)
    uR = uL * np.array([-1.0, 1, 1])
    xyzR = xyzL * np.array([-1.0, 1, 1])
    xyz = np.vstack([xyzL, xyzR])
    sph = np.vstack([uL, uR])
    hemi = np.array(["L"] * (n // 2) + ["R"] * (n // 2))
    poles = np.array([[-0.5, -0.1, 0.86], [0.0, -1.0, 0.0], [-0.9, -0.2, -0.3]])
    poles /= np.linalg.norm(poles, axis=1, keepdims=True)
    ang = np.arccos(np.clip(uL @ poles.T, -1, 1)).min(1)          # LH frame; RH is the mirror image
    saL = (stats.rankdata(ang) - 1) / (n // 2 - 1)
    sa = np.concatenate([saL, saL])
    D = cdist(xyz, xyz)
    return Geometry(name or f"synthetic{n}", xyz, hemi, D, _hemi_pair(hemi), sa, sphere=sph,
                    meta={"source": "make_synthetic_geometry", "centre_x": centre_x, "radii": radii})


NET_RANK = {"Vis": 0.0, "SomMot": 0.0, "DorsAttn": 0.25, "SalVentAttn": 0.5, "Limbic": 0.75, "Cont": 0.75,
            "Default": 1.0}


def geometry_from_arrays(centroids, hemi, sa_axis=None, sphere=None, labels=None, network7=None, gd=None,
                         name="custom"):
    centroids = np.asarray(centroids, float)
    hemi = np.asarray(hemi)
    if sa_axis is None:
        if network7 is None:
            raise ValueError("need sa_axis or network7")
        sa_axis = np.array([NET_RANK[x] for x in network7])
    return Geometry(name, centroids, hemi, cdist(centroids, centroids), _hemi_pair(hemi), np.asarray(sa_axis, float),
                    sphere=None if sphere is None else np.asarray(sphere, float), labels=labels,
                    network7=None if network7 is None else np.asarray(network7), gd=gd)


def geometry_from_atlas(atlas, sa_axis=None, sphere=None, name="schaefer200"):
    """Adapter for the DATA-track contract object ``scfc.atlas.get_atlas(...)`` (labels, hemi, network7,
    centroids_mni).  Uses ``scfc.geometry.euclidean``/``hemi_pair`` when importable.  Without ``sa_axis`` the
    Yeo-7 network rank is used as a placeholder S-A-like axis (pilot limitation 4; replace with the real axis)."""
    g = geometry_from_arrays(atlas.centroids_mni, atlas.hemi, sa_axis, sphere, list(atlas.labels), atlas.network7,
                             name=name)
    try:
        from . import geometry as _geo  # DATA track
        g.D = np.asarray(_geo.euclidean(atlas.centroids_mni), float)
        g.hemi_pair = np.asarray(_geo.hemi_pair(atlas.hemi), np.int64)
    except Exception:  # pragma: no cover - DATA track not present
        g.meta["note"] = "scfc.geometry unavailable; used scipy cdist"
    g.meta["sa_axis"] = "provided" if sa_axis is not None else "yeo7_rank_placeholder"
    return g


def gaussian_random_field(D, rng, ell=30.0, n=1):
    K = np.exp(-D ** 2 / (2 * ell ** 2)) + 1e-6 * np.eye(len(D))
    Lc = np.linalg.cholesky(K)
    z = Lc @ rng.standard_normal((len(D), n))
    return z[:, 0] if n == 1 else z.T


def _z(x):
    return (x - x.mean()) / x.std()


@dataclass
class SimResult:
    sc: np.ndarray
    fc: np.ndarray
    fc_pop: np.ndarray | None
    g: np.ndarray
    meta: dict = field(default_factory=dict)


def g_map(geom, kind="sa", lo=0.15, hi=0.85, rng=None):
    """Node-specific coupling map: 'sa' -> lo + (hi - lo)(1 - sa); 'random' -> same values permuted (needs rng)."""
    g = lo + (hi - lo) * (1 - geom.sa_axis)
    if kind == "random":
        if rng is None:
            raise ValueError("random map needs rng")
        g = rng.permutation(g)
    elif kind != "sa":
        raise ValueError(kind)
    return g


def _as_g(g, n):
    G = np.full(n, float(g)) if np.isscalar(g) else np.asarray(g, float)
    if G.shape != (n,):
        raise ValueError("g must be scalar or (N,)")
    if G.min() < 0 or G.max() >= 1:
        raise ValueError("need 0 <= g < 1")
    return G


# ============================================================================ G1
@dataclass
class G1Params:
    density: float = 0.15
    lam: float = 30.0                 # edge-probability length scale (mm)
    lam_w: float = 20.0               # weight decay length scale (mm)
    sigma_w: float = 1.0              # log-normal weight noise
    sigma_deg: float = 0.0            # hub fitness spread
    hubs: str = "iid"                 # 'iid' (pilot) | 'spatial' (smooth field) | 'sa' (aligned with S-A axis)
    hub_length: float = 40.0
    hub_sa_align: float = 0.8         # correlation of log-fitness with the S-A axis when hubs == 'sa'
    distance_rule: bool = True
    interhemi_logit: float = 0.0      # log multiplier of between-hemisphere edge propensity
    fc: str = "ou"                    # 'ou' | 'static'
    T: int = 1200
    dt: float = 0.72
    tau: float = 1.0
    alpha: float = 0.6                # weight of the spatial input kernel
    sigma_k: float = 25.0             # input kernel width (mm)
    interhemi_input: float = 1.0      # between-hemisphere attenuation of the input kernel (0..1)
    static_amp: float = 0.8
    static_lam: float = 40.0
    static_noise: float = 0.15
    # --- v1 calibration extensions (defaults reproduce v0.2 behaviour exactly) ---
    fc_kernel: str = "gauss"          # 'gauss' (v0.2) | 'exp_floor': (1-α-f)I + α exp(-D/σ_k)∘H + f·11ᵀ
    k_floor: float = 0.0              # constant (global) input correlation f for 'exp_floor'
    net_gamma: float = 0.0            # weight of an SC-independent bilateral 'network' input component (0 = off)
    net_k: int = 10                   # number of smooth loading fields of that component
    net_ell: float = 40.0             # length scale (mm) of the loading fields (mirrored |x| coordinates)
    w_model: str = "edr"              # 'edr' (v0.2) | 'empirical': log w = f(D,h) + s_i + s_j + σ_w·q(u)
    w_knots_d: tuple = ()             # piecewise-linear mean log-weight curve f(D): knots (mm)
    w_knots_intra: tuple = ()         # f at the knots, within-hemisphere pairs
    w_knots_inter: tuple = ()         # f at the knots, between-hemisphere pairs
    w_resid_q: tuple = ()             # standardised residual quantile function at equally spaced probabilities
    sigma_str: float = 0.0            # SD of node weight fitness s_i (spatial pattern follows `hubs`)
    w_str_norm: float = 0.0           # κ: w_ij <- w_ij (s_i s_j)^-κ after drawing (homogenises strength; 0 = off)


def _hub_field(geom, p, rng):
    if p.sigma_deg == 0:
        return np.zeros(geom.n)
    if p.hubs == "iid":
        z = rng.standard_normal(geom.n)
    elif p.hubs == "spatial":
        z = _z(gaussian_random_field(geom.D, rng, p.hub_length))
    elif p.hubs == "sa":
        a = p.hub_sa_align
        z = a * _z(geom.sa_axis) + np.sqrt(1 - a ** 2) * _z(gaussian_random_field(geom.D, rng, p.hub_length))
    else:
        raise ValueError(p.hubs)
    return p.sigma_deg * z


def _edr_select(D, hp, density, lam, logtheta, interhemi_logit, gumbel, distance_rule=True):
    N = D.shape[0]
    iu = np.triu_indices(N, 1)
    d = D[iu]
    M = int(round(density * d.size))
    logp = logtheta[iu[0]] + logtheta[iu[1]] + interhemi_logit * hp[iu]
    if distance_rule:
        logp = logp - d / lam
    sel = np.argpartition(-(logp + gumbel), M - 1)[:M]
    return iu, sel


# ============================================================================ v1 calibration extensions
def _hub_pattern(geom, p, rng, logtheta=None):
    """Unit-scale node pattern for weight fitness: logtheta/σ_deg when hubs exist, otherwise a fresh draw
    from the same `hubs` mechanism (iid / spatial GRF / S-A aligned)."""
    if logtheta is not None and p.sigma_deg > 0:
        return np.asarray(logtheta) / p.sigma_deg
    return _hub_field(geom, replace(p, sigma_deg=1.0), rng)


def _empirical_logw(geom, p, rng, ii, jj, pattern):
    """log w = f(D, h) + σ_str (z_i + z_j) + σ_w q(u); f piecewise linear (constant beyond the end knots)."""
    d = geom.D[ii, jj]
    h = geom.hemi_pair[ii, jj]
    kd = np.asarray(p.w_knots_d, float)
    mu = np.where(h == 1, np.interp(d, kd, np.asarray(p.w_knots_inter, float)),
                  np.interp(d, kd, np.asarray(p.w_knots_intra, float)))
    if not getattr(p, "distance_rule", True):    # G1 S3 'topology only': no distance dependence of weights
        mu = np.zeros_like(d)
    q = np.asarray(p.w_resid_q, float)
    e = np.interp(rng.random(d.size), np.linspace(0, 1, q.size), q)
    return mu + p.sigma_str * (pattern[ii] + pattern[jj]) + p.sigma_w * e


def _strength_normalise(sc, kappa):
    if kappa <= 0:
        return sc
    s = sc.sum(1)
    s = np.where(s > 0, s, 1.0)
    return sc * (np.outer(s, s) ** (-kappa))


def mirrored_distance(geom):
    """Distances between (|x|, y, z) coordinates: homotopic parcels are close (bilateral loading fields)."""
    c = np.asarray(geom.centroids, float).copy()
    c[:, 0] = np.abs(c[:, 0])
    return cdist(c, c)


def network_component(geom, rng, k=10, ell=40.0):
    """SC-independent structured input correlation C = corr(Z Zᵀ), Z = k smooth bilateral random fields."""
    key = (geom.name, geom.n, float(ell))
    if key not in _NET_CACHE:
        K = np.exp(-mirrored_distance(geom) ** 2 / (2 * ell ** 2))
        ev, V = np.linalg.eigh(K)
        _NET_CACHE[key] = V * np.sqrt(np.clip(ev, 0, None))
    L = _NET_CACHE[key]
    Z = L @ rng.standard_normal((geom.n, int(k)))
    return cov2corr(Z @ Z.T + 1e-6 * np.eye(geom.n))


_NET_CACHE: dict = {}


def fc_input_cov(geom, p, rng):
    """Input correlation of the FC forward models: kernel (gauss | exp_floor) mixed with the optional
    SC-independent network component (drawn from ``rng`` only when net_gamma > 0)."""
    Q = input_covariance(geom, p.alpha, p.sigma_k, p.interhemi_input, getattr(p, "fc_kernel", "gauss"),
                         getattr(p, "k_floor", 0.0))
    if getattr(p, "net_gamma", 0.0) > 0:
        Q = (1 - p.net_gamma) * Q + p.net_gamma * network_component(geom, rng, p.net_k, p.net_ell)
    return Q


def g1_sc(geom, p: G1Params, rng, logtheta=None):
    """EDR SC with exact density (Gumbel top-M). Returns (sc, logtheta)."""
    N = geom.n
    if logtheta is None:
        logtheta = _hub_field(geom, p, rng)
    m = N * (N - 1) // 2
    iu, sel = _edr_select(geom.D, geom.hemi_pair, p.density, p.lam, logtheta, p.interhemi_logit,
                          rng.gumbel(size=m), p.distance_rule)
    if p.w_model == "empirical":
        pat = _hub_pattern(geom, p, rng, logtheta) if p.sigma_str > 0 else np.zeros(N)
        w = np.exp(_empirical_logw(geom, p, rng, iu[0][sel], iu[1][sel], pat))
    else:
        w = np.exp(p.sigma_w * rng.standard_normal(sel.size))
        if p.distance_rule:
            w = w * np.exp(-geom.D[iu][sel] / p.lam_w)
    sc = np.zeros((N, N))
    sc[iu[0][sel], iu[1][sel]] = w
    sc = sc + sc.T
    if p.w_model == "empirical":
        sc = _strength_normalise(sc, p.w_str_norm)
    return sc, logtheta


def input_covariance(geom, alpha, sigma_k, interhemi_input=1.0, kernel="gauss", floor=0.0):
    """Σ_geo = (1-α) I + α exp(-D²/2σ²) ∘ H, H = 1 within / c between hemispheres (PSD by the Schur product
    theorem for 0 <= c <= 1); diagonal 1."""
    if not 0 <= interhemi_input <= 1:
        raise ValueError("interhemi_input must be in [0, 1]")
    H = np.where(geom.hemi_pair == 1, interhemi_input, 1.0)
    if kernel == "exp_floor":            # exponential (Laplace) kernel is PD in R^3; the constant is PSD
        if alpha < 0 or floor < 0 or alpha + floor > 1:
            raise ValueError("need alpha, floor >= 0 and alpha + floor <= 1")
        return (1 - alpha - floor) * np.eye(geom.n) + alpha * np.exp(-geom.D / sigma_k) * H + floor
    if kernel != "gauss":
        raise ValueError(kernel)
    return (1 - alpha) * np.eye(geom.n) + alpha * np.exp(-geom.D ** 2 / (2 * sigma_k ** 2)) * H


def _spectral_normalise(sc):
    lam = np.linalg.eigvalsh(sc)[-1] if sc.any() else 1.0
    return sc / lam


def cov2corr(C):
    s = np.sqrt(np.diag(C))
    R = C / np.outer(s, s)
    np.fill_diagonal(R, 1.0)
    return (R + R.T) / 2


def g1_fc_ou(sc, geom, p: G1Params, rng, g):
    """OU FC: dx = A x dt + dξ, A = (-I + diag(g) W)/τ, W = SC/λ_max(SC), Cov(dξ) = Σ_geo dt/τ.
    Exact discretisation x_{t+1} = Φ x_t + e_t, Φ = expm(A Δ), e_t ~ N(0, C - Φ C Φᵀ), x_0 ~ N(0, C).
    Returns (FC_sample, FC_population)."""
    N = geom.n
    G = _as_g(g, N)
    W = _spectral_normalise(sc)
    A = (-np.eye(N) + G[:, None] * W) / p.tau
    Q = fc_input_cov(geom, p, rng) / p.tau
    C = sla.solve_continuous_lyapunov(A, -Q)
    C = (C + C.T) / 2
    Phi = sla.expm(A * p.dt)
    Qd = C - Phi @ C @ Phi.T
    ev, V = np.linalg.eigh((Qd + Qd.T) / 2)
    Lq = V * np.sqrt(np.clip(ev, 0, None))
    evc, Vc = np.linalg.eigh(C)
    x = (Vc * np.sqrt(np.clip(evc, 0, None))) @ rng.standard_normal(N)
    E = rng.standard_normal((p.T, N)) @ Lq.T
    X = np.empty((p.T, N))
    PhiT = Phi.T.copy()
    for t in range(p.T):
        x = x @ PhiT + E[t]
        X[t] = x
    FC = np.corrcoef(X.T)
    np.fill_diagonal(FC, 1.0)
    return FC, cov2corr(C)


def g1_fc_static(geom, p: G1Params, rng):
    """Pilot S1 negative-control FC: tanh(amp·exp(-D/λ) + iid edge noise). No SC dependence by construction.
    With fc_kernel != 'gauss' (calibrated v1): FC = tanh(atanh(Σ_in) + iid N(0, static_noise²)), Σ_in from
    fc_input_cov (kernel + optional network component)."""
    N = geom.n
    if getattr(p, "fc_kernel", "gauss") != "gauss":
        pop = fc_input_cov(geom, p, rng)
        E = np.triu(rng.normal(0, p.static_noise, (N, N)), 1)
        FC = np.tanh(np.arctanh(np.clip(pop, -0.999999, 0.999999)) + E + E.T)
        np.fill_diagonal(FC, 1.0)
        return FC, pop
    E = np.triu(rng.normal(0, p.static_noise, (N, N)), 1)
    FC = np.tanh(p.static_amp * np.exp(-geom.D / p.static_lam) + E + E.T)
    np.fill_diagonal(FC, 1.0)
    pop = np.tanh(p.static_amp * np.exp(-geom.D / p.static_lam))
    np.fill_diagonal(pop, 1.0)
    return FC, pop


class G1:
    name = "G1"
    Params = G1Params

    def __init__(self, params: G1Params | None = None):
        self.params = params or G1Params()

    def generate(self, geom, rng, g=0.0, sc=None, **overrides):
        p = replace(self.params, **overrides)
        logtheta = None
        if sc is None:
            sc, logtheta = g1_sc(geom, p, rng)
        if p.fc == "static":
            if not (np.isscalar(g) and g == 0):
                raise ValueError("static FC has no SC dependence; use g = 0")
            fc, pop = g1_fc_static(geom, p, rng)
        else:
            fc, pop = g1_fc_ou(sc, geom, p, rng, g)
        return SimResult(sc, fc, pop, _as_g(g, geom.n), {"generator": "G1", "params": asdict(p),
                                                         "logtheta": logtheta})

    def calibrate(self, scs, fcs, geom, rng, n_iter=3):
        """Fit G1 parameters to exploration matrices (lists).  SC: density (mean), λ (matches mean edge length),
        interhemi_logit (matches interhemispheric edge fraction), σ_deg (matches SD of log degree), λ_w and σ_w
        (regression of ln w on D).  FC: α, σ_k, interhemi_input from the population-FC kernel at g = 0
        (FC_ij ≈ α exp(-D²/2σ²)·H_ij).  Matching uses common random numbers (fixed draws) so that each 1-D
        target is monotone in its parameter; coordinate-wise bisection, ``n_iter`` sweeps."""
        ts = [sc_targets(s, geom) for s in scs]
        tgt = {k: float(np.mean([t[k] for t in ts])) for k in ts[0]}
        fk = [fit_fc_kernel(f, geom) for f in fcs]
        fkm = {k: float(np.mean([t[k] for t in fk])) for k in fk[0]}
        p = replace(self.params, density=tgt["density"], lam_w=-1.0 / tgt["logw_slope"],
                    sigma_w=tgt["logw_resid_sd"], alpha=fkm["alpha"], sigma_k=fkm["sigma_k"],
                    interhemi_input=float(np.clip(fkm["interhemi"], 0, 1)), hubs="iid")
        N = geom.n
        gum = rng.gumbel(size=(4, N * (N - 1) // 2))
        zt = rng.standard_normal((4, N))

        def stats_for(q):
            out = []
            for r in range(gum.shape[0]):
                iu, sel = _edr_select(geom.D, geom.hemi_pair, q.density, q.lam, q.sigma_deg * zt[r],
                                      q.interhemi_logit, gum[r])
                A = np.zeros((N, N), bool)
                A[iu[0][sel], iu[1][sel]] = True
                A = A | A.T
                deg = A.sum(1)
                out.append((geom.D[iu][sel].mean(), geom.hemi_pair[iu][sel].mean(), np.log(deg + 1).std()))
            return np.mean(out, 0)

        def bisect(fn, lo, hi, target, increasing, it=30):
            for _ in range(it):
                mid = 0.5 * (lo + hi)
                v = fn(mid)
                if (v < target) == increasing:
                    lo = mid
                else:
                    hi = mid
            return 0.5 * (lo + hi)

        for _ in range(n_iter):
            lam = bisect(lambda x: stats_for(replace(p, lam=x))[0], 2.0, 500.0, tgt["mean_edge_length"], True)
            p = replace(p, lam=lam)
            if tgt["interhemi_frac"] > 0:
                il = bisect(lambda x: stats_for(replace(p, interhemi_logit=x))[1], -15.0, 5.0,
                            tgt["interhemi_frac"], True)
                p = replace(p, interhemi_logit=il)
            sd0 = stats_for(replace(p, sigma_deg=0.0))[2]
            if tgt["logdeg_sd"] > sd0:
                sdg = bisect(lambda x: stats_for(replace(p, sigma_deg=x))[2], 0.0, 4.0, tgt["logdeg_sd"], True)
                p = replace(p, sigma_deg=sdg)
            else:
                p = replace(p, sigma_deg=0.0)
        self.params = p
        return p, {"targets": tgt, "fc_kernel": fkm, "fitted_stats": stats_for(p).tolist()}


# ============================================================================ calibration targets
def sc_targets(sc, geom):
    iu = np.triu_indices(geom.n, 1)
    w = sc[iu]
    m = w > 0
    d = geom.D[iu][m]
    lw = np.log(w[m])
    slope, icpt, *_ = stats.linregress(d, lw)
    deg = (sc > 0).sum(1)
    return {"density": float(m.mean()), "mean_edge_length": float(d.mean()),
            "interhemi_frac": float(geom.hemi_pair[iu][m].mean()), "logw_slope": float(slope),
            "logw_resid_sd": float(np.std(lw - (icpt + slope * d), ddof=2)),
            "logdeg_sd": float(np.log(deg + 1).std()), "degree_sa_spearman": float(stats.spearmanr(deg, geom.sa_axis)[0])}


def fit_fc_kernel(fc, geom):
    """Least squares FC_ij ≈ α exp(-D²/2σ²) (within hemisphere), then the between-hemisphere multiplier c."""
    iu = np.triu_indices(geom.n, 1)
    f, d, h = fc[iu], geom.D[iu], geom.hemi_pair[iu]
    w = h == 0

    def model(x, a, s):
        return a * np.exp(-x ** 2 / (2 * s ** 2))
    (a, s), _ = optimize.curve_fit(model, d[w], f[w], p0=(0.5, 20.0), bounds=([0, 1], [1, 500]))
    kb = model(d[~w], a, s)
    c = float((kb * f[~w]).sum() / (kb * kb).sum()) if (~w).any() else 1.0
    return {"alpha": float(a), "sigma_k": float(s), "interhemi": c}


def fit_sa_params(fc, D):
    """Shinn et al. 2023 spatial-autocorrelation model: FC_ij ≈ SA∞ + (1 - SA∞) exp(-D_ij / SAλ)."""
    iu = np.triu_indices(len(D), 1)

    def model(x, lam, inf):
        return inf + (1 - inf) * np.exp(-x / lam)
    (lam, inf), _ = optimize.curve_fit(model, D[iu], fc[iu], p0=(10.0, 0.1), bounds=([0.1, -0.5], [500, 0.99]))
    return float(lam), float(inf)


def fc_targets(fc, geom, nn_mm=15.0):
    iu = np.triu_indices(geom.n, 1)
    lam, inf = fit_sa_params(fc, geom.D)
    out = fit_fc_kernel(fc, geom)
    out.update(sa_lambda=lam, sa_inf=inf, nn_fc=float(fc[iu][geom.D[iu] < nn_mm].mean()),
               mean_fc=float(fc[iu].mean()))
    return out


# ============================================================================ G2
@numba.njit(cache=True)
def _grow_matching(Pd, M, gamma, eps, u1, u2):
    """Matching-index growth: P(add ij) ∝ Pd_ij · (m_ij + eps)^γ, m_ij = |Γi∩Γj| / |Γi∪Γj \\ {i,j}|.
    Only rows/columns of the two endpoints change after an addition -> O(N) updates per edge."""
    N = Pd.shape[0]
    A = np.zeros((N, N), np.bool_)
    C = np.zeros((N, N), np.int64)
    k = np.zeros(N, np.int64)
    Wt = np.zeros((N, N))
    base = eps ** gamma
    for i in range(N):
        for j in range(N):
            if i != j:
                Wt[i, j] = Pd[i, j] * base
    rs = Wt.sum(axis=1)
    for t in range(M):
        if t % 64 == 0:
            rs = Wt.sum(axis=1)
        tot = rs.sum()
        x = u1[t] * tot
        acc = 0.0
        i = N - 1
        for a in range(N):
            acc += rs[a]
            if acc > x:
                i = a
                break
        y = u2[t] * rs[i]
        acc = 0.0
        j = -1
        last = -1
        for b in range(N):
            if Wt[i, b] > 0:
                last = b
                acc += Wt[i, b]
                if acc > y:
                    j = b
                    break
        if j < 0:
            j = last
        for w in range(N):
            if A[j, w] and w != i:
                C[i, w] += 1
                C[w, i] += 1
            if A[i, w] and w != j:
                C[j, w] += 1
                C[w, j] += 1
        A[i, j] = True
        A[j, i] = True
        k[i] += 1
        k[j] += 1
        for a in (i, j):
            for w in range(N):
                old = Wt[a, w]
                if w == a or A[a, w]:
                    new = 0.0
                else:
                    den = k[a] + k[w] - C[a, w]
                    m = C[a, w] / den if den > 0 else 0.0
                    new = Pd[a, w] * (m + eps) ** gamma
                if new != old:
                    Wt[a, w] = new
                    Wt[w, a] = new
                    rs[a] += new - old
                    rs[w] += new - old
    return A, C, k


@dataclass
class G2Params:
    density: float = 0.15
    eta: float = -3.0                 # distance exponent (P ∝ D^η)
    gamma: float = 0.5                # matching-index exponent
    eps: float = 1e-5
    interhemi_logit: float = 0.0
    sigma_w: float = 1.0
    lam_w: float = 20.0
    beta_w: float = 1.0               # weight ∝ (1 + m_ij)^β
    fc: str = "rate_hrf"              # 'rate_hrf' | 'communicability'
    T: int = 1200
    TR: float = 0.72
    dt: float = 0.09
    tau: float = 1.0
    gain: float = 1.0
    alpha: float = 0.6
    sigma_k: float = 25.0
    interhemi_input: float = 1.0
    meas_noise: float = 0.5           # SD of i.i.d. measurement noise relative to unit-variance BOLD
    burn_s: float = 60.0
    com_scale: float = 1.0            # communicability FC: Σ = Σ_geo + g·com_scale·K_com
    sigma_deg: float = 0.0            # node fitness: P ∝ D^η (m+ε)^γ θ_i θ_j, log θ as in G1 (_hub_field)
    hubs: str = "iid"
    hub_length: float = 40.0
    hub_sa_align: float = 0.8
    T_com: int = 0                    # frames for 'communicability' FC (0 = use T)
    # --- v1 calibration extensions (defaults reproduce v0.2 behaviour exactly) ---
    fc_kernel: str = "gauss"          # 'gauss' (v0.2) | 'exp_floor': (1-α-f)I + α exp(-D/σ_k)∘H + f·11ᵀ
    k_floor: float = 0.0              # constant (global) input correlation f for 'exp_floor'
    net_gamma: float = 0.0            # weight of an SC-independent bilateral 'network' input component (0 = off)
    net_k: int = 10                   # number of smooth loading fields of that component
    net_ell: float = 40.0             # length scale (mm) of the loading fields (mirrored |x| coordinates)
    w_model: str = "edr"              # 'edr' (v0.2) | 'empirical': log w = f(D,h) + s_i + s_j + σ_w·q(u)
    w_knots_d: tuple = ()             # piecewise-linear mean log-weight curve f(D): knots (mm)
    w_knots_intra: tuple = ()         # f at the knots, within-hemisphere pairs
    w_knots_inter: tuple = ()         # f at the knots, between-hemisphere pairs
    w_resid_q: tuple = ()             # standardised residual quantile function at equally spaced probabilities
    sigma_str: float = 0.0            # SD of node weight fitness s_i (spatial pattern follows `hubs`)
    w_str_norm: float = 0.0           # κ: w_ij <- w_ij (s_i s_j)^-κ after drawing (homogenises strength; 0 = off)


def canonical_hrf(dt, length=32.0):
    """SPM-style double-gamma HRF (peak 6 s, undershoot 16 s, ratio 1/6), unit sum."""
    t = np.arange(0, length, dt)
    h = stats.gamma.pdf(t, 6) - stats.gamma.pdf(t, 16) / 6.0
    return h / h.sum()


def g2_sc(geom, p: G2Params, rng):
    N = geom.n
    M = int(round(p.density * N * (N - 1) / 2))
    lt = _hub_field(geom, p, rng)
    with np.errstate(divide="ignore"):
        Pd = np.where(geom.D > 0, geom.D, 1.0) ** p.eta * np.exp(p.interhemi_logit * geom.hemi_pair
                                                                + lt[:, None] + lt[None, :])
    np.fill_diagonal(Pd, 0.0)
    A, C, k = _grow_matching(Pd, M, p.gamma, p.eps, rng.random(M), rng.random(M))
    den = k[:, None] + k[None, :] - 2 * A - C
    mi = np.where(den > 0, C / np.where(den > 0, den, 1), 0.0)
    iu = np.triu_indices(N, 1)
    sel = A[iu]
    if p.w_model == "empirical":
        pat = _hub_pattern(geom, p, rng, lt) if p.sigma_str > 0 else np.zeros(N)
        ii, jj = iu[0][sel], iu[1][sel]
        w = np.exp(_empirical_logw(geom, p, rng, ii, jj, pat)) * (1 + mi[ii, jj]) ** p.beta_w
    else:
        w = np.exp(p.sigma_w * rng.standard_normal(sel.sum())) * np.exp(-geom.D[iu][sel] / p.lam_w) * \
            (1 + mi[iu][sel]) ** p.beta_w
    sc = np.zeros((N, N))
    sc[iu[0][sel], iu[1][sel]] = w
    sc = sc + sc.T
    if p.w_model == "empirical":
        sc = _strength_normalise(sc, p.w_str_norm)
    return sc


def _com_kernel(sc):
    from .estimators import communicability
    return cov2corr(communicability(sc))


def g2_fc_rate_hrf(sc, geom, p: G2Params, rng, g):
    """dx = [-x + diag(g) W tanh(β x)/β] dt/τ + sqrt(dt/τ) L ξ (Euler–Maruyama), W = SC/λ_max, LLᵀ = Σ_geo;
    BOLD = HRF * x sampled every TR, standardised, + i.i.d. N(0, meas_noise²).  No closed-form population FC."""
    N = geom.n
    G = _as_g(g, N)
    W = G[:, None] * _spectral_normalise(sc)
    L = np.linalg.cholesky(fc_input_cov(geom, p, rng) + 1e-9 * np.eye(N))
    spt = max(1, int(round(p.TR / p.dt)))
    dt = p.TR / spt
    nburn = int(np.ceil(p.burn_s / p.TR))
    steps = (p.T + nburn) * spt
    a = dt / p.tau
    sq = np.sqrt(a)
    X = np.empty((steps, N))
    x = np.zeros(N)
    WT = W.T.copy()
    chunk = 4096
    for s0 in range(0, steps, chunk):
        n = min(chunk, steps - s0)
        E = rng.standard_normal((n, N)) @ L.T
        for t in range(n):
            x = x + a * (-x + (np.tanh(p.gain * x) / p.gain) @ WT) + sq * E[t]
            X[s0 + t] = x
    h = canonical_hrf(dt)
    B = signal.fftconvolve(X, h[:, None], axes=0)[:steps]
    B = B[nburn * spt::spt][: p.T]
    B = (B - B.mean(0)) / B.std(0)
    B = B + p.meas_noise * rng.standard_normal(B.shape)
    FC = np.corrcoef(B.T)
    np.fill_diagonal(FC, 1.0)
    return FC, None


def g2_fc_communicability(sc, geom, p: G2Params, rng, g):
    """Gaussian frames with covariance Σ = Σ_geo + com_scale · diag(√g) K_com diag(√g), K_com = corr(expm(S))."""
    N = geom.n
    G = _as_g(g, N)
    S = fc_input_cov(geom, p, rng)
    if G.any():
        sg = np.sqrt(G)
        S = S + p.com_scale * sg[:, None] * _com_kernel(sc) * sg[None, :]
    ev, V = np.linalg.eigh(S)
    T = p.T_com if getattr(p, "T_com", 0) else p.T
    X = rng.standard_normal((T, N)) @ (V * np.sqrt(np.clip(ev, 0, None))).T
    FC = np.corrcoef(X.T)
    np.fill_diagonal(FC, 1.0)
    return FC, cov2corr(S)


class G2:
    name = "G2"
    Params = G2Params

    def __init__(self, params: G2Params | None = None):
        self.params = params or G2Params()

    def generate(self, geom, rng, g=0.0, sc=None, **overrides):
        p = replace(self.params, **overrides)
        if sc is None:
            sc = g2_sc(geom, p, rng)
        if p.fc == "rate_hrf":
            fc, pop = g2_fc_rate_hrf(sc, geom, p, rng, g)
        elif p.fc == "communicability":
            fc, pop = g2_fc_communicability(sc, geom, p, rng, g)
        else:
            raise ValueError(p.fc)
        return SimResult(sc, fc, pop, _as_g(g, geom.n), {"generator": "G2", "params": asdict(p)})

    def calibrate(self, scs, fcs, geom, rng, gamma_grid=(0.0, 0.25, 0.5, 1.0, 2.0), n_bisect=14):
        """density from data; for each γ on the grid, η by bisection to match mean edge length; γ chosen to match
        the SD of log degree; λ_w, σ_w by regression of ln w on D (approximate: ignores the (1+m)^β factor);
        FC input kernel as in G1."""
        ts = [sc_targets(s, geom) for s in scs]
        tgt = {k: float(np.mean([t[k] for t in ts])) for k in ts[0]}
        fk = [fit_fc_kernel(f, geom) for f in fcs]
        fkm = {k: float(np.mean([t[k] for t in fk])) for k in fk[0]}
        N = geom.n
        M = int(round(tgt["density"] * N * (N - 1) / 2))
        u1, u2 = rng.random(M), rng.random(M)
        iu = np.triu_indices(N, 1)

        def run(eta, gamma):
            Pd = np.where(geom.D > 0, geom.D, 1.0) ** eta
            np.fill_diagonal(Pd, 0.0)
            A, _, k = _grow_matching(Pd, M, gamma, self.params.eps, u1, u2)
            return geom.D[iu][A[iu]].mean(), np.log(k + 1).std()

        best = None
        for gm in gamma_grid:
            lo, hi = -12.0, 0.0
            for _ in range(n_bisect):
                mid = 0.5 * (lo + hi)
                if run(mid, gm)[0] < tgt["mean_edge_length"]:
                    lo = mid             # too short -> less negative η
                else:
                    hi = mid
            eta = 0.5 * (lo + hi)
            ml, sd = run(eta, gm)
            err = abs(sd - tgt["logdeg_sd"])
            if best is None or err < best[0]:
                best = (err, eta, gm, ml, sd)
        _, eta, gm, ml, sd = best
        p = replace(self.params, density=tgt["density"], eta=eta, gamma=gm, lam_w=-1.0 / tgt["logw_slope"],
                    sigma_w=tgt["logw_resid_sd"], alpha=fkm["alpha"], sigma_k=fkm["sigma_k"],
                    interhemi_input=float(np.clip(fkm["interhemi"], 0, 1)))
        self.params = p
        return p, {"targets": tgt, "fc_kernel": fkm, "fitted_mean_length": ml, "fitted_logdeg_sd": sd}


# ============================================================================ G3
@dataclass
class G3Params:
    n_bins: int = 32
    attempts_per_edge: int = 100
    weight_mode: str = "length_rank"
    stratify_hemi: bool = True
    T: int = 1200
    ta: float = 0.5                   # lag-1 autocorrelation used when no time series is available
    com_scale: float = 1.0


def sa_surrogate_fc(D, rng, sa_lambda, sa_inf, ta, T=1200, sc=None, g=0.0, com_scale=1.0):
    """Shinn-2023-style surrogate FC: target correlation Σ0 = SA∞ + (1 - SA∞) exp(-D/SAλ) (positive definite:
    exponential kernel plus a non-negative constant), optionally + com_scale·diag(√g) K_com(sc) diag(√g);
    AR(1) time series per node with coefficients ``ta`` and stationary correlation Σ (innovation covariance
    Q = Σ ∘ (1 - a aᵀ), projected to PSD if needed).  Returns (FC_sample, Σ_target_corr)."""
    N = len(D)
    S = sa_inf + (1 - sa_inf) * np.exp(-np.asarray(D) / sa_lambda)
    np.fill_diagonal(S, 1.0)
    G = _as_g(g, N)
    if G.any():
        if sc is None:
            raise ValueError("g > 0 needs sc")
        sg = np.sqrt(G)
        S = cov2corr(S + com_scale * sg[:, None] * _com_kernel(sc) * sg[None, :])
    a = np.full(N, float(ta)) if np.isscalar(ta) else np.asarray(ta, float)
    Q = S * (1 - np.outer(a, a))
    ev, V = np.linalg.eigh((Q + Q.T) / 2)
    Lq = V * np.sqrt(np.clip(ev, 0, None))
    evs, Vs = np.linalg.eigh(S)
    x = (Vs * np.sqrt(np.clip(evs, 0, None))) @ rng.standard_normal(N)
    E = rng.standard_normal((T, N)) @ Lq.T
    X = np.empty((T, N))
    for t in range(T):
        x = a * x + E[t]
        X[t] = x
    FC = np.corrcoef(X.T)
    np.fill_diagonal(FC, 1.0)
    return FC, S


def lag1_autocorr(ts):
    """Lag-1 autocorrelation per column of a (T, N) time-series array."""
    X = ts - ts.mean(0)
    return (X[1:] * X[:-1]).sum(0) / (X * X).sum(0)


class G3:
    """Empirical-surrogate generator.  ``generate`` requires ``sc_emp`` and ``fc_emp`` (real or stand-in)."""
    name = "G3"
    Params = G3Params

    def __init__(self, params: G3Params | None = None):
        self.params = params or G3Params()

    def rewired_sc(self, sc_emp, geom, rng, **kw):
        p = replace(self.params, **kw)
        return nulls.rewire_degree_length(sc_emp, geom.D, rng, n_bins=p.n_bins, attempts_per_edge=p.attempts_per_edge,
                                          weight_mode=p.weight_mode,
                                          strata=geom.hemi_pair if p.stratify_hemi else None)

    def generate(self, geom, rng, g=0.0, sc_emp=None, fc_emp=None, ta=None, **overrides):
        if sc_emp is None or fc_emp is None:
            raise ValueError("G3 needs sc_emp and fc_emp")
        p = replace(self.params, **overrides)
        rw = self.rewired_sc(sc_emp, geom, rng, **overrides)
        lam, inf = fit_sa_params(fc_emp, geom.D)
        fc, pop = sa_surrogate_fc(geom.D, rng, lam, inf, p.ta if ta is None else ta, p.T, rw.sc, g, p.com_scale)
        return SimResult(rw.sc, fc, pop, _as_g(g, geom.n),
                         {"generator": "G3", "params": asdict(p), "sa_lambda": lam, "sa_inf": inf,
                          "rewire": {k: getattr(rw, k) for k in ("frac_moved", "ks_length", "accept_rate")}})

    def matched_negative_control(self, sc_emp, fc_emp, geom, rng, **kw):
        """Go/no-go negative control #9: the subject's real FC paired with their geometry-preserving rewired SC."""
        rw = self.rewired_sc(sc_emp, geom, rng, **kw)
        return SimResult(rw.sc, np.asarray(fc_emp, float), None, np.zeros(geom.n),
                         {"generator": "G3-negctrl", "frac_moved": rw.frac_moved, "ks_length": rw.ks_length})

    def calibrate(self, scs, fcs, geom, rng):
        """G3 is calibrated by construction (it resamples the data); returns SA parameters per subject."""
        return self.params, {"sa": [fit_sa_params(f, geom.D) for f in fcs]}


# ============================================================================ measurement corruption (S11)
def corrupt_sc(sc, D, rng, fp_rate=0.02, fp_lambda=15.0, fn_max=0.3, fn_power=1.0, fp_weight_q=0.1):
    """Distance-dependent tractography errors.
    False positives: each absent pair gains an edge with probability fp_rate·exp(-D/fp_lambda) (short-range
    excess); its weight is drawn uniformly from the lowest ``fp_weight_q`` quantile of existing weights.
    False negatives: each existing edge is removed with probability fn_max·(D/D_max)^fn_power (long-range loss).
    Returns (sc_corrupt, info)."""
    N = sc.shape[0]
    iu = np.triu_indices(N, 1)
    w = sc[iu].copy()
    d = D[iu]
    pos = w > 0
    lo_w = w[pos][w[pos] <= np.quantile(w[pos], fp_weight_q)]
    add = (~pos) & (rng.random(w.size) < fp_rate * np.exp(-d / fp_lambda))
    rem = pos & (rng.random(w.size) < fn_max * (d / d.max()) ** fn_power)
    w[rem] = 0.0
    w[add] = rng.choice(lo_w, add.sum())
    out = np.zeros_like(sc)
    out[iu] = w
    return out + out.T, {"n_fp": int(add.sum()), "n_fn": int(rem.sum()), "n_edges_in": int(pos.sum())}


def smooth_fc(fc, D, fwhm_mm=10.0):
    """FC after spatial smoothing of the underlying signals with a Gaussian kernel (FWHM, mm) over parcel
    centroids: C' = K FC Kᵀ with row-normalised K, renormalised to a correlation matrix."""
    s = fwhm_mm / (2 * np.sqrt(2 * np.log(2)))
    K = np.exp(-D ** 2 / (2 * s ** 2))
    K /= K.sum(1, keepdims=True)
    return cov2corr(K @ fc @ K.T)


GENERATORS = {"G1": G1, "G2": G2, "G3": G3}

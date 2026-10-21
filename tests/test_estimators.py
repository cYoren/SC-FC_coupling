"""Known-answer tests for scfc.estimators."""
import numpy as np
import pytest
import statsmodels.api as sm
from scipy import stats
from scipy.linalg import expm

from scfc import estimators as E
from scfc import simulate as S


# ---------------------------------------------------------------- spline basis
def test_ns_basis_spans_patsy_natural_cubic_space():
    patsy = pytest.importorskip("patsy")
    x = np.sort(np.random.default_rng(0).uniform(5, 150, 500))
    B, knots = E.ns_basis(x, df=5)
    Bp = patsy.dmatrix("cr(x, knots=k, lower_bound=lo, upper_bound=hi) - 1",
                       {"x": x, "k": knots[1:-1], "lo": knots[0], "hi": knots[-1]})
    X1 = np.column_stack([np.ones_like(x), B])
    P1 = X1 @ np.linalg.pinv(X1)
    P2 = np.asarray(Bp) @ np.linalg.pinv(np.asarray(Bp))
    assert np.allclose(P1, P2, atol=1e-8)          # identical function space (incl. intercept)


def test_ns_basis_linear_beyond_boundary_and_reproduces_lines():
    x = np.linspace(0, 100, 300)
    B, knots = E.ns_basis(x, df=4)
    xe = np.linspace(100, 200, 50)
    Be, _ = E.ns_basis(xe, knots=knots)
    assert np.allclose(np.diff(Be, 2, axis=0), 0, atol=1e-10)   # natural: linear outside boundary knots
    X = np.column_stack([np.ones_like(x), B])
    y = 3 - 0.2 * x
    r = y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
    assert np.abs(r).max() < 1e-9


def test_geometry_design_interaction_fallback():
    d = np.linspace(1, 100, 400)
    hp = np.zeros(400, int)
    hp[:20] = 1                                   # 20 between pairs < 10*(5+1) -> 'intercept'
    _, info = E.geometry_design(d, hp, df=5)
    assert info["interaction_used"] == "intercept"
    hp[:3] = 1; hp[3:] = 0
    _, info = E.geometry_design(d, hp, df=5)
    assert info["interaction_used"] == "none"
    hp[:200] = 1
    X, info = E.geometry_design(d, hp, df=5)
    assert info["interaction_used"] == "full" and X.shape[1] == 12


# ---------------------------------------------------------------- gSFC
def test_gsfc_residuals_orthogonal_to_basis(toy):
    g, sc, fc = toy
    r = E.gsfc_spline(sc, fc, g.D, g.hemi_pair)
    iu = np.triu_indices(g.n, 1)
    m = sc[iu] > 0
    Xs, _ = E.geometry_design(g.D[iu][m], g.hemi_pair[iu][m], 5, r.meta["sc_fit"]["knots"],
                              r.meta["sc_fit"]["interaction_used"], min_between=0)
    Xf, _ = E.geometry_design(g.D[iu], g.hemi_pair[iu], 5, r.meta["fc_fit"]["knots"],
                              r.meta["fc_fit"]["interaction_used"], min_between=0)
    rs = r.meta["resid_sc"][iu][m]
    rf = r.meta["resid_fc"][iu]
    assert np.abs(Xs.T @ rs).max() < 1e-8 * np.abs(rs).sum()
    assert np.abs(Xf.T @ rf).max() < 1e-8 * np.abs(rf).sum()
    # a function lying in the geometry space (spline of D x hemisphere) has exactly zero residual
    beta = np.random.default_rng(0).normal(0, 0.1, Xf.shape[1])
    Z = np.zeros_like(fc); Z[iu] = Xf @ beta; Z = Z + Z.T
    RF, _ = E._fc_resid(Z, g.D, g.hemi_pair, 5, "full")
    assert np.abs(RF).max() < 1e-10
    # a smooth monotone decay outside the space is approximated closely (R² > 0.99; observed 0.997)
    y = 0.5 * np.exp(-g.D[iu] / 30.0)
    Xn, _ = E.geometry_design(g.D[iu], None, 5)
    res = y - Xn @ np.linalg.lstsq(Xn, y, rcond=None)[0]
    assert 1 - res.var() / y.var() > 0.99


def test_gsfc_manual_reference(toy):
    g, sc, fc = toy
    r = E.gsfc_spline(sc, fc, g.D, g.hemi_pair)
    iu = np.triu_indices(g.n, 1)
    m = sc[iu] > 0
    Xs, _ = E.geometry_design(g.D[iu][m], g.hemi_pair[iu][m], 5)
    Xf, _ = E.geometry_design(g.D[iu], g.hemi_pair[iu], 5)
    rs = np.log10(sc[iu][m]); rs = rs - Xs @ np.linalg.lstsq(Xs, rs, rcond=None)[0]
    z = np.arctanh(fc[iu]); rf = z - Xf @ np.linalg.lstsq(Xf, z, rcond=None)[0]
    RS = np.zeros_like(sc); RS[iu[0][m], iu[1][m]] = rs; RS += RS.T
    RF = np.zeros_like(sc); RF[iu] = rf; RF += RF.T
    for i in range(g.n):
        nb = np.flatnonzero(sc[i] > 0)
        if nb.size < 5:
            assert np.isnan(r.values[i]); continue
        rr, pp = stats.pearsonr(RS[i, nb], RF[i, nb])
        assert np.isclose(r.values[i], rr, atol=1e-10) and np.isclose(r.pvalues[i], pp, rtol=1e-6, atol=1e-12)


def test_gsfc_scale_invariance_mask_vs_log1p(toy):
    g, sc, fc = toy
    a = E.gsfc_spline(sc, fc, g.D, g.hemi_pair).values
    b = E.gsfc_spline(sc * 37.0, fc, g.D, g.hemi_pair).values
    assert np.allclose(a, b, equal_nan=True, atol=1e-10)        # log shift absorbed by intercept
    c = E.gsfc_spline(sc, fc, g.D, g.hemi_pair, zero="log1p", scale=1.0).values
    d = E.gsfc_spline(sc, fc, g.D, g.hemi_pair, zero="log1p", scale=100.0).values
    assert np.nanmax(np.abs(c - d)) > 1e-3                      # log1p depends on the arbitrary scale


def _null_pair(geom, rng, distance_sc=True):
    """SC log-weights = f(D) + iid noise on EDR edges; FC = tanh(f(D) + iid edge noise). Independent given D."""
    p = S.G1Params(density=0.2, sigma_w=1.0, distance_rule=distance_sc)
    sc, _ = S.g1_sc(geom, p, rng)
    fc, _ = S.g1_fc_static(geom, S.G1Params(static_noise=0.15), rng)
    return sc, fc


def test_gsfc_mean_zero_when_sc_and_fc_are_functions_of_D_plus_independent_noise(geom100):
    rng = np.random.default_rng(7)
    m_gsfc, m_raw = [], []
    for _ in range(30):
        sc, fc = _null_pair(geom100, rng)
        m_gsfc.append(np.nanmean(E.gsfc_spline(sc, fc, geom100.D, geom100.hemi_pair).values))
        m_raw.append(np.nanmean(E.raw_pearson_nonzero(sc, fc, geom100.D).values))
    m_gsfc, m_raw = np.array(m_gsfc), np.array(m_raw)
    se = m_gsfc.std(ddof=1) / np.sqrt(m_gsfc.size)
    assert abs(m_gsfc.mean()) < 3 * se + 0.005
    assert m_raw.mean() > 0.2                                    # the raw estimator is fooled by geometry


# ---------------------------------------------------------------- partial / dR2 / raw references
def test_partial_corr_matches_lstsq_and_statsmodels(toy):
    g, sc, fc = toy
    r = E.partial_corr_distance(sc, fc, g.D)
    for i in range(0, g.n, 3):
        nb = np.flatnonzero(sc[i] > 0)
        if nb.size < 5:
            continue
        s, f, d = np.log10(sc[i, nb]), fc[i, nb], g.D[i, nb]
        Z = np.column_stack([np.ones_like(d), d])
        rs = s - Z @ np.linalg.lstsq(Z, s, rcond=None)[0]
        rf = f - Z @ np.linalg.lstsq(Z, f, rcond=None)[0]
        assert np.isclose(r.values[i], np.corrcoef(rs, rf)[0, 1], atol=1e-10)
        ols = sm.OLS(f, np.column_stack([np.ones_like(d), d, s])).fit()
        assert np.isclose(r.pvalues[i], ols.pvalues[2], rtol=1e-6)


def test_dR2_insample_matches_statsmodels(toy):
    g, sc, fc = toy
    lin = E.dR2_insample(sc, fc, g.D)
    spl = E.dR2_insample(sc, fc, g.D, g.hemi_pair, baseline="spline", df=3, interaction="none")
    iu = np.triu_indices(g.n, 1)
    _, info = E.geometry_design(g.D[iu], None, 3, None, "none")
    for i in range(0, g.n, 3):
        nb = np.flatnonzero(sc[i] > 0)
        if nb.size < 8:
            continue
        s, f, d = np.log10(sc[i, nb]), fc[i, nb], g.D[i, nb]
        m0 = sm.OLS(f, np.column_stack([np.ones_like(d), d])).fit()
        m1 = sm.OLS(f, np.column_stack([np.ones_like(d), d, s])).fit()
        assert np.isclose(lin.values[i], (m0.ssr - m1.ssr) / m0.centered_tss, atol=1e-10)
        assert np.isclose(lin.pvalues[i], m1.compare_f_test(m0)[1], rtol=1e-6)
        X0, _ = E.geometry_design(d, None, 3, info["knots"], "none")
        s0 = sm.OLS(f, X0).fit(); s1 = sm.OLS(f, np.column_stack([X0, s])).fit()
        assert np.isclose(spl.values[i], (s0.ssr - s1.ssr) / s0.centered_tss, atol=1e-8)
        assert np.isclose(spl.pvalues[i], s1.compare_f_test(s0)[1], rtol=1e-5)


def test_raw_estimators_match_scipy(toy):
    g, sc, fc = toy
    sc_t = np.round(sc * 3) / 3 + (sc > 0) * 1e-3                # create ties in SC
    rp = E.raw_pearson_nonzero(sc_t, fc, g.D)
    rs = E.raw_spearman_nonzero(sc_t, fc, g.D)
    ra = E.raw_pearson_all(sc_t, fc, g.D)
    c = 0.5 * sc_t[sc_t > 0].min()
    for i in range(g.n):
        nb = np.flatnonzero(sc_t[i] > 0)
        if nb.size >= 5 and np.ptp(np.log10(sc_t[i, nb])) > 0:
            x = np.log10(sc_t[i, nb])
            assert np.isclose(rp.values[i], stats.pearsonr(x, fc[i, nb])[0], atol=1e-10)
            assert np.isclose(rp.pvalues[i], stats.pearsonr(x, fc[i, nb])[1], rtol=1e-6)
            assert np.isclose(rs.values[i], stats.spearmanr(x, fc[i, nb])[0], atol=1e-10)
        allj = np.setdiff1d(np.arange(g.n), [i])
        assert np.isclose(ra.values[i], np.corrcoef(np.log10(sc_t[i, allj] + c), fc[i, allj])[0, 1], atol=1e-10)


def test_batched_ols_matches_lstsq():
    rng = np.random.default_rng(3)
    N, K, p = 7, 30, 5
    X = rng.standard_normal((N, K, p)); X[2, :, 4] = X[2, :, 3]   # rank-deficient group
    y = rng.standard_normal((N, K))
    V = rng.random((N, K)) < 0.8
    o = E._batched_ols(X, y, V, press=True)
    for n in range(N):
        Xi, yi = X[n][V[n]], y[n][V[n]]
        b, _, rank, _ = np.linalg.lstsq(Xi, yi, rcond=None)
        e = yi - Xi @ b
        assert np.isclose(o["rss"][n], e @ e) and o["rank"][n] == rank
        H = Xi @ np.linalg.pinv(Xi)
        assert np.isclose(o["press"][n], np.sum((e / (1 - np.diag(H))) ** 2), rtol=1e-6)


# ---------------------------------------------------------------- VR model
def _path_graph(N=10):
    A = np.zeros((N, N))
    for i in range(N - 1):
        A[i, i + 1] = A[i + 1, i] = 1.0
    return A


def test_path_length_and_communicability_hand_values():
    A = _path_graph(10)
    spl = E.path_length(A, "inverse")
    assert np.allclose(spl, np.abs(np.subtract.outer(np.arange(10), np.arange(10))))   # |i-j|
    s = A.sum(1)
    assert np.allclose(E.communicability(A), expm(A / np.sqrt(np.outer(s, s))), atol=1e-10)
    W = A * 0.5; W[0, 1] = W[1, 0] = 1.0                        # neglog: strongest edge ~0, others log 2
    nl = E.path_length(W, "neglog")
    assert np.isclose(nl[0, 1], 1e-9, atol=1e-8) and np.isclose(nl[1, 2], np.log(2), atol=1e-8)
    B = np.zeros((4, 4)); B[0, 1] = B[1, 0] = 1                 # disconnected -> 2 x max finite
    assert E.path_length(B)[0, 3] == 2.0


def test_vr_r2_hand_example_and_statsmodels():
    N = 10
    A = _path_graph(N)
    x = np.arange(N) ** 1.5
    D = np.abs(np.subtract.outer(x, x))
    spl = E.path_length(A)
    com = E.communicability(A)
    fc_exact = 0.1 - 0.002 * D + 0.03 * spl + 0.2 * com        # exact linear model -> R²adj = 1
    fc_exact = (fc_exact + fc_exact.T) / 2
    np.fill_diagonal(fc_exact, 1)
    r = E.vr_r2(A, fc_exact, D)
    assert np.allclose(r.values, 1.0, atol=1e-9)
    rng = np.random.default_rng(1)
    noise = rng.normal(0, 0.05, (N, N)); noise = (noise + noise.T) / 2
    fc = fc_exact + noise
    np.fill_diagonal(fc, 1)
    r = E.vr_r2(A, fc, D)
    for i in range(N):
        j = np.setdiff1d(np.arange(N), [i])
        m = sm.OLS(fc[i, j], np.column_stack([np.ones(N - 1), D[i, j], spl[i, j], com[i, j]])).fit()
        assert np.isclose(r.values[i], m.rsquared_adj, atol=1e-9)
        assert np.isclose(r.pvalues[i], m.f_pvalue, rtol=1e-6)


def test_vr_dR2_spline_matches_statsmodels(toy):
    g, sc, fc = toy
    r = E.vr_dR2_spline(sc, fc, g.D, None, df=3, interaction="none")
    spl, com = E.path_length(sc), E.communicability(sc)
    iu = np.triu_indices(g.n, 1)
    _, info = E.geometry_design(g.D[iu], None, 3, None, "none")
    for i in range(0, g.n, 5):
        j = np.setdiff1d(np.arange(g.n), [i])
        X0, _ = E.geometry_design(g.D[i, j], None, 3, info["knots"], "none")
        m0 = sm.OLS(fc[i, j], X0).fit()
        m1 = sm.OLS(fc[i, j], np.column_stack([X0, spl[i, j], com[i, j]])).fit()
        assert np.isclose(r.values[i], m1.rsquared_adj - m0.rsquared_adj, atol=1e-9)
        assert np.isclose(r.pvalues[i], m1.compare_f_test(m0)[1], rtol=1e-5)


# ---------------------------------------------------------------- global estimators
def test_global_estimators_match_references(toy):
    g, sc, fc = toy
    iu = np.triu_indices(g.n, 1)
    m = sc[iu] > 0
    s, f, d = np.log10(sc[iu][m]), fc[iu][m], g.D[iu][m]
    r = E.g_raw_pearson_nonzero(sc, fc, g.D)
    assert np.isclose(r.value, stats.pearsonr(s, f)[0]) and np.isclose(r.pvalue, stats.pearsonr(s, f)[1], rtol=1e-6)
    pc = E.g_partial_corr_distance(sc, fc, g.D)
    ols = sm.OLS(f, np.column_stack([np.ones_like(d), d, s])).fit()
    assert np.isclose(pc.pvalue, ols.pvalues[2], rtol=1e-6)
    gd = E.g_dR2_insample(sc, fc, g.D, g.hemi_pair)
    X0, _ = E.geometry_design(d, g.hemi_pair[iu][m], 5)
    z = np.arctanh(f)
    m0, m1 = sm.OLS(z, X0).fit(), sm.OLS(z, np.column_stack([X0, s])).fit()
    assert np.isclose(gd.value, (m0.ssr - m1.ssr) / m0.centered_tss) and np.isclose(gd.pvalue, m1.compare_f_test(m0)[1], rtol=1e-6)
    vr = E.g_vr_r2(sc, fc, g.D)
    mv = sm.OLS(fc[iu], np.column_stack([np.ones(iu[0].size), g.D[iu], E.path_length(sc)[iu],
                                          E.communicability(sc)[iu]])).fit()
    assert np.isclose(vr.value, mv.rsquared_adj) and np.isclose(vr.pvalue, mv.f_pvalue, rtol=1e-6, atol=1e-300)


def test_context_cache_guard(toy):
    g, sc, fc = toy
    ctx = E.SCContext(sc, g.D, g.hemi_pair)
    a = E.gsfc_spline(sc, fc, g.D, g.hemi_pair, ctx=ctx).values
    b = E.gsfc_spline(sc, fc, g.D, g.hemi_pair).values
    assert np.allclose(a, b, equal_nan=True)
    with pytest.raises(ValueError):
        E.gsfc_spline(sc * 2, fc, g.D, g.hemi_pair, ctx=ctx)


def test_transform_sc_zero_rules():
    sc = np.array([[0, 2.0, 0], [2.0, 0, 8.0], [0, 8.0, 0]])
    L, m, _ = E.transform_sc(sc, "mask")
    assert m.sum() == 4 and np.isclose(L[0, 1], np.log10(2))
    L, m, info = E.transform_sc(sc, "pseudocount")
    assert info["pseudocount"] == 1.0 and np.isclose(L[0, 2], 0.0) and m.sum() == 6
    L, m, info = E.transform_sc(sc, "log1p")
    assert info["scale"] == 5.0 and np.isclose(L[1, 2], np.log1p(8 / 5))


# ---------------------------------------------------------------- Monte-Carlo type-I (small run)
TYPE1_EST = ["raw_pearson_nonzero", "raw_spearman_nonzero", "raw_pearson_all", "partial_corr_distance",
             "gsfc_spline", "gsfc_spline_log1p", "dR2_insample", "vr_dR2_spline"]


def test_parametric_type1_distance_independent_sc_g0(geom100):
    """S3-like: SC independent of distance, OU FC with g = 0.  Every SC-specific parametric test should be at
    nominal level.  (vr_r2 is excluded by design: its F-test includes distance, which FC depends on.)
    Bound: |rate - 0.05| <= 3·MC-SE (SE across replicates of the per-replicate node rate) + 0.01."""
    rng = np.random.default_rng(2026)
    gen = S.G1(S.G1Params(distance_rule=False, density=0.15, T=600))
    rates = {n: [] for n in TYPE1_EST}
    for _ in range(40):
        r = gen.generate(geom100, rng, 0.0)
        ctx = E.SCContext(r.sc, geom100.D, geom100.hemi_pair)
        for n in TYPE1_EST:
            p = E.REGIONAL[n](r.sc, r.fc, geom100.D, geom100.hemi_pair, ctx=ctx).pvalues
            rates[n].append(np.nanmean(p <= 0.05))
    for n, v in rates.items():
        v = np.array(v)
        se = v.std(ddof=1) / np.sqrt(v.size)
        assert abs(v.mean() - 0.05) <= 3 * se + 0.01, (n, v.mean(), se)


def test_ns_basis_well_conditioned():
    """Regression (reviewer finding 8a6d1c0c): the truncated-power construction had cond ~1e8 per node; the
    constrained B-spline construction spans the same space with a well-conditioned design."""
    x = np.random.default_rng(0).uniform(5, 150, 3000)
    for df in (3, 5, 8):
        B, _ = E.ns_basis(x, df)
        assert np.linalg.cond(np.column_stack([np.ones_like(x), B])) < 1e3


def test_dR2_spline_full_interaction_matches_wellconditioned_reference(geom200):
    """Per-node spline baseline with the default full hemisphere interaction and the per-node fallback rule,
    against an SVD fit on patsy cr() columns of the same function space (tolerance 1e-12)."""
    patsy = pytest.importorskip("patsy")
    r = S.G1(S.G1Params(interhemi_logit=-2.0)).generate(geom200, np.random.default_rng(1), 0.0)
    sc, fc, D, hp = r.sc, r.fc, geom200.D, geom200.hemi_pair
    out = E.dR2_insample(sc, fc, D, hp, baseline="spline")
    iu = np.triu_indices(geom200.n, 1)
    _, info = E.geometry_design(D[iu], hp[iu], 5, None, "full")
    kn = info["knots"]
    checked = 0
    for i in range(geom200.n):
        nb = np.flatnonzero(sc[i] > 0)
        if nb.size < 5 or not np.isfinite(out.values[i]):
            continue
        d, h, y, s = D[i, nb], hp[i, nb].astype(float), fc[i, nb], np.log10(sc[i, nb])
        u = E._interaction_rule(h, "full", 5)
        assert out.meta["interaction_used_node"][i] == u
        C = np.asarray(patsy.dmatrix("cr(x, knots=k, lower_bound=lo, upper_bound=hi) - 1",
                                     {"x": d, "k": kn[1:-1], "lo": kn[0], "hi": kn[-1]}))
        cols = [np.ones((d.size, 1)), C] + ([h[:, None]] if u != "none" else []) + ([C * h[:, None]] if u == "full" else [])
        Z0 = np.column_stack(cols)
        Z1 = np.column_stack([Z0, s])

        def fit(Z):
            U, sv, _ = np.linalg.svd(Z, full_matrices=False)
            k = int((sv > 1e-12 * sv[0]).sum())
            e = y - U[:, :k] @ (U[:, :k].T @ y)
            return e @ e, k
        r0, _ = fit(Z0)
        r1, k1 = fit(Z1)
        sst = ((y - y.mean()) ** 2).sum()
        assert np.isclose(out.values[i], (r0 - r1) / sst, atol=1e-8)
        assert np.isclose(out.pvalues[i], stats.f.sf((r0 - r1) / (r1 / (nb.size - k1)), 1, nb.size - k1), atol=1e-6)
        checked += 1
    assert checked > 150

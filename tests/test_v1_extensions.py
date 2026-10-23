"""Tests for benchmark-v1 additions: weight-permutation nulls, calibrated generator options, FW path length."""
import numpy as np
import pytest

from scfc import estimators as E
from scfc import nulls_wperm as W
from scfc import simulate as S


def _dense_sc(geom, rng, density=0.9):
    p = S.G1Params(density=density, lam=60.0, sigma_w=1.0, sigma_deg=0.5)
    return S.g1_sc(geom, p, rng)[0]


@pytest.fixture(scope="module")
def geom():
    return S.make_synthetic_geometry(60)


@pytest.mark.parametrize("sp", [False, True])
def test_wperm_exact_preservation(geom, sp):
    rng = np.random.default_rng(0)
    sc = _dense_sc(geom, rng)
    r = W.weight_permute_binned(sc, geom.D, rng, n_bins=16, strata=geom.hemi_pair, strength_preserving=sp)
    assert np.array_equal(sc > 0, r.sc > 0)                       # binary graph (degrees) fixed
    assert np.allclose(r.sc, r.sc.T) and np.all(np.diag(r.sc) == 0)
    ii, jj, grp = W.length_bin_groups(sc, geom.D, 16, geom.hemi_pair)
    for g in np.unique(grp):                                      # multiset within every (stratum, bin) group
        m = grp == g
        assert np.allclose(np.sort(sc[ii[m], jj[m]]), np.sort(r.sc[ii[m], jj[m]]))
    assert r.frac_changed > 0.5


def test_wperm_groups_respect_strata_and_bins(geom):
    rng = np.random.default_rng(1)
    sc = _dense_sc(geom, rng)
    ii, jj, grp = W.length_bin_groups(sc, geom.D, 8, geom.hemi_pair)
    hp = geom.hemi_pair[ii, jj]
    for g in np.unique(grp):
        assert len(np.unique(hp[grp == g])) == 1
    # bins are contiguous in distance within a stratum
    for s in (0, 1):
        d, gg = geom.D[ii, jj][hp == s], grp[hp == s]
        order = np.argsort(d, kind="stable")
        assert np.all(np.diff(gg[order]) >= 0)


def test_wperm_strength_preserving_reduces_strength_error(geom):
    rng = np.random.default_rng(2)
    sc = _dense_sc(geom, rng)
    a = W.weight_permute_binned(sc, geom.D, np.random.default_rng(3), 8, geom.hemi_pair, False)
    b = W.weight_permute_binned(sc, geom.D, np.random.default_rng(3), 8, geom.hemi_pair, True)
    assert b.strength_rel_rmse < 0.5 * a.strength_rel_rmse
    assert b.strength_spearman > a.strength_spearman


def test_wperm_deterministic_and_typecheck(geom):
    sc = _dense_sc(geom, np.random.default_rng(4))
    a = W.weight_permute_binned(sc, geom.D, np.random.default_rng(5), 8)
    b = W.weight_permute_binned(sc, geom.D, np.random.default_rng(5), 8)
    assert np.array_equal(a.sc, b.sc)
    with pytest.raises(TypeError):
        W.weight_permute_binned(sc, geom.D, 5, 8)


def test_wperm_uniform_within_group():
    """Single group of 4 distinct weights on a fixed graph: each weight lands on each edge with prob 1/4."""
    D = np.ones((4, 4)) - np.eye(4)
    sc = np.zeros((4, 4))
    ii, jj = np.triu_indices(4, 1)
    w = np.array([1.0, 2.0, 3.0, 4.0, 0, 0])
    sc[ii, jj] = w
    sc = sc + sc.T
    rng = np.random.default_rng(6)
    counts = np.zeros(4)
    n = 4000
    for _ in range(n):
        r = W.weight_permute_binned(sc, D, rng, n_bins=1)
        counts[int(r.sc[0, 1]) - 1] += 1
    assert np.all(np.abs(counts / n - 0.25) < 4 * np.sqrt(0.25 * 0.75 / n))


def test_floyd_warshall_matches_dijkstra(geom):
    rng = np.random.default_rng(7)
    for dens in (0.05, 0.3, 0.95):
        sc = S.g1_sc(geom, S.G1Params(density=dens), rng)[0]
        for tr in ("inverse", "neglog"):
            a = E.path_length(sc, tr, method="D")
            b = E.path_length(sc, tr, method="fw")
            assert np.allclose(a, b, rtol=1e-12, atol=0)


def _cal_params(geom):
    kd = (0.0, 40.0, 80.0, 200.0)
    return dict(w_model="empirical", w_knots_d=kd, w_knots_intra=(1.0, 0.0, -1.0, -2.0),
                w_knots_inter=(0.0, -0.5, -1.5, -2.5), w_resid_q=tuple(np.quantile(np.random.default_rng(0)
                                                                                  .standard_normal(5000), np.linspace(0, 1, 101))),
                sigma_w=0.5, sigma_str=0.3, w_str_norm=0.2, fc_kernel="exp_floor", alpha=0.4, sigma_k=30.0,
                k_floor=0.2, net_gamma=0.3, net_k=5, net_ell=10.0)


@pytest.mark.parametrize("G", [S.G1, S.G2])
def test_calibrated_options_keep_g0_independence(geom, G):
    P = G.Params(density=0.5, T=300, **_cal_params(geom))
    sa = G(P).generate(geom, np.random.default_rng(1), 0.0).sc
    sb = G(P).generate(geom, np.random.default_rng(2), 0.0).sc
    f1 = G(P).generate(geom, np.random.default_rng(9), 0.0, sc=sa).fc
    f2 = G(P).generate(geom, np.random.default_rng(9), 0.0, sc=sb).fc
    assert np.array_equal(f1, f2)
    f3 = G(P).generate(geom, np.random.default_rng(9), 0.5, sc=sa).fc
    f4 = G(P).generate(geom, np.random.default_rng(9), 0.5, sc=sb).fc
    assert not np.allclose(f3, f4)


def test_exp_floor_input_covariance_psd_and_unit_diag(geom):
    Q = S.input_covariance(geom, 0.5, 25.0, 0.8, "exp_floor", 0.3)
    assert np.allclose(np.diag(Q), 1.0) and np.linalg.eigvalsh(Q).min() > -1e-10
    with pytest.raises(ValueError):
        S.input_covariance(geom, 0.8, 25.0, 1.0, "exp_floor", 0.3)
    C = S.network_component(geom, np.random.default_rng(0), 5, 10.0)
    assert np.allclose(np.diag(C), 1.0) and np.linalg.eigvalsh(C).min() > -1e-8


def test_empirical_weight_curve_recovered(geom):
    """Mean log weight follows the piecewise-linear curve (no fitness, no normalisation)."""
    kw = _cal_params(geom)
    kw.update(sigma_str=0.0, w_str_norm=0.0)
    P = S.G1Params(density=0.9, **kw)
    iu = np.triu_indices(geom.n, 1)
    res = []
    for r in range(20):
        sc = S.g1_sc(geom, P, np.random.default_rng(r))[0]
        m = sc[iu] > 0
        d, h, lw = geom.D[iu][m], geom.hemi_pair[iu][m], np.log(sc[iu][m])
        f = np.where(h == 1, np.interp(d, kw["w_knots_d"], kw["w_knots_inter"]),
                     np.interp(d, kw["w_knots_d"], kw["w_knots_intra"]))
        res.append(np.mean(lw - f))
    assert abs(np.mean(res)) < 0.05


def test_default_params_unchanged():
    p = S.G1Params()
    assert p.fc_kernel == "gauss" and p.w_model == "edr" and p.net_gamma == 0 and p.w_str_norm == 0
    assert S.G2Params().T_com == 0


def test_maxT_fwer_exact_under_exchangeability():
    """Regression test for the v0.2 max-T bug: with observed and null node statistics i.i.d. (exact
    exchangeability), the map-level rejection rate at alpha = .05 must be ~0.05 (v0.2 gave ~0.127)."""
    from scfc import benchmark as B
    rng = np.random.default_rng(0)
    rej = []
    for _ in range(1000):
        X = rng.standard_normal((100, 200))
        rej.append(B._maxT_p(X[0], X[1:], "two") <= 0.05)
    assert abs(np.mean(rej) - 0.05) < 4 * np.sqrt(0.05 * 0.95 / 1000)

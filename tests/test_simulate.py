"""Known-answer tests for scfc.simulate."""
import numpy as np
import pytest
import scipy.linalg as sla
from scipy import stats

from scfc import simulate as S


def test_synthetic_geometry_properties(geom100):
    g = geom100
    L = g.hemi == "L"
    assert np.allclose(g.centroids[~L], g.centroids[L] * [-1, 1, 1])        # RH mirrors LH
    assert np.allclose(np.linalg.norm(g.sphere, axis=1), 1)
    assert np.allclose(g.sa_axis[L], g.sa_axis[~L]) and g.sa_axis.min() == 0 and g.sa_axis.max() == 1
    assert np.array_equal(g.hemi_pair, (g.hemi[:, None] != g.hemi[None]).astype(int))


def test_g1_population_fc_equals_input_kernel_at_g0(geom100):
    """A = -I/τ  =>  C = Σ_geo/2  =>  corr(C) = Σ_geo exactly."""
    p = S.G1Params(interhemi_input=0.4, T=10)
    sc, _ = S.g1_sc(geom100, p, np.random.default_rng(0))
    _, pop = S.g1_fc_ou(sc, geom100, p, np.random.default_rng(1), 0.0)
    assert np.allclose(pop, S.input_covariance(geom100, p.alpha, p.sigma_k, 0.4), atol=1e-10)


def test_g1_exact_discretisation_moments():
    g = S.make_synthetic_geometry(10)
    p = S.G1Params(T=60000, density=0.4)
    rng = np.random.default_rng(3)
    sc, _ = S.g1_sc(g, p, rng)
    fc, pop = S.g1_fc_ou(sc, g, p, rng, 0.7)
    assert np.abs(fc - pop).max() < 0.03                                     # sample FC -> population FC
    N = g.n
    W = sc / np.linalg.eigvalsh(sc)[-1]
    A = -np.eye(N) + 0.7 * W
    C = sla.solve_continuous_lyapunov(A, -S.input_covariance(g, p.alpha, p.sigma_k))
    assert np.allclose(pop, S.cov2corr(C), atol=1e-10)


@pytest.mark.parametrize("gen", ["G1", "G2rate", "G2com", "G3"])
def test_g0_fc_independent_of_sc(geom100, gen):
    """With g = 0 the FC draw is the same function of the random stream whatever the SC (exact identity)."""
    rng = np.random.default_rng(0)
    sc1 = S.g1_sc(geom100, S.G1Params(), rng)[0]
    sc2 = S.g1_sc(geom100, S.G1Params(density=0.3), rng)[0]
    if gen == "G1":
        f = lambda sc, r: S.g1_fc_ou(sc, geom100, S.G1Params(T=200), r, 0.0)[0]
    elif gen == "G2rate":
        f = lambda sc, r: S.g2_fc_rate_hrf(sc, geom100, S.G2Params(T=100), r, 0.0)[0]
    elif gen == "G2com":
        f = lambda sc, r: S.g2_fc_communicability(sc, geom100, S.G2Params(T=200), r, 0.0)[0]
    else:
        f = lambda sc, r: S.sa_surrogate_fc(geom100.D, r, 12.0, 0.05, 0.5, 200, sc, 0.0)[0]
    a = f(sc1, np.random.default_rng(42))
    b = f(sc2, np.random.default_rng(42))
    assert np.allclose(a, b, atol=1e-10)
    if gen != "G3":   # and g > 0 does depend on SC
        f2 = {"G1": lambda sc, r: S.g1_fc_ou(sc, geom100, S.G1Params(T=200), r, 0.5)[0],
              "G2rate": lambda sc, r: S.g2_fc_rate_hrf(sc, geom100, S.G2Params(T=100), r, 0.5)[0],
              "G2com": lambda sc, r: S.g2_fc_communicability(sc, geom100, S.G2Params(T=200), r, 0.5)[0]}[gen]
        assert not np.allclose(f2(sc1, np.random.default_rng(42)), f2(sc2, np.random.default_rng(42)))


def test_edr_exact_density_and_topology_only(geom100):
    rng = np.random.default_rng(1)
    for dens in (0.05, 0.2):
        sc, _ = S.g1_sc(geom100, S.G1Params(density=dens), rng)
        iu = np.triu_indices(geom100.n, 1)
        assert (sc[iu] > 0).sum() == round(dens * iu[0].size)
    sc, _ = S.g1_sc(geom100, S.G1Params(distance_rule=False, density=0.3), rng)
    iu = np.triu_indices(geom100.n, 1); m = sc[iu] > 0
    assert abs(stats.spearmanr(np.log(sc[iu][m]), geom100.D[iu][m])[0]) < 0.1


def test_input_covariance_psd_and_hemi_attenuation(geom100):
    S_ = S.input_covariance(geom100, 0.6, 25.0, 0.3)
    assert np.linalg.eigvalsh(S_).min() > -1e-10 and np.allclose(np.diag(S_), 1)
    with pytest.raises(ValueError):
        S.input_covariance(geom100, 0.6, 25.0, 1.5)


def test_g2_growth_bookkeeping_matches_direct_computation(geom100):
    p = S.G2Params(density=0.1, gamma=1.0)
    N = geom100.n
    M = int(round(p.density * N * (N - 1) / 2))
    Pd = geom100.D.copy(); Pd[Pd > 0] **= p.eta; np.fill_diagonal(Pd, 0)
    rng = np.random.default_rng(0)
    A, C, k = S._grow_matching(Pd, M, p.gamma, p.eps, rng.random(M), rng.random(M))
    Ai = A.astype(int)
    assert Ai.sum() // 2 == M and np.array_equal(A, A.T) and not A.diagonal().any()
    CC = Ai @ Ai
    np.fill_diagonal(CC, 0)
    off = ~np.eye(N, dtype=bool)
    assert np.array_equal(C[off], CC[off]) and np.array_equal(k, Ai.sum(1))


def test_g2_homophily_raises_clustering(geom100):
    def clust(A):
        A = A.astype(float); k = A.sum(1)
        t = np.diag(A @ A @ A); return np.mean(np.where(k > 1, t / (k * (k - 1)), 0))
    rng = np.random.default_rng(1)
    c0 = clust(S.g2_sc(geom100, S.G2Params(gamma=0.0), rng) > 0)
    c1 = clust(S.g2_sc(geom100, S.G2Params(gamma=2.0), rng) > 0)
    assert c1 > c0


def test_hrf_shape():
    h = S.canonical_hrf(0.1)
    assert np.isclose(h.sum(), 1) and 4.0 < np.argmax(h) * 0.1 < 6.5 and h.min() < 0


def test_sa_fit_recovers_parameters(geom100):
    lam, inf = 14.0, 0.08
    Sg = inf + (1 - inf) * np.exp(-geom100.D / lam)
    l2, i2 = S.fit_sa_params(Sg, geom100.D)
    assert np.isclose(l2, lam, rtol=1e-3) and np.isclose(i2, inf, atol=1e-3)
    fc, tgt = S.sa_surrogate_fc(geom100.D, np.random.default_rng(0), lam, inf, 0.5, T=40000)
    assert np.linalg.eigvalsh(tgt).min() > 0 and np.abs(fc - tgt).max() < 0.05


def test_g1_calibration_recovers_known_parameters(geom200):
    true = S.G1Params(density=0.12, lam=25.0, lam_w=15.0, sigma_w=0.8, interhemi_logit=-2.0, sigma_deg=0.5,
                      alpha=0.5, sigma_k=20.0, interhemi_input=0.6, T=1200)
    rng = np.random.default_rng(11)
    sims = [S.G1(true).generate(geom200, rng, 0.0) for _ in range(4)]
    p, info = S.G1().calibrate([s.sc for s in sims], [s.fc for s in sims], geom200, np.random.default_rng(5))
    assert np.isclose(p.density, 0.12, atol=1e-3)
    assert np.isclose(p.lam, 25.0, rtol=0.10)
    assert np.isclose(p.lam_w, 15.0, rtol=0.10) and np.isclose(p.sigma_w, 0.8, rtol=0.05)
    assert np.isclose(p.interhemi_logit, -2.0, atol=0.3)
    assert np.isclose(p.sigma_deg, 0.5, atol=0.15)
    assert np.isclose(p.alpha, 0.5, atol=0.05) and np.isclose(p.sigma_k, 20.0, rtol=0.10)
    assert np.isclose(p.interhemi_input, 0.6, atol=0.1)


def test_g2_calibration_recovers_eta(geom100):
    true = S.G2Params(density=0.15, eta=-2.5, gamma=0.5, fc="communicability", T=1200)
    rng = np.random.default_rng(2)
    sims = [S.G2(true).generate(geom100, rng, 0.0) for _ in range(3)]
    p, info = S.G2().calibrate([s.sc for s in sims], [s.fc for s in sims], geom100, np.random.default_rng(3),
                               gamma_grid=(0.0, 0.5, 2.0))
    assert np.isclose(p.eta, -2.5, atol=0.4)
    assert abs(info["fitted_mean_length"] - info["targets"]["mean_edge_length"]) < 1.0


def test_corruption_is_distance_dependent(geom200):
    rng = np.random.default_rng(0)
    sc, _ = S.g1_sc(geom200, S.G1Params(), rng)
    sc2, info = S.corrupt_sc(sc, geom200.D, rng, fp_rate=0.05, fn_max=0.5)
    iu = np.triu_indices(geom200.n, 1)
    a, b = sc[iu] > 0, sc2[iu] > 0
    d = geom200.D[iu]
    assert info["n_fp"] == (b & ~a).sum() and info["n_fn"] == (a & ~b).sum()
    assert d[a & ~b].mean() > d[a & b].mean()                     # removed edges are longer
    assert d[b & ~a].mean() < d[~a].mean()                        # added edges are shorter than absent pairs
    fc = S.g1_fc_ou(sc, geom200, S.G1Params(T=300), rng, 0.0)[0]
    assert np.allclose(S.smooth_fc(fc, geom200.D, 1e-3), fc, atol=1e-8)
    sm = S.smooth_fc(fc, geom200.D, 10.0)
    assert np.allclose(np.diag(sm), 1) and fc[iu][d < 15].mean() < sm[iu][d < 15].mean()


def test_g_map_and_validation(geom100):
    g = S.g_map(geom100, "sa")
    assert np.isclose(g.min(), 0.15) and np.isclose(g.max(), 0.85)
    r = S.g_map(geom100, "random", rng=np.random.default_rng(0))
    assert np.allclose(np.sort(r), np.sort(g))
    with pytest.raises(ValueError):
        S._as_g(1.0, 5)

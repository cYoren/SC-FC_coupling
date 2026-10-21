"""Known-answer tests for scfc.nulls."""
import numpy as np
import pytest
from scipy import stats

from scfc import nulls as Nl
from scfc import simulate as S
from _exact_enum import enumerate_admissible, setup


@pytest.fixture(scope="module")
def sc200(geom200):
    return S.g1_sc(geom200, S.G1Params(interhemi_logit=-2.0), np.random.default_rng(4))[0]


@pytest.mark.parametrize("proposal", ["random", "targeted"])
@pytest.mark.parametrize("weight_mode", ["travel", "length_rank"])
@pytest.mark.parametrize("stratify", [False, True])
def test_rewire_exact_preservation(geom200, sc200, proposal, weight_mode, stratify):
    r = Nl.rewire_degree_length(sc200, geom200.D, np.random.default_rng(1), n_bins=32, attempts_per_edge=50,
                                proposal=proposal, weight_mode=weight_mode,
                                strata=geom200.hemi_pair if stratify else None)
    v = Nl.validate_rewire(sc200, r.sc, geom200.D)
    assert v["degree_equal"] and v["weight_multiset_equal"] and v["symmetric"] and v["zero_diag"]
    iu = np.triu_indices(geom200.n, 1)
    cls, _ = Nl.length_classes(geom200.D, geom200.D[iu][sc200[iu] > 0], 32,
                               strata=geom200.hemi_pair if stratify else None)
    c0 = np.bincount(cls[iu][sc200[iu] > 0])
    c1 = np.bincount(cls[iu][r.sc[iu] > 0], minlength=c0.size)
    assert np.array_equal(c0, c1)                                  # edges per length class exactly preserved
    assert (cls[iu][r.sc[iu] > 0] >= 0).all()                      # no edge outside the observed length range
    if stratify:
        assert np.isclose(geom200.hemi_pair[iu][r.sc[iu] > 0].mean(), geom200.hemi_pair[iu][sc200[iu] > 0].mean())
    assert r.frac_moved > 0.0


def test_targeted_chain_uniform_over_admissible_graphs():
    """Exact enumeration (62 admissible graphs): the MH-corrected targeted chain is uniform; the pilot's
    random-proposal chain is not (documented regression; reason for the default change)."""
    D, A, iu, cls = setup(5, 8, 8, 2)
    adm = enumerate_admissible(A, iu, cls)
    assert len(adm) == 62
    key = {c.astype(np.int64).tobytes(): n for n, c in enumerate(adm)}
    res = {}
    for prop, att in (("targeted", 300), ("random", 2000)):
        g = np.random.default_rng(105)
        cnt = np.zeros(len(adm))
        for _ in range(6000):
            r = Nl.rewire_degree_length(A, D, g, n_bins=2, attempts_per_edge=att, proposal=prop)
            cnt[key[np.flatnonzero(r.sc[iu] > 0).astype(np.int64).tobytes()]] += 1
        res[prop] = stats.chisquare(cnt).pvalue
    assert res["targeted"] > 1e-3
    assert res["random"] < 1e-6


def test_rewire_deterministic_given_generator(geom200, sc200):
    a = Nl.rewire_degree_length(sc200, geom200.D, np.random.default_rng(9), attempts_per_edge=20).sc
    b = Nl.rewire_degree_length(sc200, geom200.D, np.random.default_rng(9), attempts_per_edge=20).sc
    c = Nl.rewire_degree_length(sc200, geom200.D, np.random.default_rng(10), attempts_per_edge=20).sc
    assert np.array_equal(a, b) and not np.array_equal(a, c)
    with pytest.raises(TypeError):
        Nl.rewire_degree_length(sc200, geom200.D, 9)


def test_length_rank_preserves_weight_length_rank_relation(geom200, sc200):
    r = Nl.rewire_degree_length(sc200, geom200.D, np.random.default_rng(2), weight_mode="length_rank")
    iu = np.triu_indices(geom200.n, 1)
    m0, m1 = sc200[iu] > 0, r.sc[iu] > 0
    s0 = stats.spearmanr(sc200[iu][m0], geom200.D[iu][m0])[0]
    s1 = stats.spearmanr(r.sc[iu][m1], geom200.D[iu][m1])[0]
    assert np.isclose(s0, s1, atol=1e-12)                          # rank pairing identical by construction


def test_rewire_fine_bins_length_distribution_close(geom200, sc200):
    r = Nl.rewire_degree_length(sc200, geom200.D, np.random.default_rng(3), n_bins=32, attempts_per_edge=100,
                                strata=geom200.hemi_pair)
    assert r.ks_length < 0.03 and r.frac_moved > 0.3


def test_netneurotools_reference_preserves_degree(geom100):
    pytest.importorskip("netneurotools.networks")
    sc = S.g1_sc(geom100, S.G1Params(density=0.2), np.random.default_rng(5))[0]
    W, nr = Nl.rewire_netneurotools(sc, geom100.D, np.random.default_rng(1), n_bins=10)
    assert np.array_equal((W > 0).sum(1), (sc > 0).sum(1)) and nr > 0


def test_edge_shuffle_fc_properties(toy):
    g, sc, fc = toy
    F = Nl.edge_shuffle_fc(fc, sc, np.random.default_rng(0))
    iu = np.triu_indices(g.n, 1)
    m = sc[iu] > 0
    assert np.array_equal(F, F.T) and np.all(np.diag(F) == 1)
    assert np.array_equal(np.sort(F[iu][m]), np.sort(fc[iu][m]))
    assert np.array_equal(np.sort(F[iu][~m]), np.sort(fc[iu][~m]))


def test_perm_pvalue_known_values():
    null = np.array([[0.1], [0.5], [-0.6], [0.2]])
    assert Nl.perm_pvalue(np.array([0.55]), null, "two_abs")[0] == (1 + 1) / 5
    assert Nl.perm_pvalue(np.array([0.55]), null, "two")[0] == 2 * (1 + 0) / 5          # upper tail 1/5
    assert Nl.perm_pvalue(np.array([0.15]), null, "greater")[0] == (1 + 2) / 5
    assert Nl.perm_pvalue(np.array([0.15]), null, "two")[0] == 1.0                      # 2·min(3/5, 3/5) -> 1
    # null centred away from 0 (pilot global-partial failure mode): an observation far below the whole null is
    # significant under the equal-tail rule but gets p = 1 under the |.| rule
    shifted = np.linspace(0.08, 0.10, 39)[:, None]
    assert Nl.perm_pvalue(np.array([0.0]), shifted, "two")[0] == 2 / 40
    assert Nl.perm_pvalue(np.array([0.0]), shifted, "two_abs")[0] == 1.0


def test_rotations_and_spin_permutations(geom100):
    R = Nl.random_rotations(200, np.random.default_rng(0))
    assert np.allclose(R @ np.swapaxes(R, 1, 2), np.eye(3), atol=1e-10)
    assert np.allclose(np.linalg.det(R), 1)
    # Haar check: E[R] = 0
    assert np.abs(R.mean(0)).max() < 0.15
    x = np.arange(geom100.n, dtype=float)
    for method in ("vasa", "hungarian"):
        P = Nl.spin_permutations(geom100.sphere, geom100.hemi, 20, np.random.default_rng(1), method)
        assert all(np.array_equal(np.sort(p), np.arange(geom100.n)) for p in P)   # true permutations
        L = geom100.hemi == "L"
        assert all(set(p[L]) == set(np.flatnonzero(L)) for p in P)              # hemispheres kept separate
        assert np.array_equal(np.sort(x[P[0]]), x)
    # identity rotation -> identity assignment
    C = np.linalg.norm(geom100.sphere[:50, None] - geom100.sphere[None, :50], axis=-1)
    assert np.array_equal(Nl._vasa_assign(C), np.arange(50))


def test_hungarian_cost_not_worse_than_vasa(geom100):
    rng = np.random.default_rng(3)
    Rm = Nl.random_rotations(1, rng)[0]
    X = geom100.sphere[geom100.hemi == "L"]
    C = np.linalg.norm(X[:, None] - (X @ Rm.T)[None], axis=-1)
    from scipy.optimize import linear_sum_assignment
    h = linear_sum_assignment(C)[1]
    v = Nl._vasa_assign(C)
    assert C[np.arange(len(h)), h].sum() <= C[np.arange(len(v)), v].sum() + 1e-12


def test_sphere_centroids_from_vertex_labels():
    rng = np.random.default_rng(0)
    V = rng.standard_normal((5000, 3)); V /= np.linalg.norm(V, axis=1, keepdims=True); V *= 100
    lab = np.where(V[:, 2] > 80, 1, np.where(V[:, 0] > 80, 2, 0))   # disjoint caps
    c = Nl.sphere_centroids_from_vertex_labels(V, lab, [1, 2, 7])
    assert np.allclose(c[0] / 100, [0, 0, 1], atol=0.05) and np.allclose(c[1] / 100, [1, 0, 0], atol=0.05)
    assert np.isclose(np.linalg.norm(c[0]), 100, rtol=1e-3) and np.isnan(c[2]).all()


def test_moran_surrogates_preserve_mean_and_variance(geom100):
    V = Nl.moran_basis(geom100.D)
    x = S.gaussian_random_field(geom100.D, np.random.default_rng(1))
    sur = Nl.moran_surrogates(x, V, 50, np.random.default_rng(2))
    xc = x - x.mean()
    proj = V @ (V.T @ xc)                                          # part of x in the Moran space
    assert np.allclose(sur.mean(1), x.mean())
    assert np.allclose(((sur - x.mean()) ** 2).sum(1), (proj ** 2).sum())


def test_brainsmash_deterministic_and_map_tests(geom100):
    x = S.gaussian_random_field(geom100.D, np.random.default_rng(1))
    a = Nl.brainsmash_surrogates(x, geom100.D, 5, np.random.default_rng(3))
    b = Nl.brainsmash_surrogates(x, geom100.D, 5, np.random.default_rng(3))
    assert a.shape == (5, geom100.n) and np.array_equal(a, b)
    rho, p = Nl.map_null_test(x, x, a)
    assert np.isclose(rho, 1.0) and p <= 1 / 6 + 1e-12

"""Tests for scfc.empirical (weight nulls, group stats, spatial-null tester, held-out ΔR²) and run_empirical config."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest
from scipy import stats

from scfc import empirical as em
from scfc import nulls

ROOT = Path(__file__).parents[1]


def _dense_sc(N=60, density=0.9, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(N, 3)) * 30
    X[: N // 2, 0] = -np.abs(X[: N // 2, 0]) - 5
    X[N // 2:, 0] = np.abs(X[N // 2:, 0]) + 5
    D = np.sqrt(((X[:, None] - X[None]) ** 2).sum(-1))
    hemi = np.array(["L"] * (N // 2) + ["R"] * (N - N // 2))
    hp = (hemi[:, None] != hemi[None]).astype(int)
    iu = np.triu_indices(N, 1)
    W = np.zeros((N, N))
    keep = rng.random(iu[0].size) < density
    w = np.exp(-D[iu] / 40 + rng.normal(size=iu[0].size)) * np.exp(rng.normal(size=N)[iu[0]])  # node effects
    W[iu[0][keep], iu[1][keep]] = w[keep]
    W = W + W.T
    return W, D, hp


def _class_multisets(sc, D, hp, n_bins):
    N = sc.shape[0]
    iu = np.triu_indices(N, 1)
    m = sc[iu] > 0
    ei, ej = iu[0][m], iu[1][m]
    cls, _ = em.edge_classes(D, ei, ej, hp, n_bins)
    return {c: np.sort(sc[ei[cls == c], ej[cls == c]]) for c in np.unique(cls)}


@pytest.mark.parametrize("strength", ["none", "anneal"])
def test_weightperm_exact_invariants(strength):
    sc, D, hp = _dense_sc()
    r = em.length_binned_weight_permutation(sc, D, np.random.default_rng(1), strata=hp, n_bins=8, strength=strength)
    R = r.sc
    assert np.array_equal(R > 0, sc > 0)                        # binary graph unchanged
    assert np.array_equal(R, R.T) and np.all(np.diag(R) == 0)
    a, b = _class_multisets(sc, D, hp, 8), _class_multisets(R, D, hp, 8)
    assert a.keys() == b.keys()
    for c in a:                                                  # exact multiset per (bin, stratum) class
        assert np.array_equal(a[c], b[c])
    assert r.frac_weight_changed > 0.8
    assert r.frac_edges_moved == 0.0


def test_weightperm_classes_do_not_mix_strata():
    sc, D, hp = _dense_sc()
    N = sc.shape[0]
    iu = np.triu_indices(N, 1)
    m = sc[iu] > 0
    cls, info = em.edge_classes(D, iu[0][m], iu[1][m], hp, 8)
    st = hp[iu][m]
    for c in np.unique(cls):
        assert np.unique(st[cls == c]).size == 1
    assert info["bins_per_stratum"] == {0: 8, 1: 8}


def test_weightperm_deterministic_and_rng_type():
    sc, D, hp = _dense_sc()
    r1 = em.length_binned_weight_permutation(sc, D, np.random.default_rng(5), strata=hp, strength="anneal")
    r2 = em.length_binned_weight_permutation(sc, D, np.random.default_rng(5), strata=hp, strength="anneal")
    assert np.array_equal(r1.sc, r2.sc)
    with pytest.raises(TypeError):
        em.length_binned_weight_permutation(sc, D, 5)


def test_strength_variant_restores_strength():
    sc, D, hp = _dense_sc(N=80)
    rng = np.random.default_rng(2)
    r0 = em.length_binned_weight_permutation(sc, D, rng, strata=hp, n_bins=8, strength="none")
    r1 = em.length_binned_weight_permutation(sc, D, rng, strata=hp, n_bins=8, strength="anneal",
                                             anneal_iter_per_edge=100)
    assert r1.strength_rel_err < 0.2 * r0.strength_rel_err
    assert r1.strength_corr > 0.98
    s1 = r1.sc.sum(1)
    assert abs(np.linalg.norm(s1 - sc.sum(1)) / np.linalg.norm(sc.sum(1)) - r1.strength_rel_err) < 1e-12


def test_weightperm_removes_node_specific_weight_effect():
    # weights carry a node effect; after permutation, node mean log weight (net of distance) is ~unrelated
    sc, D, hp = _dense_sc(N=80, seed=3)
    r = em.length_binned_weight_permutation(sc, D, np.random.default_rng(0), strata=hp, n_bins=16)
    L0 = np.where(sc > 0, np.log(np.where(sc > 0, sc, 1)), np.nan)
    L1 = np.where(r.sc > 0, np.log(np.where(r.sc > 0, r.sc, 1)), np.nan)
    n0, n1 = np.nanmean(L0, 1), np.nanmean(L1, 1)
    assert np.corrcoef(n0, n1)[0, 1] < 0.6 < np.corrcoef(n0, np.nanmean(L0, 1))[0, 1]


def test_count_changed_and_derangement():
    sc, D, hp = _dense_sc()
    c = em.count_changed(sc, sc)
    assert c["frac_binary_moved"] == 0 and c["frac_weight_changed"] == 0
    rng = np.random.default_rng(0)
    for n in (2, 3, 10):
        for _ in range(50):
            p = em.random_derangement(n, rng)
            assert sorted(p) == list(range(n)) and not np.any(p == np.arange(n))


def test_bh_fdr_matches_statsmodels():
    from statsmodels.stats.multitest import multipletests
    p = np.random.default_rng(0).random(200) ** 3
    p[5] = np.nan
    q = em.bh_fdr(p)
    v = np.isfinite(p)
    assert np.isnan(q[5])
    assert np.allclose(q[v], multipletests(p[v], method="fdr_bh")[1])


def test_group_node_stats_matches_scipy():
    rng = np.random.default_rng(0)
    X = np.tanh(rng.normal(0.1, 0.3, size=(10, 50)))
    X[2, 3] = np.nan
    st = em.group_node_stats(X, "fisher")
    Z = np.arctanh(X)
    for j in (0, 3, 17):
        z = Z[:, j][np.isfinite(Z[:, j])]
        t, p = stats.ttest_1samp(z, 0)
        assert np.isclose(st["t"][j], t) and np.isclose(st["p"][j], p) and st["n"][j] == z.size
    st2 = em.group_node_stats(X, "none")
    assert np.allclose(st2["mean"], np.nanmean(X, 0))


def test_spatial_tester_matches_reference():
    rng = np.random.default_rng(0)
    target = rng.normal(size=100)
    S = rng.normal(size=(500, 100))
    T = em.SpatialNullTester(target, {"a": S})
    m = target + rng.normal(size=100) * 3
    out = T.test(m)
    rho, p = nulls.map_null_test(m, target, S)
    assert np.isclose(out["rho"], rho) and np.isclose(out["p_a"], p)
    m2 = m.copy()
    m2[[1, 7]] = np.nan                                  # NaN fallback path
    out2 = T.test(m2)
    rho2, p2 = nulls.map_null_test(m2, target, S)
    assert np.isclose(out2["rho"], rho2) and np.isclose(out2["p_a"], p2) and out2["n_nodes"] == 98


def test_bootstrap_rho_contains_point_estimate():
    rng = np.random.default_rng(0)
    target = np.arange(50.0)
    maps = np.tanh(0.004 * target[None] + rng.normal(0, 0.3, (12, 50)))
    lo, hi, b, ex = em.bootstrap_rho(maps, target, np.random.default_rng(1), 500)
    g = np.arctanh(maps).mean(0)
    rho = stats.spearmanr(g, target)[0]
    assert lo <= rho <= hi and b.size == 500
    assert ex["boot_mean"] < rho                       # attenuation of the resampled group map (documented)


def test_heldout_delta_r2_null_and_signal():
    sc, D, hp = _dense_sc(N=50, seed=4)
    N = sc.shape[0]
    rng = np.random.default_rng(0)
    iu = np.triu_indices(N, 1)

    def fc_from(logsc_weight, s):
        z = np.zeros((N, N))
        lw = np.log10(np.where(s > 0, s, 1.0))
        z[iu] = 0.8 * np.exp(-D[iu] / 30) + logsc_weight * lw[iu] + rng.normal(0, 0.1, iu[0].size)
        z = z + z.T
        r = np.tanh(z)
        np.fill_diagonal(r, 1)
        return r

    scs = [em.length_binned_weight_permutation(sc, D, np.random.default_rng(i), strata=hp, n_bins=8).sc
           for i in range(6)]
    null = em.heldout_delta_r2(scs, [fc_from(0.0, s) for s in scs], D, hp, df=3)
    sig = em.heldout_delta_r2(scs, [fc_from(0.1, s) for s in scs], D, hp, df=3)
    assert abs(np.mean([r["delta_r2"] for r in null])) < 0.01
    assert np.mean([r["delta_r2"] for r in sig]) > 0.05
    assert all(r["beta_logsc"] > 0 for r in sig)


def _load_runner():
    spec = importlib.util.spec_from_file_location("run_empirical", ROOT / "scripts" / "run_empirical.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_configs_validate_and_template_refuses():
    import yaml
    run = _load_runner()
    cfg = yaml.safe_load((ROOT / "configs" / "empirical_exploration.yaml").read_text())
    assert run.validate_config(cfg)
    assert cfg["label"] == "EXPLORATORY"
    tpl = yaml.safe_load((ROOT / "configs" / "empirical_confirmatory_TEMPLATE.yaml").read_text())
    with pytest.raises(ValueError, match="placeholder"):
        run.validate_config(tpl)
    tpl["primary_estimator"] = "gsfc_spline"
    with pytest.raises(PermissionError):                 # no unlock in tests (conftest)
        run.validate_config(tpl)
    bad = dict(cfg, label="CONFIRMATORY")
    with pytest.raises(ValueError):
        run.validate_config(bad)
    # exploration and template differ only in the declared keys
    for k in ("estimators", "estimator_kwargs", "group", "sa_axis", "heldout_dr2", "seeds", "atlas", "centroids"):
        if k == "group":
            assert {kk: v for kk, v in cfg[k].items() if kk != "n_boot"} == \
                   {kk: v for kk, v in tpl[k].items() if kk != "n_boot"}
        else:
            assert cfg[k] == tpl[k], k
    assert cfg["negative_control"]["nulls"] == tpl["negative_control"]["nulls"]


def test_subject_maps_and_group_pipeline_on_synthetic():
    run = _load_runner()
    sc, D, hp = _dense_sc(N=40, seed=7)
    cfg = {"estimators": run.KNOWN_ESTIMATORS,
           "estimator_kwargs": {"gsfc_spline": {"df": 3, "zero": "mask"}, "vr_dR2_spline": {"df": 3}},
           "group": {"fdr_alpha": 0.05, "transform": {"vr_r2": "none", "vr_dR2_spline": "none"}}}
    fns = run.estimator_fns(cfg)
    rng = np.random.default_rng(0)
    maps = []
    for s in range(4):
        x = rng.normal(size=(300, 40))
        fc = np.corrcoef(x.T)
        v, p, k = run.subject_maps(sc, fc, D, hp, fns)
        assert v.shape == p.shape == (6, 40)
        assert np.all(np.isnan(p[4:]))                    # vr_* report no parametric p
        maps.append(v)
    maps = np.stack(maps, 1)
    target = rng.normal(size=40)
    T = em.SpatialNullTester(target, {"x": rng.normal(size=(99, 40))})
    rows, nodes = run.group_pipeline(maps, list(fns), cfg, T, target, np.random.default_rng(1), n_boot=20)
    assert [r["estimator"] for r in rows] == list(fns)
    assert all(0 < r["p_x"] <= 1 and "boot_bca_lo" in r for r in rows)

"""Unit tests for Amendment 1 certification logic (scfc.benchmark.certify_amended)."""
import numpy as np
import pandas as pd

from scfc import benchmark as B


def _cells():
    return [B.Cell(id="S2_G1_g0.00", scenario="S2", generator="G1", g=0.0),
            B.Cell(id="S6_G1_dens0.35_g0.00", scenario="S6", generator="G1", g=0.0, params={"density": 0.35}),
            B.Cell(id="S6_G1_dens0.95_g0.00", scenario="S6", generator="G1", g=0.0, params={"density": 0.95}),
            B.Cell(id="S8_G1_mismatch", scenario="S8", generator="G1", g=0.5, mismatch="independent"),
            B.Cell(id="S4_G1_g0.50", scenario="S4", generator="G1", g=0.5)]


def _summary(node, fwer, spin, smash, rho, n=200, est="gsfc_spline", inf="parametric"):
    rows = []
    for cid in node:
        for metric, lab, val in (("node_reject", inf, node[cid]), ("map_fwer_any", inf, fwer[cid]),
                                 ("map_sa_reject", "spin", spin[cid]), ("map_sa_reject", "smash", smash[cid]),
                                 ("map_sa_rho", "none", rho[cid])):
            rows.append(dict(scenario=cid.split("_")[0], generator="G1", cell=cid, estimator=est, inference=lab,
                             n_nodes=200, g=0.0, metric=metric, mean=val, std=0.0, n_reps=n, mc_se=0.0, density=0.5))
    return pd.DataFrame(rows)


IDS = ["S2_G1_g0.00", "S6_G1_dens0.95_g0.00", "S8_G1_mismatch"]   # amended null cells (0.35 not in grid)
CFG = {"certification": {}}


def _ok(v=0.05):
    return {c: v for c in IDS}


def test_null_cell_set_includes_s8_and_amended_grid_only():
    ids = {c.id for c in B.amended_null_cells(_cells())}
    assert ids == set(IDS)


def test_calibrated_pair_admissible():
    s = _summary(_ok(), _ok(), _ok(), _ok(), _ok(0.0))
    r = B.certify_amended(s, _cells(), CFG).iloc[0]
    assert r.admissible and r.full_coverage and r.n_null_cells == 3


def test_node_point_estimate_band():
    node = _ok(); node["S8_G1_mismatch"] = 0.08
    r = B.certify_amended(_summary(node, _ok(), _ok(), _ok(), _ok(0.0)), _cells(), CFG).iloc[0]
    assert not r.admissible and "node@S8_G1_mismatch" in r.failures


def test_map_level_binomial_tolerates_noise_but_catches_liberal_cells():
    # 0.09 at n = 200 (18/200) is not significantly > 0.075 at 0.05/3; pooled stays in band -> admissible
    fw = _ok(0.05); fw["S2_G1_g0.00"] = 0.09
    r = B.certify_amended(_summary(_ok(), fw, _ok(), _ok(), _ok(0.0)), _cells(), CFG).iloc[0]
    assert r.admissible
    # 0.20 (40/200) is liberal: binomial P(X >= 40 | 200, .075) << 0.05/3
    fw["S2_G1_g0.00"] = 0.20
    r = B.certify_amended(_summary(_ok(), fw, _ok(), _ok(), _ok(0.0)), _cells(), CFG).iloc[0]
    assert not r.admissible and "binom" in r.failures


def test_conservative_cells_reported_not_disqualifying_but_pooled_band_applies():
    sp = _ok(0.05); sp["S2_G1_g0.00"] = 0.01
    r = B.certify_amended(_summary(_ok(), _ok(), sp, _ok(), _ok(0.0)), _cells(), CFG).iloc[0]
    assert r.admissible and r.n_conservative == 1
    sp = {c: 0.01 for c in IDS}               # pooled 0.01 < 0.025 -> fails
    r = B.certify_amended(_summary(_ok(), _ok(), sp, _ok(), _ok(0.0)), _cells(), CFG).iloc[0]
    assert not r.admissible and "pooled" in r.failures


def test_rho_bound_per_cell():
    rho = _ok(0.0); rho["S6_G1_dens0.95_g0.00"] = -0.06
    r = B.certify_amended(_summary(_ok(), _ok(), _ok(), _ok(), rho), _cells(), CFG).iloc[0]
    assert not r.admissible and "rho@S6_G1_dens0.95_g0.00" in r.failures


def test_binomial_pvalue_exact():
    from scipy import stats
    assert np.isclose(B._binom_liberal_p(18, 200, 0.075), stats.binom.sf(17, 200, 0.075))
    assert B._binom_liberal_p(0, 200, 0.075) == 1.0

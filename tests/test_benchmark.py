"""Tests for scfc.benchmark: registry, determinism, tidy schema, resumability, certification logic."""
import numpy as np
import pandas as pd
import pytest

from scfc import benchmark as B

TINY = dict(reps=2, rep_block=1, workers=1, estimators=["raw_pearson_nonzero", "gsfc_spline", "dR2_cv"],
            global_estimators=["g_raw_pearson_nonzero", "g_gsfc_spline"],
            inference={"edge_shuffle": {"n_perm": 39}, "rewire": {"n_null": 9, "attempts_per_edge": 20},
                       "spatial": {"n_spin": 19, "n_smash": 19, "n_smash_grf": 9}})


def test_registry_covers_s1_to_s11_for_each_generator():
    cells = B.build_cells(B.load_config(None))
    for gen in ("G1", "G2"):
        scen = {c.scenario for c in cells if c.generator == gen}
        assert scen == {f"S{i}" for i in range(1, 12)}
    ids = [c.id for c in cells]
    assert len(ids) == len(set(ids))
    byid = {c.id: c for c in cells}
    assert byid["S2_G1_g0.00"].is_null and not byid["S4_G1_g0.50"].is_null
    assert not byid["S8_G1_mismatch"].is_null and not byid["S4_G1_map_random"].is_null
    assert byid["S10_G2_hubs_sa_g0.00"].is_null and byid["S11_G1_corrupt_g0.00"].corrupt


def test_analyse_rep_deterministic_and_tidy():
    cfg = B.load_config(None, **TINY)
    cell = {c.id: c for c in B.build_cells(cfg)}["S9_G1_grf_targets_g0.00"]
    a = B.analyse_rep(cfg, cell, 0)
    b = B.analyse_rep(cfg, cell, 0)
    da, db = (pd.DataFrame(x, columns=B.TIDY_COLUMNS) for x in (a, b))
    keep = ~da.metric.str.startswith("t_")                            # timings differ
    pd.testing.assert_frame_equal(da[keep].reset_index(drop=True), db[keep].reset_index(drop=True))
    assert set(da.inference) >= {"parametric", "edge_shuffle", "rewire", "spin", "smash", "naive", "sign_rule"}
    assert {"node_reject", "map_bh_any", "map_fwer_any", "map_sa_rho", "map_grf_reject", "global_reject"} <= set(da.metric)
    assert da[da.metric.isin(["node_reject", "map_bh_any", "map_fwer_any", "global_reject"])]["value"].between(0, 1).all()


def test_maxT_known_values():
    null = np.array([[0.0, 1.0], [1.0, 0.0], [2.0, -1.0], [-1.0, 2.0]])     # per node mean .5, sd ~1.118
    obs = np.array([10.0, 0.5])
    assert B._maxT_p(obs, null, "two") == 1 / 5                              # obs max exceeds all null maxima
    assert B._maxT_p(np.array([0.5, 0.5]), null, "two") == 1.0


def test_run_is_resumable_and_summarises(tmp_path):
    cfg = B.load_config(None, output_dir=str(tmp_path), scenarios=["S2"], generators=["G1"], **TINY)
    logs = []
    df = B.run(cfg, log=logs.append)
    assert "1 cells, 2 pending blocks" in logs[0]
    assert list(df.columns) == B.TIDY_COLUMNS and df.rep.nunique() == 2
    logs2 = []
    df2 = B.run(cfg, log=logs2.append)
    assert "0 pending blocks" in logs2[0] and len(df2) == len(df)
    s = B.summarise(df)
    assert {"mean", "mc_se", "n_reps"} <= set(s.columns) and (s.n_reps == 2).all()
    cert = B.certify(s, B.build_cells(cfg), cfg)
    assert {"estimator", "inference", "admissible", "failures"} <= set(cert.columns)


def _summ(rows):
    return pd.DataFrame(rows, columns=["scenario", "generator", "cell", "estimator", "inference", "n_nodes", "g",
                                       "metric", "mean", "mc_se"])


def test_certification_rule_known_verdicts():
    cfg = B.load_config(None)
    cells = [B.Cell("A", "S2", "G1", 0.0), B.Cell("Bc", "S2", "G2", 0.0), B.Cell("C", "S4", "G1", 0.5)]
    rows = []
    for c, ok in (("A", True), ("Bc", True)):
        for est in ("gsfc_spline", "raw_pearson_nonzero"):
            bad = est == "raw_pearson_nonzero"
            rows += [("S2", "G", c, est, "parametric", 200, 0.0, "node_reject", 0.9 if bad else 0.05, 0.01),
                     ("S2", "G", c, est, "parametric", 200, 0.0, "map_bh_any", 0.05, 0.01),
                     ("S2", "G", c, est, "parametric", 200, 0.0, "map_fwer_any", 0.05, 0.01),
                     ("S2", "G", c, est, "rewire", 200, 0.0, "map_fwer_any", 0.01, 0.01),
                     ("S2", "G", c, est, "parametric", 200, 0.0, "min_attainable_p", 0.0, 0.0),
                     ("S2", "G", c, est, "rewire", 200, 0.0, "node_reject", 0.05, 0.01),
                     ("S2", "G", c, est, "rewire", 200, 0.0, "min_attainable_p", 0.01, 0.0),
                     ("S2", "G", c, est, "spin", 200, 0.0, "map_sa_reject", 0.05, 0.01),
                     ("S2", "G", c, est, "smash", 200, 0.0, "map_sa_reject", 0.05, 0.01),
                     ("S2", "G", c, est, "none", 200, 0.0, "map_sa_rho", 0.01, 0.01)]
    # the non-null cell C is ignored even with a huge rejection rate
    rows.append(("S4", "G1", "C", "gsfc_spline", "parametric", 200, 0.5, "node_reject", 0.9, 0.01))
    cert = B.certify(_summ(rows), cells, cfg).set_index(["estimator", "inference"])
    assert cert.loc[("gsfc_spline", "parametric"), "admissible"]
    assert not cert.loc[("raw_pearson_nonzero", "parametric"), "admissible"]
    assert not cert.loc[("gsfc_spline", "rewire"), "admissible"]           # max-T FWER 0.01 < 0.025
    assert "fwer@" in cert.loc[("gsfc_spline", "rewire"), "failures"]
    cfg_bh = B.load_config(None, certification={"map_metrics": ["map_bh_any"]})
    cert_bh = B.certify(_summ(rows), cells, cfg_bh).set_index(["estimator", "inference"])
    assert "p resolution" in cert_bh.loc[("gsfc_spline", "rewire"), "failures"]   # BH not evaluable at P=99
    # S-A association beyond the margin makes every inference inadmissible
    rows2 = [r if r[7] != "map_sa_rho" or r[3] != "gsfc_spline" else r[:8] + (0.2, 0.01) for r in rows]
    cert2 = B.certify(_summ(rows2), cells, cfg).set_index(["estimator", "inference"])
    assert not cert2.loc[("gsfc_spline", "parametric"), "admissible"]

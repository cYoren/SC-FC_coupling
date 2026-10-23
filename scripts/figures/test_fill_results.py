"""Known-answer tests for fill_results.py (run: python -m pytest scripts/figures/test_fill_results.py)."""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import fill_results as F  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]


def _decision(tmp, label="CONFIRMATORY"):
    row = dict(label=label, dataset="mica-mics", primary_estimator="gsfc_spline", n_subjects=40, rho_SA=-0.1234,
               boot_bca_lo=-0.3, boot_bca_hi=0.05, p_spin_vasa=0.2, p_smash=0.0004, p_weightperm=0.002, K_null=1000,
               conjunction_met=False, raw_rho_SA=-0.2, h2_raw_reject_rate=0.9, h2_p_raw_gt_band=1e-30,
               h2_p_raw_holm=2e-30, h2_primary_reject_rate=0.05, h2_p_primary_gt_band=0.99, h2_supported=True,
               h3_obs_dr2=0.01, h3_null_q95=0.001, h3_p=0.001, h3_p_holm=0.002, h3_supported=True)
    pd.DataFrame([row, {**row, "dataset": "domhof-ebrains"}]).assign(replication_success=False).to_csv(
        tmp / "decision.csv", index=False)
    for f in ("group_sa.csv", "negative_control_reps.csv", "heldout_dr2.csv"):
        pd.DataFrame(dict(label=[label])).to_csv(tmp / f, index=False)


def test_formatting():
    assert F.fmt(-0.1234, "f3") == "\\ensuremath{-}0.123"
    assert F.fmt(0.0004, "p") == "\\ensuremath{4.00\\times10^{-4}}"
    assert F.fmt(False, "met") == "not met" and F.fmt("True", "supported") == "supported"


def test_main_tex_keys_all_specified():
    used = F.keys_in_tex(ROOT / "manuscript" / "main.tex")
    names = {k.name for k in F.build_spec({"weak": 0.25, "moderate": 0.5, "strong": 0.85})}
    assert used and set(used) <= names


def test_firewall_and_missing_keys(tmp_path):
    _decision(tmp_path, "EXPLORATORY")
    assert F.main(["--results", str(tmp_path), "--sections", "empirical", "--out", str(tmp_path / "results_macros.tex")]) == 2
    _decision(tmp_path, "CONFIRMATORY")
    # group_sa etc. lack columns -> loud failure, nothing written
    out = tmp_path / "results_macros.tex"
    assert F.main(["--results", str(tmp_path), "--sections", "empirical", "--out", str(out)]) == 2
    assert not out.exists()

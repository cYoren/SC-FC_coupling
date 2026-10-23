import importlib.util, pathlib, pandas as pd, pytest
spec = importlib.util.spec_from_file_location("re_", pathlib.Path(__file__).parents[1] / "scripts" / "run_empirical.py")
RE = importlib.util.module_from_spec(spec); spec.loader.exec_module(RE)

def _q(tmp_path, label="CONFIRMATORY"):
    p = tmp_path / "q.csv"
    pd.DataFrame(dict(label=label, dataset=["mica-mics"] * 3, subject=["HC003", "HC004", "HC005"],
                      exclude=[False, True, False], exclusion_reasons=["", "R4", ""],
                      sensitivity_flags=["", "", "F1"])).to_csv(p, index=False)
    return str(p)

def test_excludes_and_flags(tmp_path):
    cfg = dict(label="CONFIRMATORY", qc_exclusion=_q(tmp_path))
    kept, dropped = RE.apply_qc(cfg, {"mica-mics": ["HC003", "HC004", "HC005"]})
    assert kept["mica-mics"] == ["HC003", "HC005"] and dropped["mica-mics"] == ["HC004"]
    cfg["qc_drop_flagged"] = True
    kept, _ = RE.apply_qc(cfg, {"mica-mics": ["HC003", "HC004", "HC005"]})
    assert kept["mica-mics"] == ["HC003"]

def test_confirmatory_requires_qc_and_coverage(tmp_path):
    with pytest.raises(ValueError):
        RE.apply_qc(dict(label="CONFIRMATORY"), {"mica-mics": ["HC003"]})
    with pytest.raises(ValueError):
        RE.apply_qc(dict(label="CONFIRMATORY", qc_exclusion=_q(tmp_path)), {"mica-mics": ["HC009"]})
    with pytest.raises(ValueError):
        RE.apply_qc(dict(label="CONFIRMATORY", qc_exclusion=_q(tmp_path, "EXPLORATORY")), {"mica-mics": ["HC003"]})

def test_exploration_without_qc_passes_through():
    kept, dropped = RE.apply_qc(dict(label="EXPLORATORY"), {"mica-mics": ["HC001"]})
    assert kept == {"mica-mics": ["HC001"]} and dropped == {}

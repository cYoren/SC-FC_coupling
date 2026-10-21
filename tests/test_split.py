import hashlib
import json

import pytest

from scfc.io import split as sp

# Known answers recorded in split_manifest.json on 2026-10-20 (before downloads).
MICA_EXPL = ["HC001", "HC002", "HC006", "HC007", "HC012", "HC024", "HC026", "HC036", "HC038", "HC047"]
DOM_EXPL = ["000", "052", "057", "059", "062", "104", "124", "132", "154", "187"]


def test_manifest_known_answer():
    man = sp.load_manifest()
    assert man["datasets"]["mica-mics"]["exploration"] == MICA_EXPL
    assert man["datasets"]["domhof-ebrains"]["exploration"] == DOM_EXPL
    assert man["datasets"]["mica-mics"]["n_subjects"] == 50
    assert man["datasets"]["domhof-ebrains"]["n_subjects"] == 200


def test_rule_independent_recomputation():
    """Re-derive the split with hashlib directly (not via compute_split)."""
    for ds, seeds, subjects, expected in (
        ("mica-mics", ["HC001", "HC002"], [f"HC{i:03d}" for i in range(1, 51)], MICA_EXPL),
        ("domhof-ebrains", ["000"], [f"{i:03d}" for i in range(200)], DOM_EXPL),
    ):
        h = {s: hashlib.sha256(f"{ds}:{s}:scfc-split-v1".encode()).hexdigest() for s in subjects}
        rest = sorted([s for s in subjects if s not in seeds], key=lambda s: int(h[s], 16))
        assert sorted(seeds + rest[: 10 - len(seeds)]) == expected


def test_sets_disjoint_and_complete():
    man = sp.load_manifest()
    for rec in man["datasets"].values():
        e, c = set(rec["exploration"]), set(rec["confirmatory"])
        assert not e & c
        assert len(e) == 10 and len(e | c) == rec["n_subjects"]
        assert set(rec["seeds"]) <= e


def test_firewall_raises_for_confirmatory():
    with pytest.raises(sp.FirewallError):
        sp.check_access("mica-mics", "HC003")
    with pytest.raises(sp.FirewallError):
        sp.check_access("domhof-ebrains", "001")


def test_firewall_allows_exploration():
    d = sp.check_access("mica-mics", "HC001")
    assert d.partition == "exploration" and d.unlock_id is None


def test_unlock_env(monkeypatch):
    monkeypatch.setenv(sp.UNLOCK_ENV, "   ")
    with pytest.raises(sp.FirewallError):
        sp.check_access("mica-mics", "HC003")
    monkeypatch.setenv(sp.UNLOCK_ENV, "osf.io/abcde")
    d = sp.check_access("mica-mics", "HC003")
    assert d.partition == "confirmatory" and d.unlock_id == "osf.io/abcde"


def test_unknown_subject_raises():
    with pytest.raises(KeyError):
        sp.check_access("mica-mics", "HC999")


def test_tampered_manifest_detected(tmp_path, monkeypatch):
    man = json.loads(sp.manifest_path().read_text())
    rec = man["datasets"]["mica-mics"]
    rec["exploration"][-1], rec["confirmatory"][0] = rec["confirmatory"][0], rec["exploration"][-1]
    rec["exploration"].sort()
    p = tmp_path / "m.json"
    p.write_text(json.dumps(man))
    monkeypatch.setenv("SCFC_SPLIT_MANIFEST", str(p))
    with pytest.raises(RuntimeError):
        sp.load_manifest()

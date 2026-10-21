import numpy as np
import pytest

from scfc import atlas as at, geometry as geo, provenance
from scfc.io import ebrains, split


def _raw(root, f):
    return np.loadtxt(root / f"100-Schaefer17Networks/{f}")


def test_load_sub000(domhof_root):
    c = ebrains.load_domhof("000", "schaefer100", root=domhof_root)
    assert c.sc.shape == (100, 100) and c.gd is None
    assert np.array_equal(c.sc, c.sc.T) and np.all(np.diag(c.sc) == 0)
    assert np.all(np.diag(c.fc) == 1) and np.all(c.sc == np.round(c.sc))
    assert c.labels == at.get_atlas("schaefer100").labels


def test_17_to_7_round_trip(domhof_root):
    c = ebrains.load_domhof("000", "schaefer100", root=domhof_root)
    raw = _raw(domhof_root, "1StructuralConnectivity/000/Counts.csv")
    perm = at.map_17_to_7(100)
    inv = np.argsort(perm)
    back = c.sc[np.ix_(inv, inv)]
    off = ~np.eye(100, dtype=bool)
    assert np.array_equal(back[off], raw[off])
    rawfc = _raw(domhof_root, "2FunctionalConnectivity/000/EmpCorrFC_concatenated.csv")
    assert np.allclose(c.fc[np.ix_(inv, inv)][off], rawfc[off])


def test_mapping_labels_consistent():
    import pandas as pd
    m = pd.read_csv(at._data_dir() / "schaefer100_17to7.csv")
    # hemisphere token must agree between paired 17- and 7-network labels
    assert all(a.split("_")[1] == b.split("_")[1] for a, b in zip(m.label17, m.label7))
    assert m.dice.min() == 1.0


def test_order_against_geometry(domhof_root):
    """Mapped Lengths correlate with MNI Euclidean distance much better than
    unmapped (17-network-order) Lengths."""
    c = ebrains.load_domhof("000", "schaefer100", root=domhof_root)
    E = geo.euclidean(at.get_atlas("schaefer100").centroids_mni)
    raw = _raw(domhof_root, "1StructuralConnectivity/000/Lengths.csv")
    cnt = _raw(domhof_root, "1StructuralConnectivity/000/Counts.csv")
    off = ~np.eye(100, dtype=bool)
    m = np.isfinite(c.length) & off
    r_map = np.corrcoef(c.length[m], E[m])[0, 1]
    m2 = (cnt > 0) & off
    r_raw = np.corrcoef(raw[m2], E[m2])[0, 1]
    assert r_map > 0.7 and r_map > r_raw + 0.3


def test_hcp_gate_and_firewall():
    with pytest.raises(ebrains.HCPTermsNotAccepted):
        ebrains.download_domhof(["000"], "schaefer200")
    with pytest.raises(split.FirewallError):
        ebrains.download_domhof(["001"], "schaefer200", accept_hcp_terms=True)
    with pytest.raises(split.FirewallError):
        ebrains.load_domhof("001", "schaefer100")
    with pytest.raises(ValueError):
        ebrains.load_domhof("000", "schaefer400")


def test_provenance_log_written(domhof_root):
    ebrains.load_domhof("000", "schaefer100", root=domhof_root)
    recs = provenance.read_log()
    assert recs[-1]["dataset"] == "domhof-ebrains" and recs[-1]["subject"] == "000"
    assert set(recs[-1]["files"]) == {"sc", "fc", "length"}

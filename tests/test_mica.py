import json

import numpy as np
import pytest

from scfc import atlas as at, geometry as geo, provenance
from scfc.io import mica, split


def _raw(root, kind):
    return mica.read_matrix(root / mica.member_name("HC001", "schaefer100", kind)[len("micapipe/"):])


def test_from_upper_known_answer():
    m = np.array([[1., 2, 3], [0, 4, 5], [0, 0, 6]])
    assert mica.from_upper(m).tolist() == [[1, 2, 3], [2, 4, 5], [3, 5, 6]]
    with pytest.raises(ValueError):
        mica.from_upper(np.ones((3, 3)))


@pytest.mark.parametrize("n,mw,mwgd", [(100, [14, 65], [0, 51]), (200, [14, 115], [0, 101]), (400, [14, 215], [0, 201])])
def test_layout(n, mw, mwgd):
    lay = mica.layout(n)
    assert lay["medial_scfc"].tolist() == mw and lay["medial_gd"].tolist() == mwgd
    assert lay["n_scfc"] == 14 + 2 + n and lay["n_gd"] == 2 + n
    expect = np.r_[15:15 + n // 2, 16 + n // 2:16 + n]
    assert lay["scfc_rows"].tolist() == expect.tolist()
    assert (lay["gd_rows"] == expect - 14).all()


def test_load_hc001(mica_root):
    c = mica.load_mica("HC001", "schaefer100", root=mica_root)
    assert c.sc.shape == (100, 100) and c.labels == at.get_atlas("schaefer100").labels
    assert np.array_equal(c.sc, c.sc.T) and np.all(np.diag(c.sc) == 0)
    assert np.array_equal(c.fc, c.fc.T) and np.all(np.diag(c.fc) == 1)
    assert c.sc.dtype == np.float64 and (c.sc >= 0).all()


def test_node_order_round_trip(mica_root):
    c = mica.load_mica("HC001", "schaefer100", root=mica_root)
    raw_sc = mica.from_upper(_raw(mica_root, "sc"))
    raw_fc = mica.from_upper(_raw(mica_root, "fc"))
    r = mica.layout(100)["scfc_rows"]
    rng = np.random.default_rng(0)
    for i, j in rng.integers(0, 100, size=(200, 2)):
        if i != j:
            assert c.sc[i, j] == raw_sc[r[i], r[j]]
            assert c.fc[i, j] == raw_fc[r[i], r[j]]
    # inverse: put canonical back into a raw-shaped array
    back = np.zeros_like(raw_sc)
    back[np.ix_(r, r)] = c.sc
    off = ~np.eye(100, dtype=bool)
    assert np.array_equal(back[np.ix_(r, r)][off], raw_sc[np.ix_(r, r)][off])


def test_fc_equals_corrcoef_timeseries(mica_root):
    c = mica.load_mica("HC001", "schaefer100", root=mica_root)
    ts = mica.load_mica_timeseries("HC001", "schaefer100", root=mica_root)
    assert ts.shape == (795, 100)
    # release stores ~5 significant digits -> tolerance 2e-5
    assert np.abs(np.corrcoef(ts.T) - c.fc).max() < 2e-5


def test_medial_wall_removed(mica_root):
    raw_fc = mica.from_upper(_raw(mica_root, "fc"))
    raw_sc = mica.from_upper(_raw(mica_root, "sc"))
    mw = [14, 65]
    assert np.all(raw_sc[mw] == 0)                    # SC medial wall rows are zero
    assert np.abs(raw_fc[mw]).mean() > 0.05           # FC medial wall rows are NOT zero
    c = mica.load_mica("HC001", "schaefer100", root=mica_root)
    # no canonical FC row equals a raw medial-wall row
    for m in mw:
        cand = raw_fc[m, mica.layout(100)["scfc_rows"]]
        assert not any(np.allclose(c.fc[i], cand) for i in range(100))
    assert c.meta["layout"] == "mica_schaefer100_layout.csv"


def test_gd_nan_between_hemispheres(mica_root):
    c = mica.load_mica("HC001", "schaefer100", root=mica_root)
    H = geo.hemi_pair(at.get_atlas("schaefer100").hemi)
    assert np.isnan(c.gd[H == 1]).all()
    assert np.isfinite(c.gd[H == 0]).all()
    assert np.all(np.diag(c.gd) == 0)
    assert np.allclose(c.gd, c.gd.T, equal_nan=True)
    assert 20 < c.meta["gd_max_abs_asymmetry_mm"] < 40   # verified ~29 mm


def test_length_nan_where_no_streamlines(mica_root):
    c = mica.load_mica("HC001", "schaefer100", root=mica_root)
    off = ~np.eye(100, dtype=bool)
    assert np.array_equal(np.isnan(c.length[off]), (c.sc[off] == 0))


def test_order_against_geometry(mica_root):
    """Data-level check of node order: within-hemisphere GD correlates with MNI
    Euclidean distance far above any within-hemisphere shuffle."""
    c = mica.load_mica("HC001", "schaefer100", root=mica_root)
    a = at.get_atlas("schaefer100")
    E = geo.euclidean(a.centroids_mni)
    m = (geo.hemi_pair(a.hemi) == 0) & ~np.eye(100, dtype=bool)
    r0 = np.corrcoef(c.gd[m], E[m])[0, 1]
    rng = np.random.default_rng(1)
    null = []
    for _ in range(50):
        p = np.r_[rng.permutation(50), 50 + rng.permutation(50)]
        Ep = E[np.ix_(p, p)]
        null.append(np.corrcoef(c.gd[m], Ep[m])[0, 1])
    assert r0 > 0.8 and r0 > max(null) + 0.5


def test_firewall_blocks_confirmatory(mica_root):
    with pytest.raises(split.FirewallError):
        mica.load_mica("HC003", "schaefer100", root=mica_root)
    with pytest.raises(split.FirewallError):
        mica.download_mica(["HC003"], dest="/nonexistent")     # raises before network I/O


def test_provenance_log_written(mica_root):
    mica.load_mica("HC001", "schaefer100", root=mica_root)
    recs = provenance.read_log()
    assert len(recs) == 1 and recs[0]["event"] == "load"
    assert recs[0]["subject"] == "HC001" and recs[0]["partition"] == "exploration"
    f = recs[0]["files"]["sc"]
    assert f["sha256"] == provenance.sha256_file(f["path"])


def test_wrong_shape_rejected(mica_root, tmp_path):
    import shutil
    root = tmp_path / "m"
    shutil.copytree(mica_root, root)
    p = root / mica.member_name("HC001", "schaefer100", "sc")[len("micapipe/"):]
    m = mica.read_matrix(p)[:115, :115]
    np.savetxt(p, m, delimiter=",")
    with pytest.raises(ValueError):
        mica.load_mica("HC001", "schaefer100", root=root)

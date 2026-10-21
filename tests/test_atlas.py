import numpy as np
import nibabel as nib
import pytest

from scfc import atlas as at


@pytest.mark.parametrize("n", [100, 200, 400])
def test_atlas_tables(n):
    a = at.get_atlas(f"schaefer{n}")
    assert a.n == n and len(a.labels) == n and a.centroids_mni.shape == (n, 3)
    assert (a.hemi[: n // 2] == "L").all() and (a.hemi[n // 2:] == "R").all()
    assert set(a.network7) == set(at.NETWORKS7)
    # true volumetric centroids are on the correct side of the midline
    assert (a.centroids_mni[a.hemi == "L", 0] < 0).all()
    assert (a.centroids_mni[a.hemi == "R", 0] > 0).all()
    # 1 mm and 2 mm centroids agree to < 1 mm
    assert np.linalg.norm(a.centroids_mni - a.centroids_mni_1mm, axis=1).max() < 1.0
    for i, lab in enumerate(a.labels):
        h, net, _ = at.parse_label(lab)
        assert h == a.hemi[i] and net == a.network7[i]


def test_canonical_labels_match_nilearn():
    from nilearn.datasets import fetch_atlas_schaefer_2018
    nl = fetch_atlas_schaefer_2018(n_rois=200, yeo_networks=7, verbose=0).labels
    nl = [l.decode() if isinstance(l, bytes) else str(l) for l in nl]
    nl = [l for l in nl if not l.lower().startswith("background")]
    assert at.get_atlas("schaefer200").labels == nl


def test_volumetric_centroid_known_answer():
    data = np.zeros((10, 10, 10), np.int16)
    data[0:2, 0:2, 0:2] = 1          # mean index (0.5,0.5,0.5)
    data[6:9, 4, 4] = 2              # mean index (7,4,4)
    aff = np.diag([2.0, 2.0, 2.0, 1.0]); aff[:3, 3] = [-10, -20, -30]
    labs, cents, counts = at.volumetric_centroids(nib.Nifti1Image(data, aff))
    assert labs.tolist() == [1, 2] and counts.tolist() == [8, 3]
    np.testing.assert_allclose(cents, [[-9, -19, -29], [4, -12, -22]])


def test_overlap_mapping_recovers_known_permutation():
    rng = np.random.default_rng(0)
    a = np.zeros((6, 6, 6), np.int16)
    for k in range(1, 7):
        a[k - 1] = k
    true = rng.permutation(6) + 1           # label in b -> label in a
    b = np.zeros_like(a)
    for lb, la in enumerate(true, start=1):
        b[a == la] = lb
    img_a, img_b = nib.Nifti1Image(a, np.eye(4)), nib.Nifti1Image(b, np.eye(4))
    best, dice = at.overlap_mapping(img_a, img_b)
    assert best.tolist() == true.tolist() and np.allclose(dice, 1)


@pytest.mark.parametrize("n", [100, 200, 400])
def test_17_to_7_is_permutation(n):
    perm = at.map_17_to_7(n)
    assert sorted(perm.tolist()) == list(range(n))
    assert (perm != np.arange(n)).sum() > n // 2       # it is not the identity
    # hemisphere is preserved by the mapping
    assert (perm[: n // 2] < n // 2).all() and (perm[n // 2:] >= n // 2).all()


def test_checksum_tamper_detected(tmp_path, monkeypatch):
    import shutil
    d = tmp_path / "data"
    shutil.copytree(at._data_dir(), d)
    p = d / "schaefer100_nodes.csv"
    p.write_text(p.read_text().replace("Vis_1,", "Vis_1x,", 1))
    monkeypatch.setattr(at, "_data_dir", lambda: d)
    with pytest.raises(RuntimeError):
        at.get_atlas("schaefer100")

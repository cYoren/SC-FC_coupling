"""Checks on downloaded exploration-set Schaefer-200 data (skipped when absent).
Set SCFC_MICA_ROOT / SCFC_DOMHOF_ROOT to the extracted exploration tarball."""
import os
from pathlib import Path

import numpy as np
import pytest

from scfc import atlas as at, geometry as geo
from scfc.io import ebrains, mica, split

MROOT = Path(os.environ.get("SCFC_MICA_ROOT", "data/mica-mics"))
DROOT = Path(os.environ.get("SCFC_DOMHOF_ROOT", "data/domhof-ebrains"))


@pytest.mark.skipif(not MROOT.exists(), reason="MICA exploration data not present")
@pytest.mark.parametrize("s", split.SEED_SUBJECTS["mica-mics"] + ("HC006", "HC047"))
def test_mica_s200(s, monkeypatch):
    if not (MROOT / f"sub-{s}").exists():   # data/ may hold only the confirmatory subjects
        pytest.skip(f"MICA exploration subject {s} not present")
    monkeypatch.setenv("SCFC_MICA_ROOT", str(MROOT))
    c = mica.load_mica(s, "schaefer200")
    ts = mica.load_mica_timeseries(s, "schaefer200")
    assert np.abs(np.corrcoef(ts.T) - c.fc).max() < 2e-5
    H = geo.hemi_pair(at.get_atlas("schaefer200").hemi)
    assert np.isnan(c.gd[H == 1]).all() and np.isfinite(c.gd[H == 0]).all()


@pytest.mark.skipif(not DROOT.exists(), reason="Domhof exploration data not present")
@pytest.mark.parametrize("s", ["000", "187"])
def test_domhof_s200(s, monkeypatch):
    if not (DROOT / "200-Schaefer17Networks" / "1StructuralConnectivity" / s).exists():
        pytest.skip(f"Domhof exploration subject {s} not present")
    monkeypatch.setenv("SCFC_DOMHOF_ROOT", str(DROOT))
    c = ebrains.load_domhof(s, "schaefer200")
    E = geo.euclidean(at.get_atlas("schaefer200").centroids_mni)
    m = np.isfinite(c.length)
    assert np.corrcoef(c.length[m], E[m])[0, 1] > 0.7

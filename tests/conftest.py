import os
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(__file__))
from scfc import simulate as S

# ---- data-track fixtures ----


FIX = Path(__file__).parent / "fixtures"


@pytest.fixture(autouse=True)
def _isolate_env(tmp_path, monkeypatch):
    """Every test gets its own provenance log and no confirmatory unlock."""
    monkeypatch.setenv("SCFC_PROVENANCE_LOG", str(tmp_path / "prov.jsonl"))
    monkeypatch.delenv("SCFC_CONFIRMATORY_UNLOCK", raising=False)
    monkeypatch.delenv("SCFC_SPLIT_MANIFEST", raising=False)
    yield


@pytest.fixture
def mica_root():
    return FIX / "mica"


@pytest.fixture
def domhof_root():
    return FIX / "domhof"

# ---- methods-track fixtures ----



@pytest.fixture(scope="session")
def geom100():
    return S.make_synthetic_geometry(100)


@pytest.fixture(scope="session")
def geom200():
    return S.make_synthetic_geometry(200)


@pytest.fixture
def toy():
    """Small random problem (N=40) with heterogeneous SC and Gaussian-sample FC."""
    rng = np.random.default_rng(123)
    g = S.make_synthetic_geometry(40)
    sc, _ = S.g1_sc(g, S.G1Params(density=0.3), rng)
    X = rng.standard_normal((400, 40))
    fc = np.corrcoef(X.T)
    return g, sc, fc

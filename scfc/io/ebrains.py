"""Domhof et al. EBRAINS release (HCP-YA, 200 subjects) loader -- Schaefer 17-network.

Release: "Parcellation-based structural and resting-state functional brain
connectomes of a healthy cohort" v1.1, doi:10.25493/NVS8-XS5 (CC BY 4.0, and the
descriptor states that the HCP WU-Minn Open Access Data Use Terms apply).
Only Schaefer-100 and -200 (17-network) exist in this release.

Verified layout: whitespace-delimited N x N text files, no header.
``1StructuralConnectivity/{sub}/Counts.csv`` raw iFOD2 streamline counts (integer,
symmetric, nonzero diagonal); ``Lengths.csv`` mean streamline length (mm);
``2FunctionalConnectivity/{sub}/EmpCorrFC_{run}.csv`` Pearson r with diagonal 0,
runs REST1-LR, REST1-RL, REST2-LR, REST2-RL, concatenated.

Row order: Modifications.sh builds the volume with mris_ca_label from
``Schaefer2018_{N}Parcels_17Networks.gcs`` then labels LH = aparc2aseg - 1000
(1..N/2) and RH = aparc2aseg - 2000 + N/2, i.e. 17-network colour-table order.
Rows are mapped to canonical 7-network order with the one-to-one volumetric
overlap permutation :func:`scfc.atlas.map_17_to_7` (Dice = 1 for every parcel).

HCP terms gate: :func:`download_domhof` refuses to run unless called with
``accept_hcp_terms=True``. The user stated acceptance of the HCP Open Access
Data Use Terms on 2026-10-20 (recorded in README_data.md); the gate stays so
every new environment/user must assert it explicitly.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from . import Connectome
from ._http import open_remote_zip
from .split import check_access
from .. import provenance
from ..atlas import get_atlas, map_17_to_7

DATASET = "domhof-ebrains"
BUCKET_V11 = ("https://data-proxy.ebrains.eu/api/v1/buckets/"
              "p22717-hbp-d000059_Atlas_based_HCP_connectomes_v1.1_pub")
RUNS = ("concatenated", "REST1-LR", "REST1-RL", "REST2-LR", "REST2-RL")
SUPPORTED_N = (100, 200)


class HCPTermsNotAccepted(PermissionError):
    pass


def _n(atlas: str) -> int:
    n = get_atlas(atlas).n
    if n not in SUPPORTED_N:
        raise ValueError(f"Domhof release has Schaefer 100/200 only, not {n}")
    return n


def member_names(subject: str, n: int, runs=("concatenated",)) -> dict:
    base = f"{n}-Schaefer17Networks"
    out = {"sc": f"{base}/1StructuralConnectivity/{subject}/Counts.csv",
           "length": f"{base}/1StructuralConnectivity/{subject}/Lengths.csv"}
    for r in runs:
        out[f"fc_{r}"] = f"{base}/2FunctionalConnectivity/{subject}/EmpCorrFC_{r}.csv"
    return out


def read_matrix(path) -> np.ndarray:
    return np.loadtxt(path, dtype=np.float64)


def reorder_17_to_7(m17: np.ndarray, n: int) -> np.ndarray:
    perm = map_17_to_7(n)
    return m17[np.ix_(perm, perm)]


def load_domhof_files(sc_path, fc_path, length_path=None, n: int = 200, subject: str = "?",
                      fc_run: str = "concatenated", _decision=None) -> Connectome:
    """Load explicit file paths (used by :func:`load_domhof` and by tests)."""
    sc = read_matrix(sc_path)
    fc = read_matrix(fc_path)
    if sc.shape != (n, n) or fc.shape != (n, n):
        raise ValueError(f"expected {n}x{n}, got sc {sc.shape} fc {fc.shape}")
    if not np.array_equal(sc, sc.T):
        raise ValueError("Counts not symmetric")
    if not np.all(sc == np.round(sc)):
        raise ValueError("Counts are not integers")
    if np.max(np.abs(fc - fc.T)) > 1e-6:
        raise ValueError("FC not symmetric")
    if np.max(np.abs(np.diag(fc))) > 1e-6:
        raise ValueError("FC diagonal expected 0 in release")
    meta_diag = {"sc_diag_sum_removed": float(np.trace(sc))}
    sc = reorder_17_to_7(sc, n).copy()
    np.fill_diagonal(sc, 0.0)
    fc = reorder_17_to_7((fc + fc.T) / 2, n).copy()
    np.fill_diagonal(fc, 1.0)
    length = None
    if length_path is not None:
        L = read_matrix(length_path)
        if L.shape != (n, n):
            raise ValueError("Lengths shape mismatch")
        L = reorder_17_to_7((L + L.T) / 2, n).copy()
        L[sc == 0] = np.nan
        np.fill_diagonal(L, np.nan)
        length = L
    files = provenance.file_records({"sc": sc_path, "fc": fc_path, "length": length_path})
    meta = {"files": files, "fc_run": fc_run,
            "source": "Domhof et al. EBRAINS v1.1 doi:10.25493/NVS8-XS5",
            "licence": "CC BY 4.0 + HCP WU-Minn Open Access Data Use Terms",
            "sc_weighting": "raw iFOD2 streamline count (10M, no SIFT)",
            "fc": "Pearson r, HCP ICA-FIX volumetric MNI, no GSR; release diagonal 0 set to 1",
            "node_order": "17-network rows permuted to canonical 7-network order (scfc.atlas.map_17_to_7)",
            "partition": getattr(_decision, "partition", None),
            "unlock_id": getattr(_decision, "unlock_id", None), **meta_diag}
    return Connectome(DATASET, subject, f"schaefer{n}", sc, fc, length, None,
                      list(get_atlas(f"schaefer{n}").labels), meta)


def load_domhof(subject: str, atlas: str = "schaefer200", root=None,
                fc_run: str = "concatenated") -> Connectome:
    decision = check_access(DATASET, subject)
    n = _n(atlas)
    if fc_run not in RUNS:
        raise ValueError(f"fc_run must be one of {RUNS}")
    root = Path(root or os.environ.get("SCFC_DOMHOF_ROOT", "data/domhof-ebrains"))
    names = member_names(subject, n, runs=(fc_run,))
    paths = {k: root / v for k, v in names.items()}
    for k, p in paths.items():
        if k != "length" and not p.exists():
            raise FileNotFoundError(p)
    con = load_domhof_files(paths["sc"], paths[f"fc_{fc_run}"],
                            paths["length"] if paths["length"].exists() else None,
                            n=n, subject=subject, fc_run=fc_run, _decision=decision)
    provenance.log_event("load", dataset=DATASET, subject=subject, atlas=f"schaefer{n}",
                         partition=decision.partition, unlock_id=decision.unlock_id,
                         files=con.meta["files"])
    return con


def download_domhof(subjects, atlas: str = "schaefer200", dest="data/domhof-ebrains",
                    runs=RUNS, accept_hcp_terms: bool = False, bucket: str = BUCKET_V11) -> list:
    """Extract per-subject files from the EBRAINS zip via HTTP Range.

    Requires ``accept_hcp_terms=True``: the caller asserts that the HCP WU-Minn
    Open Access Data Use Terms have been accepted by the person using the data.
    Every subject must also pass the exploration/confirmatory firewall.
    """
    if accept_hcp_terms is not True:
        raise HCPTermsNotAccepted(
            "Domhof EBRAINS data are covered by the HCP Open Access Data Use Terms. "
            "Pass accept_hcp_terms=True only after accepting them "
            "(https://www.humanconnectome.org/study/hcp-young-adult/document/"
            "wu-minn-hcp-consortium-open-access-data-use-terms).")
    n = _n(atlas)
    decisions = {s: check_access(DATASET, s) for s in subjects}   # raises before network I/O
    url = f"{bucket}/{n}-Schaefer17Networks.zip"
    f, zf = open_remote_zip(url)
    dest = Path(dest)
    out = []
    for s in subjects:
        for role, name in member_names(s, n, runs).items():
            info = zf.getinfo(name)
            target = dest / name
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info) as src, open(target, "wb") as dst:
                dst.write(src.read())
            rec = {"member": name, "path": str(target), "bytes": target.stat().st_size,
                   "sha256": provenance.sha256_file(target), "crc32_zip": f"{info.CRC:08x}"}
            provenance.log_event("download", dataset=DATASET, subject=s, atlas=f"schaefer{n}",
                                 url=url, partition=decisions[s].partition,
                                 unlock_id=decisions[s].unlock_id, hcp_terms_asserted=True, **rec)
            out.append(rec)
    return out

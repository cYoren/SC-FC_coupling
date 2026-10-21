"""MICA-MICs (Royer et al. 2022, OSF j532r, CC0) loader -- micapipe v0.1.1 derivatives.

Verified file layout (Schaefer-N, 7-network; n_h = N/2):

* ``desc-sc`` / ``desc-edgeLength`` (dwinative) and ``desc-fc`` / ``desc-timeseries``
  (fsnative): 14 subcortical nodes, then [LH medial wall, LH parcels in annot
  colour-table order], then [RH medial wall, RH parcels]. Size 14 + 2 + N.
  sc/edgeLength/fc stored upper-triangular (lower triangle zero, diagonal kept).
  SC medial-wall rows are zero (medial-wall voxels 1000/2000 removed before
  tck2connectome); FC medial-wall rows are NOT zero and are dropped here.
* ``desc-gd`` (fsnative midsurface): [LH medial wall, LH parcels, RH medial wall,
  RH parcels], size 2 + N, full (not triangular), asymmetric by construction
  (row i = mean geodesic distance from the centre vertex of parcel i to the
  vertices of parcel j), interhemispheric block = 0 (not computed).

Order evidence (micapipe tag v0.1.1, commit d7727023e20bd8221c211d90b4b5f6ce49fbf7b9):
FC/timeseries columns and GD rows are ``np.unique`` of the annot colour-table index
(03_FC.py, geoDistMapper.py); SC rows are sorted ``mics`` label values from the LUT
(connectome_slicer.R ``indx <- sort(c(lut1$mics, lut2$mics))``) and volume labels
are 1000 + ctab index (mri_aparc2aseg). The LUT ``mics`` column equals
1000/2000 + ctab index, and the non-medial-wall ctab names equal the nilearn
Schaefer-2018 7-network labels 1..N in order (checked at 100/200/400). The layout
table ``scfc/data/mica_schaefer{N}_layout.csv`` encodes this and is used to
permute explicitly (it turns out to be order-preserving).
"""
from __future__ import annotations

import io
import json
import os
import zipfile
from pathlib import Path

import numpy as np

from . import Connectome
from ._http import open_remote_zip
from .split import check_access
from .. import provenance
from ..atlas import get_atlas, _data_dir, _sha256

DATASET = "mica-mics"
N_SUBCORTICAL = 14
OSF_ZIP_URL = "https://osf.io/download/x7qr2/"   # micapipe_MICs_v1.1.zip
ZIP_PREFIX = "micapipe"
FILE_KINDS = {
    "sc": ("dwi", "dwinative", "sc"),
    "length": ("dwi", "dwinative", "edgeLength"),
    "fc": ("func", "fsnative", "fc"),
    "timeseries": ("func", "fsnative", "timeseries"),
    "gd": ("anat/geo_dist", "fsnative", "gd"),
}


def _norm_subject(subject: str) -> str:
    return subject[4:] if subject.startswith("sub-") else subject


def member_name(subject: str, atlas: str, kind: str) -> str:
    sub = _norm_subject(subject)
    folder, space, desc = FILE_KINDS[kind]
    return (f"{ZIP_PREFIX}/sub-{sub}/ses-01/{folder}/"
            f"sub-{sub}_ses-01_space-{space}_atlas-{atlas}_desc-{desc}.txt")


# --------------------------------------------------------------------------- #
# layout
# --------------------------------------------------------------------------- #
def build_layout_tables(micapipe_dir: Path, out_dir: Path, commit: str) -> dict:
    """Derive the row layout from micapipe annots + LUTs (run once)."""
    import nibabel as nib
    import pandas as pd
    out = {}
    for n in (100, 200, 400):
        atlas = get_atlas(f"schaefer{n}")
        canon = {l: i for i, l in enumerate(atlas.labels)}
        lut = pd.read_csv(Path(micapipe_dir) / f"parcellations/lut/lut_schaefer-{n}_mics.csv")
        rows = []
        offset = 0
        for h, base in (("lh", 1000), ("rh", 2000)):
            lab, ctab, names = nib.freesurfer.read_annot(
                str(Path(micapipe_dir) / f"parcellations/{h}.schaefer-{n}_mics.annot"), orig_ids=True)
            names = [x.decode() for x in names]
            for k, nm in enumerate(names):
                mw = "Medial_Wall" in nm
                rows.append({"hemi": h[0].upper(), "ctab_index": k, "mics_id": base + k,
                             "annot_name": nm, "is_medial_wall": mw,
                             "gd_row": offset + k, "scfc_row": N_SUBCORTICAL + offset + k,
                             "canonical_index": -1 if mw else canon[nm]})
            offset += len(names)
        df = pd.DataFrame(rows)
        # LUT cross-check: mics id and (non medial wall) label in same order
        if not (lut["mics"].to_numpy() == df["mics_id"].to_numpy()).all():
            raise RuntimeError(f"LUT mics ids differ from 1000/2000 + ctab index at {n}")
        cm = ~df.is_medial_wall.to_numpy()
        if not (lut["label"].to_numpy()[cm] == df["annot_name"].to_numpy()[cm]).all():
            raise RuntimeError(f"LUT labels differ from annot ctab names at {n}")
        if not (np.sort(df.canonical_index[cm]) == np.arange(n)).all():
            raise RuntimeError("layout does not cover canonical nodes exactly once")
        p = Path(out_dir) / f"mica_schaefer{n}_layout.csv"
        df.to_csv(p, index=False)
        out[p.name] = {"sha256": _sha256(p), "micapipe_commit": commit,
                       "order_preserving": bool((df.canonical_index[cm].to_numpy() == np.arange(n)).all())}
    (Path(out_dir) / "mica_layout_provenance.json").write_text(json.dumps(out, indent=1))
    sums_p = Path(out_dir) / "atlas_checksums.json"
    sums = json.loads(sums_p.read_text())
    sums.update({k: v["sha256"] for k, v in out.items()})
    sums_p.write_text(json.dumps(sums, indent=1))
    return out


def layout(n: int):
    import pandas as pd
    p = _data_dir() / f"mica_schaefer{n}_layout.csv"
    sums = json.loads((_data_dir() / "atlas_checksums.json").read_text())
    if sums[p.name] != _sha256(p):
        raise RuntimeError(f"checksum mismatch for {p.name}")
    df = pd.read_csv(p)
    cort = df[~df.is_medial_wall].sort_values("canonical_index")
    return {
        "scfc_rows": cort["scfc_row"].to_numpy(int),     # canonical i -> row in 14+2+N file
        "gd_rows": cort["gd_row"].to_numpy(int),         # canonical i -> row in 2+N file
        "medial_scfc": df.loc[df.is_medial_wall, "scfc_row"].to_numpy(int),
        "medial_gd": df.loc[df.is_medial_wall, "gd_row"].to_numpy(int),
        "n_scfc": N_SUBCORTICAL + len(df), "n_gd": len(df),
    }


# --------------------------------------------------------------------------- #
# matrix helpers
# --------------------------------------------------------------------------- #
def read_matrix(path) -> np.ndarray:
    """Released files: sc/edgeLength/fc/timeseries are comma-separated with ~5
    significant digits (re-saved for release, not micapipe's %.6f); gd is
    space-separated with 12 decimals. Delimiter is detected from the first line."""
    with open(path) as fh:
        first = fh.readline()
    delim = "," if "," in first else None
    return np.loadtxt(path, dtype=np.float64, delimiter=delim)


def from_upper(m: np.ndarray, strict: bool = True) -> np.ndarray:
    """Upper-triangular storage -> full symmetric (diagonal kept once)."""
    if strict:
        lower = np.tril(m, -1)
        if np.any(lower != 0):
            raise ValueError("matrix is not upper-triangular (lower triangle nonzero)")
    return np.triu(m) + np.triu(m, 1).T


def _n_from_atlas(atlas: str) -> int:
    return get_atlas(atlas).n


def _find(root: Path, subject: str, atlas: str, kind: str):
    sub = _norm_subject(subject)
    rel = member_name(sub, atlas, kind)
    for cand in (Path(root) / rel, Path(root) / rel[len(ZIP_PREFIX) + 1:]):
        if cand.exists():
            return cand
    hits = list(Path(root).rglob(Path(rel).name))
    return hits[0] if hits else None


def cortical_scfc(full: np.ndarray, n: int) -> np.ndarray:
    lay = layout(n)
    if full.shape != (lay["n_scfc"], lay["n_scfc"]):
        raise ValueError(f"expected {lay['n_scfc']}x{lay['n_scfc']} (14 subcortical + 2 medial wall + {n}); got {full.shape}")
    r = lay["scfc_rows"]
    return full[np.ix_(r, r)]


def load_mica(subject: str, atlas: str = "schaefer200", root=None, with_gd: bool = True,
              with_length: bool = True) -> Connectome:
    sub = _norm_subject(subject)
    decision = check_access(DATASET, sub)
    root = Path(root or os.environ.get("SCFC_MICA_ROOT", "data/mica-mics"))
    n = _n_from_atlas(atlas)
    lay = layout(n)
    paths = {k: _find(root, sub, atlas, k) for k in ("sc", "fc", "length", "gd")}
    for k in ("sc", "fc"):
        if paths[k] is None:
            raise FileNotFoundError(f"{k} file for sub-{sub} {atlas} not under {root}")
    notes = []
    # SC
    sc_full = from_upper(read_matrix(paths["sc"]))
    if np.any(sc_full[lay["medial_scfc"]] != 0):
        raise ValueError("SC medial-wall rows are nonzero: layout assumption violated")
    sc = cortical_scfc(sc_full, n).copy()
    np.fill_diagonal(sc, 0.0)
    # FC
    fc_full = from_upper(read_matrix(paths["fc"]))
    fc = cortical_scfc(fc_full, n).copy()
    zero_rows = np.where(np.all(fc == 0, axis=1))[0]
    if len(zero_rows):
        raise ValueError(f"FC has all-zero cortical rows (excluded labels?): {zero_rows.tolist()}")
    fc = (fc + fc.T) / 2
    np.fill_diagonal(fc, 1.0)
    # edge length
    length = None
    if with_length and paths["length"] is not None:
        L = cortical_scfc(from_upper(read_matrix(paths["length"])), n).copy()
        L[sc == 0] = np.nan
        np.fill_diagonal(L, np.nan)
        length = L
    # GD
    gd = None
    gd_meta = {}
    if with_gd and paths["gd"] is not None:
        G = read_matrix(paths["gd"])
        if G.shape != (lay["n_gd"], lay["n_gd"]):
            raise ValueError(f"GD expected {lay['n_gd']}^2, got {G.shape}")
        r = lay["gd_rows"]
        G = G[np.ix_(r, r)]
        hemi = get_atlas(atlas).hemi
        between = hemi[:, None] != hemi[None, :]
        if np.any(G[between] != 0):
            raise ValueError("GD interhemispheric block is nonzero: layout assumption violated")
        gd_meta = {"gd_max_abs_asymmetry_mm": float(np.nanmax(np.abs(G - G.T))),
                   "gd_diag_median_mm": float(np.median(np.diag(G))),
                   "gd_symmetrised": "(G + G.T)/2, diagonal set 0, interhemispheric set NaN"}
        G = (G + G.T) / 2
        G[between] = np.nan
        np.fill_diagonal(G, 0.0)
        gd = G
    files = provenance.file_records({k: v for k, v in paths.items() if v is not None})
    meta = {"files": files, "partition": decision.partition, "unlock_id": decision.unlock_id,
            "source": "MICA-MICs micapipe v0.1.1 derivatives (OSF j532r, micapipe_MICs_v1.1.zip)",
            "licence": "CC0 1.0", "sc_weighting": "SIFT2-weighted streamline count",
            "fc": "Pearson r of fsnative surface time series (10 mm FWHM smoothing, no GSR)",
            "layout": f"mica_schaefer{n}_layout.csv", "notes": notes, **gd_meta}
    con = Connectome(DATASET, sub, f"schaefer{n}", sc.astype(np.float64), fc.astype(np.float64),
                     length, gd, list(get_atlas(atlas).labels), meta)
    provenance.log_event("load", dataset=DATASET, subject=sub, atlas=f"schaefer{n}",
                         partition=decision.partition, unlock_id=decision.unlock_id, files=files)
    return con


def load_mica_timeseries(subject: str, atlas: str = "schaefer200", root=None) -> np.ndarray:
    """T x N cortical time series in canonical order (medial wall + subcortex dropped)."""
    sub = _norm_subject(subject)
    decision = check_access(DATASET, sub)
    root = Path(root or os.environ.get("SCFC_MICA_ROOT", "data/mica-mics"))
    n = _n_from_atlas(atlas)
    lay = layout(n)
    p = _find(root, sub, atlas, "timeseries")
    if p is None:
        raise FileNotFoundError("timeseries file not found")
    ts = read_matrix(p)
    if ts.shape[1] != lay["n_scfc"]:
        raise ValueError(f"timeseries has {ts.shape[1]} columns, expected {lay['n_scfc']}")
    provenance.log_event("load_timeseries", dataset=DATASET, subject=sub, atlas=f"schaefer{n}",
                         partition=decision.partition, unlock_id=decision.unlock_id,
                         files=provenance.file_records({"timeseries": p}))
    return ts[:, lay["scfc_rows"]]


# --------------------------------------------------------------------------- #
# download (HTTP Range reads of single zip members; no full 2.7 GB download)
# --------------------------------------------------------------------------- #
def download_mica(subjects, atlas: str = "schaefer200", dest="data/mica-mics",
                  kinds=("sc", "fc", "length", "gd", "timeseries"), url: str = OSF_ZIP_URL) -> list:
    """Extract selected per-subject files from the OSF derivatives zip.
    Every subject must pass the firewall; each file is sha256-logged."""
    subjects = [_norm_subject(s) for s in subjects]
    decisions = {s: check_access(DATASET, s) for s in subjects}   # raises before any network I/O
    dest = Path(dest)
    f, zf = open_remote_zip(url)
    out = []
    for s in subjects:
        for k in kinds:
            name = member_name(s, atlas, k)
            info = zf.getinfo(name)
            target = dest / name[len(ZIP_PREFIX) + 1:]
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info) as src, open(target, "wb") as dst:
                dst.write(src.read())
            rec = {"member": name, "path": str(target), "bytes": target.stat().st_size,
                   "sha256": provenance.sha256_file(target), "crc32_zip": f"{info.CRC:08x}"}
            provenance.log_event("download", dataset=DATASET, subject=s, atlas=atlas, url=f.url,
                                 partition=decisions[s].partition, unlock_id=decisions[s].unlock_id, **rec)
            out.append(rec)
    return out

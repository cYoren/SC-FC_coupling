"""Canonical Schaefer-2018 node definitions (7-network order, cortex only).

Canonical order: index i (0..N-1) = label value i+1 of the CBIG/nilearn volumetric
atlas ``Schaefer2018_{N}Parcels_7Networks_order_FSLMNI152_{1,2}mm`` (as returned by
``nilearn.datasets.fetch_atlas_schaefer_2018(n_rois=N, yeo_networks=7)``):
LH parcels first (1..N/2), then RH (N/2+1..N).

Centroids are *true volumetric* centroids: the mean of the mm coordinates of all
voxels carrying the label (affine applied to the mean voxel index), not nilearn
cut-coords. They are computed once by :func:`build_atlas_tables` and stored as
package data (``scfc/data/schaefer{N}_nodes.csv``) with sha256 in
``scfc/data/atlas_checksums.json``; :func:`get_atlas` verifies the checksum.

Caveat: MICA-MICs matrices are built on each subject's native surface/volume and
Domhof matrices on a FreeSurfer-classifier re-labelling of an MNI template; the
MNI152 centroids here are a group-level approximation for both (see README_data.md
for a quantified comparison against fsaverage5 surface centroids).
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path

import numpy as np

SUPPORTED = (100, 200, 400)
NETWORKS7 = ("Vis", "SomMot", "DorsAttn", "SalVentAttn", "Limbic", "Cont", "Default")


def _data_dir() -> Path:
    return Path(str(resources.files("scfc.data")))


def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def parse_label(label: str) -> tuple[str, str, str]:
    """'7Networks_LH_Vis_1' -> ('L', 'Vis', 'Vis_1'); '17Networks_RH_DefaultA_PFCm_1'
    -> ('R', 'DefaultA', 'DefaultA_PFCm_1')."""
    parts = label.split("_")
    if len(parts) < 3 or parts[1] not in ("LH", "RH"):
        raise ValueError(f"not a Schaefer label: {label!r}")
    return parts[1][0], parts[2], "_".join(parts[2:])


@dataclass(frozen=True)
class Atlas:
    name: str
    n: int
    labels: list
    hemi: np.ndarray            # 'L'/'R'
    network7: np.ndarray        # one of NETWORKS7
    centroids_mni: np.ndarray   # N x 3, mm, MNI152 2 mm volumetric centroid
    centroids_mni_1mm: np.ndarray | None = None
    centroids_fsaverage5: np.ndarray | None = None   # surface (midthickness-approx) centroids
    nvox_2mm: np.ndarray | None = None
    meta: dict = field(default_factory=dict)


def _parse_name(name: str) -> int:
    name = name.lower().replace("-", "").replace("_", "")
    if not name.startswith("schaefer"):
        raise ValueError(f"unsupported atlas {name!r}")
    n = int(name[len("schaefer"):])
    if n not in SUPPORTED:
        raise ValueError(f"schaefer{n} not supported; choose from {SUPPORTED}")
    return n


def get_atlas(name: str = "schaefer200", verify: bool = True) -> Atlas:
    import pandas as pd
    n = _parse_name(name)
    path = _data_dir() / f"schaefer{n}_nodes.csv"
    if verify:
        sums = json.loads((_data_dir() / "atlas_checksums.json").read_text())
        got = _sha256(path)
        if sums[path.name] != got:
            raise RuntimeError(f"checksum mismatch for {path.name}: {got}")
    df = pd.read_csv(path)
    if not (df["index"].to_numpy() == np.arange(n)).all() or not (df["label_value"].to_numpy() == np.arange(1, n + 1)).all():
        raise RuntimeError("node table is not in canonical order")
    c1 = df[["x_1mm", "y_1mm", "z_1mm"]].to_numpy(float) if "x_1mm" in df else None
    cs = df[["x_fsa5", "y_fsa5", "z_fsa5"]].to_numpy(float) if "x_fsa5" in df else None
    return Atlas(
        name=f"schaefer{n}", n=n, labels=df["label"].tolist(),
        hemi=df["hemi"].to_numpy(str), network7=df["network7"].to_numpy(str),
        centroids_mni=df[["x_2mm", "y_2mm", "z_2mm"]].to_numpy(float),
        centroids_mni_1mm=c1, centroids_fsaverage5=cs,
        nvox_2mm=df["nvox_2mm"].to_numpy(int),
        meta={"source_csv": path.name, "sha256": _sha256(path),
              "order": "Schaefer2018 7-network label order, labels 1..N -> index 0..N-1"},
    )


def label_index(name: str = "schaefer200") -> dict:
    a = get_atlas(name)
    return {lab: i for i, lab in enumerate(a.labels)}


# --------------------------------------------------------------------------- #
# builders (run once; require nilearn + nibabel and network access)
# --------------------------------------------------------------------------- #
def volumetric_centroids(img) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (label_values, centroids_mm, voxel_counts) for every nonzero label.
    centroid = affine @ mean(voxel index), which equals mean voxel mm coordinate."""
    data = np.asarray(img.dataobj).astype(np.int64)
    if data.ndim == 4:
        data = data[..., 0]
    labs = np.unique(data)
    labs = labs[labs != 0]
    ijk = np.argwhere(data != 0)
    vals = data[data != 0]           # same C order as argwhere
    cents, counts = [], []
    for v in labs:
        sel = ijk[vals == v]
        m = sel.mean(axis=0)
        cents.append(img.affine[:3, :3] @ m + img.affine[:3, 3])
        counts.append(len(sel))
    return labs, np.array(cents), np.array(counts)


def overlap_mapping(img_a, img_b) -> tuple[np.ndarray, np.ndarray]:
    """For each label of img_b (1..N), the img_a label with the largest voxel
    overlap, and the Dice coefficient of that pair."""
    a = np.asarray(img_a.dataobj).astype(np.int64)
    b = np.asarray(img_b.dataobj).astype(np.int64)
    if a.shape != b.shape or not np.allclose(img_a.affine, img_b.affine):
        raise ValueError("images not on the same grid")
    nb = int(b.max())
    best = np.zeros(nb, int)
    dice = np.zeros(nb)
    for lb in range(1, nb + 1):
        mb = b == lb
        cand, cnt = np.unique(a[mb], return_counts=True)
        keep = cand != 0
        cand, cnt = cand[keep], cnt[keep]
        la = int(cand[np.argmax(cnt)])
        best[lb - 1] = la
        dice[lb - 1] = 2 * cnt.max() / (mb.sum() + (a == la).sum())
    return best, dice


def _load_coords(path) -> np.ndarray:
    import nibabel as nib
    p = str(path)
    if ".gii" in p:
        img = nib.load(p)
        return np.asarray(img.darrays[0].data, float)
    return np.asarray(nib.freesurfer.read_geometry(p)[0], float)


def fsaverage5_centroids(n: int, annot_dir: Path) -> np.ndarray:
    """Surface centroids from micapipe fsaverage5 annotations: mean coordinate of
    the parcel's vertices on the mid-thickness surface approximated as
    (pial + white)/2 of nilearn's fsaverage5. Returned in canonical order."""
    import nibabel as nib
    from nilearn import datasets
    fs = datasets.fetch_surf_fsaverage("fsaverage5")
    out = {}
    for h, hh in (("lh", "left"), ("rh", "right")):
        pial = _load_coords(fs[f"pial_{hh}"])
        white = _load_coords(fs[f"white_{hh}"])
        mid = (np.asarray(pial, float) + np.asarray(white, float)) / 2
        lab, ctab, names = nib.freesurfer.read_annot(str(Path(annot_dir) / f"{h}.schaefer-{n}_mics.annot"), orig_ids=True)
        names = [x.decode() for x in names]
        for k, nm in enumerate(names):
            if "Medial_Wall" in nm or nm.lower() == "medial_wall":
                continue
            sel = lab == ctab[k, 4]
            out[nm] = mid[sel].mean(axis=0)
    return out


def build_atlas_tables(out_dir: Path, annot_dir: Path | None = None) -> dict:
    """Write schaefer{N}_nodes.csv, schaefer{N}_17to7.csv and atlas_checksums.json."""
    import pandas as pd
    from nilearn.datasets import fetch_atlas_schaefer_2018
    import nibabel as nib
    out_dir = Path(out_dir)
    sums, report = {}, {}
    for n in SUPPORTED:
        rows = {}
        for res in (2, 1):
            at = fetch_atlas_schaefer_2018(n_rois=n, yeo_networks=7, resolution_mm=res, verbose=0)
            labels = [l.decode() if isinstance(l, bytes) else str(l) for l in at.labels]
            if labels[0].lower().startswith("background"):
                labels = labels[1:]
            img = nib.load(at.maps)
            labs, cents, counts = volumetric_centroids(img)
            if not (labs == np.arange(1, n + 1)).all():
                raise RuntimeError(f"schaefer{n} {res}mm labels are not 1..{n}")
            rows[res] = (labels, cents, counts, Path(at.maps).name, _sha256(Path(at.maps)))
        labels = rows[2][0]
        assert labels == rows[1][0]
        parsed = [parse_label(l) for l in labels]
        df = pd.DataFrame({
            "index": np.arange(n), "label_value": np.arange(1, n + 1), "label": labels,
            "hemi": [p[0] for p in parsed], "network7": [p[1] for p in parsed],
            "x_2mm": rows[2][1][:, 0], "y_2mm": rows[2][1][:, 1], "z_2mm": rows[2][1][:, 2],
            "nvox_2mm": rows[2][2],
            "x_1mm": rows[1][1][:, 0], "y_1mm": rows[1][1][:, 1], "z_1mm": rows[1][1][:, 2],
            "nvox_1mm": rows[1][2],
        })
        if annot_dir is not None:
            sc = fsaverage5_centroids(n, annot_dir)
            xyz = np.array([sc[l] for l in labels])
            df["x_fsa5"], df["y_fsa5"], df["z_fsa5"] = xyz.T
        assert set(df.network7) <= set(NETWORKS7)
        assert (df.hemi[: n // 2] == "L").all() and (df.hemi[n // 2:] == "R").all()
        p = out_dir / f"schaefer{n}_nodes.csv"
        df.to_csv(p, index=False, float_format="%.6f")
        sums[p.name] = _sha256(p)
        # 17 -> 7 mapping at 1 mm (finest grid)
        a7 = nib.load(fetch_atlas_schaefer_2018(n_rois=n, yeo_networks=7, resolution_mm=1, verbose=0).maps)
        at17 = fetch_atlas_schaefer_2018(n_rois=n, yeo_networks=17, resolution_mm=1, verbose=0)
        a17 = nib.load(at17.maps)
        l17 = [l.decode() if isinstance(l, bytes) else str(l) for l in at17.labels]
        if l17[0].lower().startswith("background"):
            l17 = l17[1:]
        best, dice = overlap_mapping(a7, a17)
        m = pd.DataFrame({"label17_value": np.arange(1, n + 1), "label17": l17,
                          "label7_value": best, "label7": [labels[b - 1] for b in best],
                          "dice": dice})
        p2 = out_dir / f"schaefer{n}_17to7.csv"
        m.to_csv(p2, index=False, float_format="%.6f")
        sums[p2.name] = _sha256(p2)
        report[n] = {"is_permutation": bool(len(set(best)) == n), "min_dice": float(dice.min()),
                     "src_2mm": rows[2][3:], "src_1mm": rows[1][3:]}
    (out_dir / "atlas_checksums.json").write_text(json.dumps(sums, indent=1))
    (out_dir / "atlas_build_report.json").write_text(json.dumps(report, indent=1, default=str))
    return report


def map_17_to_7(n: int) -> np.ndarray:
    """perm such that M7 = M17[np.ix_(perm, perm)]: perm[i] = 0-based 17-network
    index of the parcel at canonical (7-network) index i."""
    import pandas as pd
    p = _data_dir() / f"schaefer{n}_17to7.csv"
    sums = json.loads((_data_dir() / "atlas_checksums.json").read_text())
    if sums[p.name] != _sha256(p):
        raise RuntimeError(f"checksum mismatch for {p.name}")
    m = pd.read_csv(p)
    if m["dice"].min() < 0.999 or m["label7_value"].nunique() != n:
        raise RuntimeError("17->7 overlap mapping is not one-to-one")
    perm = np.empty(n, int)
    perm[m["label7_value"].to_numpy() - 1] = m["label17_value"].to_numpy() - 1
    return perm

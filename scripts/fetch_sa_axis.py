"""Fetch the Sydnor et al. (2021) sensorimotor-association (S-A) axis parcellated to Schaefer-200
(17-network release by the authors) and map it to scfc's canonical 7-network node order.

Source: github.com/PennLINC/S-A_ArchetypalAxis, commit edaad95a9c2eb3b5c44567907b8d4343d357651d,
file FSLRVertex/SensorimotorAssociation_Axis_parcellated/SensorimotorAssociation.Axis.Schaefer200.17Networks.pscalar.nii
(sha256 571fefdad412be36718c18145aee1c88be6be2058d0775bf2bec72ba5452d40d).
The source repository declares no licence, so the values are NOT redistributed in this repository;
this script regenerates them. Cite: Sydnor VJ et al. (2021) Neuron, doi:10.1016/j.neuron.2021.06.016.
Output: data/derived/schaefer200_sa_axis.csv (index, label, hemi, network7, sa_axis_value, sa_axis_rank).
"""
import hashlib, pathlib, urllib.request
import nibabel as nib, numpy as np, pandas as pd
from importlib.resources import files

COMMIT = "edaad95a9c2eb3b5c44567907b8d4343d357651d"
PATH = ("FSLRVertex/SensorimotorAssociation_Axis_parcellated/"
        "SensorimotorAssociation.Axis.Schaefer200.17Networks.pscalar.nii")
SHA256 = "571fefdad412be36718c18145aee1c88be6be2058d0775bf2bec72ba5452d40d"

def main(out="data/derived/schaefer200_sa_axis.csv", cache="data/derived/SA_s200_17.pscalar.nii"):
    cache = pathlib.Path(cache); cache.parent.mkdir(parents=True, exist_ok=True)
    if not cache.exists():
        urllib.request.urlretrieve(f"https://raw.githubusercontent.com/PennLINC/S-A_ArchetypalAxis/{COMMIT}/{PATH}", cache)
    h = hashlib.sha256(cache.read_bytes()).hexdigest()
    if h != SHA256:
        raise RuntimeError(f"checksum mismatch: {h}")
    img = nib.load(str(cache))
    names = [str(n) for n in img.header.get_axis(1).name]
    vals = np.asarray(img.get_fdata()).ravel()
    m = pd.read_csv(files("scfc.data") / "schaefer200_17to7.csv")
    nodes = pd.read_csv(files("scfc.data") / "schaefer200_nodes.csv")
    d = dict(zip(m.label17, m.label7)); assert set(names) == set(d)
    s7 = pd.Series({d[n]: v for n, v in zip(names, vals)})
    sa = nodes[["index", "label", "hemi", "network7"]].copy()
    sa["sa_axis_value"] = s7.loc[sa.label].values
    sa["sa_axis_rank"] = sa.sa_axis_value.rank(method="first").astype(int)
    sa.to_csv(out, index=False)
    return sa

if __name__ == "__main__":
    sa = main()
    print(sa.groupby("network7").sa_axis_rank.mean().sort_values().round(1).to_dict())

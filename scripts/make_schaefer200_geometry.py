"""Build configs/schaefer200_geometry.npz for synthetic benchmark runs (GEOMETRY ONLY; no connectome data).

Stand-in for the DATA-track ``scfc.atlas.get_atlas('schaefer200')`` until it lands:
  centroids : true volumetric centroids (mean voxel MNI coordinate per label, 1 mm atlas), node order = labels 1..200
  hemi, network7, labels : parsed from the Schaefer-2018 7-network label names
  sa_axis   : Yeo-7 network rank (PLACEHOLDER S-A-like axis, pilot limitation 4 — replace with Sydnor 2021 axis)
  sphere    : per-parcel centroids on the fsaverage5 sphere (atlas projected to the pial surface with
              nearest-most-frequent sampling; mean of parcel vertex sphere coordinates, re-projected to the sphere)
Usage: python scripts/make_schaefer200_geometry.py [nilearn_data_dir] [out.npz]
"""
import sys
import numpy as np
import nibabel as nib
from nilearn import datasets, surface

from scfc.nulls import sphere_centroids_from_vertex_labels
from scfc.simulate import NET_RANK

data_dir = sys.argv[1] if len(sys.argv) > 1 else None
out = sys.argv[2] if len(sys.argv) > 2 else "configs/schaefer200_geometry.npz"
atl = datasets.fetch_atlas_schaefer_2018(n_rois=200, yeo_networks=7, resolution_mm=1, data_dir=data_dir)
labels = [l.decode() if isinstance(l, bytes) else str(l) for l in atl.labels]
labels = [l for l in labels if l != "Background"]
assert len(labels) == 200
img = nib.load(atl.maps)
lab = np.asarray(img.dataobj).astype(int)
ijk = np.argwhere(lab > 0)
xyz = nib.affines.apply_affine(img.affine, ijk)
ids = lab[tuple(ijk.T)]
cent = np.stack([xyz[ids == k].mean(0) for k in range(1, 201)])
hemi = np.array(["L" if "_LH_" in l else "R" for l in labels])
net = np.array([l.split("_")[2] for l in labels])
sa = np.array([NET_RANK[x] for x in net])
fs = datasets.fetch_surf_fsaverage("fsaverage5")
sphere = np.full((200, 3), np.nan)
nverts = np.zeros(200, int)
for h, pial, sph in (("L", fs.pial_left, fs.sphere_left), ("R", fs.pial_right, fs.sphere_right)):
    vl = np.rint(surface.vol_to_surf(img, pial, interpolation="nearest_most_frequent", radius=3.0)).astype(int)
    sc = surface.load_surf_mesh(sph).coordinates
    ix = np.flatnonzero(hemi == h)
    sphere[ix] = sphere_centroids_from_vertex_labels(sc, vl, ix + 1)
    nverts[ix] = [np.sum(vl == k + 1) for k in ix]
missing = np.flatnonzero(np.isnan(sphere[:, 0]))
assert np.all(sphere[hemi == "L", 0][~np.isnan(sphere[hemi == "L", 0])] < 1e9)
np.savez(out, centroids=cent, hemi=hemi, network7=net, labels=np.array(labels), sa_axis=sa, sphere=sphere,
         n_vertices=nverts)
print(f"wrote {out}; parcels without surface vertices: {missing.tolist()}; vertices/parcel min {nverts.min()} "
      f"median {int(np.median(nverts))}")

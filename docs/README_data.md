> Status: historical v0.2 DATA-track report, layout sections still cited. Last verified: 2026-12-25 (classification only, analysis not rerun). Owner: code in `scfc/io/` and `scfc/atlas.py` for current behaviour; `docs/DATA_PROVENANCE.md` for inputs and checksums. Track status, module lists and not-done items are as of v0.2 integration and are superseded; verify layout claims against code before citing.

# scfc v0.2 — data layer (DATA track)

Modules: `scfc/io/__init__.py` (Connectome), `scfc/io/split.py`, `scfc/io/mica.py`, `scfc/io/ebrains.py`,
`scfc/io/_http.py`, `scfc/atlas.py`, `scfc/geometry.py`, `scfc/provenance.py`; package data in `scfc/data/`;
tests in `tests/` (`pytest` from the package root; `pytest.ini` sets `pythonpath = .`).

Not done by this track: moving the v0.1 modules (`structural.py`, `functional.py`, `robustness.py`, `cli.py`,
`config.py`) to `legacy/`. This is left to integration so the two tracks do not edit the same files.
`coupling.py` and `viz.py` are not touched either.

## 1. Canonical node order
Index `i` (0..N-1) is label value `i+1` of `Schaefer2018_{N}Parcels_7Networks_order_FSLMNI152_{1,2}mm`,
i.e. nilearn `fetch_atlas_schaefer_2018(n_rois=N, yeo_networks=7)` (nilearn 0.14.1). The order is LH 1..N/2,
then RH. It is cortex only. `scfc.atlas.get_atlas('schaefer200')` returns:
- `labels`, `hemi` ('L'/'R') and `network7`, all parsed from the label strings;
- `centroids_mni`: true volumetric centroids, i.e. the mean voxel mm coordinate (affine applied to the mean
  voxel index) of the 2 mm image;
- `centroids_mni_1mm` (1 mm image) and `centroids_fsaverage5` (surface centroids, see §5).

Node tables `scfc/data/schaefer{100,200,400}_nodes.csv` are verified on every load against
`atlas_checksums.json`:
```
{
 "schaefer100_nodes.csv": "d4d4910999beca0a9fcb3b017b65e61990e5b172645513debfa773f34d31a0ae",
 "schaefer100_17to7.csv": "4b48a07b35d7834e67026a00d2a46565704360b430d8aeb9542b2567558202f9",
 "schaefer200_nodes.csv": "6c0659b66ee7d5322fc4256466b71a2ba779dac710fd0872143f4e77599b235d",
 "schaefer200_17to7.csv": "c41cf6fbea93bd184b31a2625debe0b925f5202a54272522dad26491eb640137",
 "schaefer400_nodes.csv": "b97156e4b4fe7eb47924a415f982b9b14046442c93ebfddf7087f53de7ac143b",
 "schaefer400_17to7.csv": "c1899b45342c68a44a576f56070c6fc915f0fe66a11d856fd27a12d47b3ab6a6",
 "mica_schaefer100_layout.csv": "2b758b9ab437eab93dad07a6d23f273703b819ada76cdae931aa5bc7c1ca2f30",
 "mica_schaefer200_layout.csv": "2a74b11597b5ae53e79c4fd8d378c6c858427e38877d1ee7fb422ba5a2ef6044",
 "mica_schaefer400_layout.csv": "88477bf2cc2e523a363d779706f3bfadacae72e942a50e8db6dc45a13824c84c"
}
```

## 2. Exploration / confirmatory firewall (`scfc/io/split.py`)
The rule text is stored verbatim in `split_manifest.json`. The manifest was created
**2026-10-20T21:53:23+00:00**, before any data beyond the verification files were downloaded, and saved as an artifact
first. Exploration sets:
- mica-mics (N=50): HC001, HC002, HC006, HC007, HC012, HC024, HC026, HC036, HC038, HC047
- domhof-ebrains (N=200): 000, 052, 057, 059, 062, 104, 124, 132, 154, 187

Subject lists come from the zip central-directory listings (sha256 values are in the manifest).

How the firewall is enforced:
- Every loader and downloader calls `check_access` **before** any file or network I/O.
- A confirmatory subject raises `FirewallError` unless `SCFC_CONFIRMATORY_UNLOCK` is set to a non-empty
  (non-whitespace) preregistration identifier.
- `load_manifest()` re-applies the rule to the stored subject list and raises if the stored sets differ.

Every load and download appends a JSON line to `$SCFC_PROVENANCE_LOG` (default `./scfc_provenance.jsonl`).
Each line records time, dataset, subject, atlas, partition, unlock id, and file paths with sha256 and byte
counts.

## 3. MICA-MICs (OSF j532r, CC0; micapipe v0.1.1 derivatives)
### 3.1 Layout (verified on files)
| file | size (Schaefer-N) | storage | rows |
|---|---|---|---|
| desc-sc, desc-edgeLength (dwinative) | 14+2+N | upper-triangular, comma-separated, ~5 significant digits | 14 subcortical, LH medial wall, LH parcels, RH medial wall, RH parcels |
| desc-fc, desc-timeseries (fsnative) | 14+2+N (ts: T x (14+2+N)) | fc upper-triangular, comma-separated, ~5 significant digits | same as SC |
| desc-gd (fsnative midsurface) | 2+N | full matrix, space-separated, 12 decimals | LH medial wall, LH parcels, RH medial wall, RH parcels |

- Medial-wall SC/FC rows sit at indices 14 and 15+N/2. SC medial-wall rows are zero. FC medial-wall rows are
  **not** zero (HC001 s100: mean |r| = 0.27 and 0.27). The loader drops both by explicit index from the
  layout table.
- GD's interhemispheric block is exactly 0 (not computed), so it becomes NaN.
- GD is asymmetric by construction. Row i is the mean geodesic distance from the *centre vertex* of parcel i
  to all vertices of parcel j, and the diagonal is the mean centre-to-own-parcel distance (HC001 s100 median
  18.0 mm). The loader applies `(G + G.T)/2`, sets the diagonal to 0 and records the max |G − Gᵀ| in
  `meta['gd_max_abs_asymmetry_mm']` (HC001 s100: 29.1 mm; s200 exploration: 20.6–24.5 mm).
- The released text files were **re-saved** compared with the micapipe code: they are comma-separated with
  ~5 significant digits, whereas `03_FC.py` writes `%.6f` with spaces. As a result, FC equals corrcoef(ts)
  only to ≤ 8e-6, and SC carries a relative rounding error of ≤ ~5e-5.
- Edge length (`length`) is NaN where SC = 0 and on the diagonal. It is a tractography-derived quantity, not
  an SC-independent geometry covariate.
- MPC is not loaded (it is not in the Connectome contract).

### 3.2 Evidence that parcel order = canonical order
Source: micapipe git tag `v0.1.1`, commit `d7727023e20bd8221c211d90b4b5f6ce49fbf7b9` (2021-08-31). The
MICA-MICs paper and `processing_parameters.json` name v0.1.1.
1. **FC/timeseries columns**: in `functions/03_FC.py`, each vertex is assigned its index in the annot colour
   table (`np.where(ctab_lh[:,4] == labels_lh[x])`). RH indices are offset by `len(ctab_lh)`. The cortical
   columns are `np.unique` of these indices, i.e. ctab order, appended after the subcortical columns.
2. **GD rows**: `functions/geoDistMapper.py` uses the same ctab-index construction, with `uparcel = np.unique(parc)`.
3. **SC/edgeLength rows**: the volume parcellation is built with `mri_aparc2aseg` (labels 1000 + ctab index;
   `02_post-structural.sh`), and medial-wall labels 1000/2000 are zeroed before `tck2connectome`
   (`03_SC.sh`). `connectome_slicer.R` keeps rows `sort(c(lut1$mics, lut2$mics))`, i.e. ascending label value
   = ctab order. Subcortical rows come first in FreeSurfer code order 10,11,12,13,17,18,26,49..54,58
   (L thalamus, caudate, putamen, pallidum, hippocampus, amygdala, accumbens, then R).
4. **LUT ↔ annot ↔ nilearn**: in `parcellations/lut/lut_schaefer-{100,200,400}_mics.csv`, the `mics` column
   equals 1000/2000 + ctab index for every row. Its labels equal the annot ctab names except for the
   medial-wall string. The non-medial-wall ctab names of `{lh,rh}.schaefer-{N}_mics.annot` equal the nilearn
   7-network labels 1..N **in order** at N = 100, 200 and 400. Every ctab entry is used by at least one
   fsaverage5 vertex.
5. Encoded as `scfc/data/mica_schaefer{N}_layout.csv` (sha256 in `atlas_checksums.json`). The permutation is
   applied explicitly and is order-preserving at every N: `{"mica_schaefer100_layout.csv": true, "mica_schaefer200_layout.csv": true, "mica_schaefer400_layout.csv": true}`.
6. **Data-level check (independent of the code reading)**: the correlation of within-hemisphere GD with MNI
   Euclidean distance under canonical order is compared with the maximum over within-hemisphere random
   permutations of the Euclidean matrix (see §6). The interhemispheric zero block confirms the LH/RH split.

Residual assumptions:
- The shipped derivatives were produced by code equivalent to tag v0.1.1. Within-release version strings
  conflict (0.1.1 vs 0.0.1; see dataset_verification.md).
- A parcel with no vertices on a subject's native surface would shrink FC/GD (via `np.unique`). The loader
  raises on any size mismatch and on all-zero cortical FC rows. No such case occurred in the 10 exploration
  subjects at Schaefer-200.

## 4. Domhof EBRAINS (v1.1 doi:10.25493/NVS8-XS5; CC BY 4.0 + HCP Open Access DUT)
### 4.1 Layout (verified on files)
- `{N}-Schaefer17Networks/1StructuralConnectivity/{sub}/Counts.csv`: raw counts, integer, symmetric, nonzero
  diagonal. The loader sets the diagonal to 0 and records the trace in meta.
- `Lengths.csv`: mean streamline length in mm. The loader symmetrises it and sets NaN where Counts = 0 and on
  the diagonal.
- `2FunctionalConnectivity/{sub}/EmpCorrFC_{concatenated,REST1-LR,REST1-RL,REST2-LR,REST2-RL}.csv`:
  Pearson r with diagonal 0. The loader sets the diagonal to 1.
- All files are whitespace-delimited N x N with no header. Only Schaefer 100 and 200 exist; there are no
  distance matrices, no atlas images and no GD (`gd=None`).

### 4.2 Evidence for row order and the 17→7 mapping
1. `0ImageProcessing/Modifications.sh` (read from the v1.1 200-Schaefer17Networks.zip) proceeds as follows:
   - `mris_ca_label` with `Schaefer2018_200Parcels_17Networks.gcs` on the FreeSurfer subject "MNI";
   - `mri_aparc2aseg`, flirt 6-dof to MNI152 1 mm, nearest-neighbour interpolation;
   - LH label = value − 1000 (1001..1999), RH = value − 2000 + N/2;
   - 3 mm box dilation.

   Volume labels therefore equal the gcs colour-table index. Modifications.md and Link.txt are saved in
   `evidence/`.
2. The `.gcs` files themselves are distributed only via Dropbox (CBIG README). **They were not opened.**
   Cross-check performed instead, at CBIG master `634f676630929a71297852d01dd92a287103e861`: the CBIG README
   states that `mris_ca_label` with these gcs writes `?h.Schaefer2018_<N>Parcels_17Networks_order.annot` and
   that aparc2aseg labels LH from 1001 and RH from 2001. The `project_to_individual/Schaefer2018_{100,200}Parcels_17Networks_order_LUT.txt`
   cortical codes are exactly 1001..1000+N/2 and 2001..2000+N/2. Both the LUT names and the fsaverage5
   `_order.annot` ctab names equal the nilearn 17-network labels 1..N in order.
3. **17→7 mapping**: computed by the maximum voxel overlap between the CBIG/nilearn 7- and 17-network 1 mm MNI
   volumes (`scfc/data/schaefer{N}_17to7.csv`). It is one-to-one with Dice = 1.000 for every parcel at
   N = 100, 200 and 400, and preserves hemisphere. It is not the identity: the number of fixed points is
   11/100, 6/200 and 4/400.
   `M7 = M17[np.ix_(perm, perm)]` with `perm = scfc.atlas.map_17_to_7(N)`.
4. **Data-level check**: Lengths vs MNI Euclidean distance, with and without the mapping (§6).

Caveat: Domhof parcels are a gcs re-labelling of a FreeSurfer "MNI" subject, registered with 6 dof and
dilated by 3 mm. They are **not** the CBIG MNI volume, so CBIG volumetric centroids are an approximation for
this dataset. This could not be quantified because the release ships no atlas images.

### 4.3 HCP Open Access Data Use Terms
Recorded statement, 2026-10-20: the user informed the lead agent that they *have accepted, or are accepting
now,* the HCP WU-Minn Open Access Data Use Terms. On that basis, Domhof Schaefer-200 files were downloaded
for the 10 exploration subjects only. `download_domhof` still refuses to run unless `accept_hcp_terms=True`
is passed, and every download log line carries `hcp_terms_asserted: true`. Confirmatory Domhof subjects stay
locked by the firewall. Re-sharing derived Domhof matrices must also respect the HCP terms; the legal
interplay with CC BY was not assessed.

## 5. Centroids: MNI volume vs surface (quantified)
MICA-MICs parcels live on each subject's native surface. Domhof parcels live on a gcs-labelled "MNI" subject.
The MNI152 volumetric centroids are therefore a group-level approximation. Comparison with surface centroids
from the micapipe fsaverage5 annotations: vertex mean on the mid-thickness surface, approximated as
(pial + white)/2 of nilearn's fsaverage5 (fsaverage/MNI305 space, so this partly reflects the MNI305 vs
MNI152 difference as well as volume vs surface):

| atlas | disp_vol_vs_fsa5_median | disp_vol_vs_fsa5_max | r_E_vol_fsa5 | medabs_dE_vol_fsa5 | disp_1v2_max | r_E_1v2 | n_fixed_17to7 |
|---|---|---|---|---|---|---|---|
| schaefer100 | 3.615 | 9.183 | 0.998 | 2.566 | 0.481 | 1.000 | 11 |
| schaefer200 | 3.669 | 10.250 | 0.997 | 2.445 | 0.776 | 1.000 | 6 |
| schaefer400 | 3.573 | 14.506 | 0.997 | 2.365 | 0.964 | 1.000 | 4 |


`disp_*` = per-parcel centroid displacement in mm; `r_E_*` = correlation of the upper-triangular Euclidean
distances; `medabs_dE` = median |ΔE| in mm.

Not quantified: per-subject native-surface centroids. These would need FreeSurfer surfaces, which the
MICA-MICs derivatives zip does not contain (raw T1w and a FreeSurfer licence would be required).

## 6. Exploration-set checks (Schaefer-200)
Under the canonical order, MICA-MICs within-hemisphere GD correlates with MNI Euclidean distance far above
100 within-hemisphere shuffles (`r_gd_E` vs `r_gd_E_perm_max`). Columns:
- `fc_vs_corrcoef`: max |FC − corrcoef(ts)|;
- `T`: time points (695 for 8/10 subjects, 795 for HC001 and HC002 — **unexplained**, not in the paper's
  description; flag before analysis);
- `n_nan_gd_within`: NaN count among within-hemisphere GD entries.

| subject | T | fc_vs_corrcoef | sc_density | r_gd_E | r_gd_E_perm_max | r_len_E | gd_asym | n_nan_gd_within |
|---|---|---|---|---|---|---|---|---|
| HC001 | 795 | 7.22e-06 | 0.975 | 0.863 | 0.043 | 0.799 | 21.790 | 0 |
| HC002 | 795 | 8.00e-06 | 0.984 | 0.859 | 0.047 | 0.782 | 22.874 | 0 |
| HC006 | 695 | 7.20e-06 | 0.945 | 0.864 | 0.043 | 0.803 | 22.795 | 0 |
| HC007 | 695 | 7.59e-06 | 0.949 | 0.872 | 0.042 | 0.811 | 22.853 | 0 |
| HC012 | 695 | 7.40e-06 | 0.982 | 0.851 | 0.045 | 0.822 | 22.765 | 0 |
| HC024 | 695 | 7.02e-06 | 0.960 | 0.862 | 0.045 | 0.812 | 23.714 | 0 |
| HC026 | 695 | 7.46e-06 | 0.783 | 0.861 | 0.046 | 0.768 | 20.613 | 0 |
| HC036 | 695 | 7.34e-06 | 0.978 | 0.853 | 0.044 | 0.800 | 24.485 | 0 |
| HC038 | 695 | 6.60e-06 | 0.979 | 0.858 | 0.050 | 0.785 | 20.921 | 0 |
| HC047 | 695 | 7.27e-06 | 0.974 | 0.856 | 0.042 | 0.789 | 23.157 | 0 |


Domhof (`r_len_E_mapped` = after 17→7 mapping; `unmapped` = raw 17-network order paired with 7-network
centroids; `perm_max` = maximum over 100 within-hemisphere shuffles of the mapped matrix;
`r_fc_REST1LR_REST2LR` = edgewise FC similarity across days):

| subject | sc_density | r_len_E_mapped | r_len_E_unmapped | r_len_E_perm_max | r_fc_E_mapped | r_fc_REST1LR_REST2LR |
|---|---|---|---|---|---|---|
| 0.000 | 0.832 | 0.763 | 0.284 | 0.250 | 0.140 | 0.720 |
| 52.000 | 0.868 | 0.760 | 0.279 | 0.244 | 0.189 | 0.813 |
| 57.000 | 0.836 | 0.783 | 0.279 | 0.230 | 0.214 | 0.816 |
| 59.000 | 0.810 | 0.767 | 0.281 | 0.252 | 0.181 | 0.420 |
| 62.000 | 0.849 | 0.766 | 0.266 | 0.234 | 0.205 | 0.788 |
| 104.000 | 0.774 | 0.750 | 0.266 | 0.226 | 0.274 | 0.599 |
| 124.000 | 0.796 | 0.770 | 0.278 | 0.247 | 0.228 | 0.641 |
| 132.000 | 0.765 | 0.769 | 0.270 | 0.240 | 0.202 | 0.861 |
| 154.000 | 0.864 | 0.775 | 0.270 | 0.237 | 0.251 | 0.762 |
| 187.000 | 0.807 | 0.766 | 0.296 | 0.249 | 0.230 | 0.655 |


These are data-integrity checks of node order, not results.

## 7. Connectome contract as implemented
| field | MICA-MICs | Domhof |
|---|---|---|
| `sc` | SIFT2-weighted streamline count, cortex-only, symmetric, diag 0 | raw iFOD2 count, symmetric, diag 0 |
| `fc` | Pearson r (surface, 10 mm FWHM, no GSR), diag 1 | Pearson r (volumetric MNI, ICA-FIX, no GSR), diag 1; `fc_run` selects the run |
| `length` | mean streamline length, NaN where sc = 0 and on diag | same |
| `gd` | symmetrised, diag 0, NaN between hemispheres | `None` |
| `meta` | files (path, sha256, bytes), partition, unlock_id, GD asymmetry, source/licence notes | files, partition, unlock_id, fc_run, removed SC trace |

## 8. Reproducing
```
from scfc.io import split, mica, ebrains
mica.download_mica(split.exploration_subjects('mica-mics'), 'schaefer200', dest='data/mica-mics')
ebrains.download_domhof(split.exploration_subjects('domhof-ebrains'), 'schaefer200',
                        dest='data/domhof-ebrains', accept_hcp_terms=True)
```
Rebuilding package data (requires nilearn atlases plus micapipe tag v0.1.1 `parcellations/`):
`scfc.atlas.build_atlas_tables(out_dir, annot_dir)` followed by
`scfc.io.mica.build_layout_tables(micapipe_dir, out_dir, commit)`.

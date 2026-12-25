> Status: current for v1.0.0. Last verified: 2026-12-25 (classification only, analysis not rerun). Owner: this file (every external input, version and checksum). Dataset terms and licences are owned by their providers; verify before download.

# Data provenance — every external input to scfc v1.0.0

All sha256 values below were computed from the files in this repository at release preparation (or are quoted from the stored manifests named in each row). Files that are not in the repository are marked *not redistributed*.

## 1. Datasets

| dataset | version / file | identifier | licence / terms | used for |
|---|---|---|---|---|
| MICA-MICs (Royer et al. 2022, Sci Data 9:569, doi:10.1038/s41597-022-01682-y) | micapipe v0.1.1 derivatives, `micapipe_MICs_v1.1.zip` (`https://osf.io/download/x7qr2/`) | OSF j532r, doi:10.17605/OSF.IO/J532R | CC0 1.0 | primary dataset (50 subjects; 10 exploration, 40 confirmatory) |
| Domhof et al., *Parcellation-based structural and resting-state functional brain connectomes of a healthy cohort* | v1.1, `200-Schaefer17Networks.zip` (EBRAINS data-proxy bucket `p22717-hbp-d000059_Atlas_based_HCP_connectomes_v1.1_pub`) | doi:10.25493/NVS8-XS5 | CC BY 4.0 + HCP WU-Minn Open Access Data Use Terms | replication dataset (200 subjects; 10 exploration, 190 confirmatory) |
| same, later version | v1.2 | doi:10.25493/3PMM-FPW | as above | not downloaded; recorded as the current version (per the project's dataset check, v1.2 changed only the Julich-Brain files; not re-verified for this release) |
| Domhof et al. 2021, Netw Neurosci 5:798 | article describing the release | doi:10.1162/netn_a_00202 | — | processing description |

Subject lists were read from the zip central directories (`subject_list_sources` in the split manifest):

- `mica-mics`: mics_v1.1_ziplisting.csv (artifact a7349166-a3ba-4c0e-94dd-ff6ae4217fac, version veb5dbec2) = central directory of OSF micapipe_MICs_v1.1.zip (osf.io/download/x7qr2); sha256 `44df261c19fa22d692c1d7256fa46a50cd86d12ab183554b5cd23bfdd51598f9`; extraction `regex micapipe/(sub-HC\d+)/ ; 'sub-' prefix stripped`.
- `domhof-ebrains`: ebrains_schaefer100_ziplisting.csv (artifact e04a2b4f-6df2-46fd-9e38-95ce940516fd, version vc6c1775d) = central directory of EBRAINS v1.1 100-Schaefer17Networks.zip; sha256 `3697d36b90c94dd6b8284cedc5842700e2cd21227a863bfcb8727ec9d0dadc86`; extraction `regex 100-Schaefer17Networks/1StructuralConnectivity/(\d{3})/ ; consistent with dataset_verification.md (folders 000-199)`.
- `evidence/ebrains_schaefer200_ziplisting.csv` (EBRAINS v1.1 200-Schaefer17Networks.zip listing): sha256 `30d973b3d5e9eb28b14a10f7ef6f1e80340761176e460b6f1b5df7e1e79e3d97`.

Files fetched per subject (Schaefer-200): MICA-MICs `desc-sc`, `desc-edgeLength`, `desc-fc`, `desc-timeseries`, `desc-gd`, and the FSL eddy files `dwi/eddy/dwi_post_eddy.eddy_{movement_rms,restricted_movement_rms,outlier_map,outlier_report}`; Domhof `Counts.csv`, `Lengths.csv`, `EmpCorrFC_{concatenated,REST1-LR,REST1-RL,REST2-LR,REST2-RL}.csv`. Per-file sha256 are written to `data/exploration_sha256.csv` / `data/confirmatory_sha256.csv` and to the provenance JSONL by `scripts/fetch_confirmatory.py`. These ledgers are data-derived and are not committed.

HCP terms: the Domhof downloader refuses without an explicit `accept_hcp_terms=True` (`--accept-hcp-terms`). The author recorded acceptance of the HCP Open Access Data Use Terms on 2026-10-20 (`docs/README_data.md` §4.3). Every user must accept them independently.

## 2. Node-order evidence and atlas sources

| input | source and version | sha256 (file in repo) | licence |
|---|---|---|---|
| `evidence/micapipe_v0.1.1/02_post-structural.sh` | github.com/MICA-MNI/micapipe tag v0.1.1, commit `d7727023e20bd8221c211d90b4b5f6ce49fbf7b9` | `2f142c439022ee372a22e9f40dd65ea6915dfbe147ef21f8b01a33e26a811395` | GPL-3.0 |
| `evidence/micapipe_v0.1.1/03_FC.py` | github.com/MICA-MNI/micapipe tag v0.1.1, commit `d7727023e20bd8221c211d90b4b5f6ce49fbf7b9` | `51b1f78c7c33dd5e4ddc0f7d672aa0d88506a7c5ff3ed24210a27a694f847f90` | GPL-3.0 |
| `evidence/micapipe_v0.1.1/03_SC.sh` | github.com/MICA-MNI/micapipe tag v0.1.1, commit `d7727023e20bd8221c211d90b4b5f6ce49fbf7b9` | `6e23692ec15860e27fd1cd5f6d8df24e63db8d9d0df9abbf110b789e34c38a7d` | GPL-3.0 |
| `evidence/micapipe_v0.1.1/connectome_slicer.R` | github.com/MICA-MNI/micapipe tag v0.1.1, commit `d7727023e20bd8221c211d90b4b5f6ce49fbf7b9` | `6b07e36725d1c6df45954292641a042c7703d6a617cede71232e85dc7329f622` | GPL-3.0 |
| `evidence/micapipe_v0.1.1/geoDistMapper.py` | github.com/MICA-MNI/micapipe tag v0.1.1, commit `d7727023e20bd8221c211d90b4b5f6ce49fbf7b9` | `d19dec40e8daafdf18035cca5164b1b04aeed7c787cf032884650846bd2801bc` | GPL-3.0 |
| `evidence/micapipe_v0.1.1/lut_schaefer-100_mics.csv` | github.com/MICA-MNI/micapipe tag v0.1.1, commit `d7727023e20bd8221c211d90b4b5f6ce49fbf7b9` | `0d07c3ffb13728152a28b06192295dcb4b586e86f7f62653818414539b1b86af` | GPL-3.0 |
| `evidence/micapipe_v0.1.1/lut_schaefer-200_mics.csv` | github.com/MICA-MNI/micapipe tag v0.1.1, commit `d7727023e20bd8221c211d90b4b5f6ce49fbf7b9` | `4d687e1a3d92c2b1cad31ffba92efb222bc3bc609f15965f1bf9c5ac22c874f6` | GPL-3.0 |
| `evidence/micapipe_v0.1.1/lut_schaefer-400_mics.csv` | github.com/MICA-MNI/micapipe tag v0.1.1, commit `d7727023e20bd8221c211d90b4b5f6ce49fbf7b9` | `b6b80ebe6b44ba813fd1c61c6288c1e972bd1812bd5400e9080363b550d111eb` | GPL-3.0 |
| `evidence/micapipe_v0.1.1/lut_subcortical-cerebellum_mics.csv` | github.com/MICA-MNI/micapipe tag v0.1.1, commit `d7727023e20bd8221c211d90b4b5f6ce49fbf7b9` | `fa295a5a98207ec0b0f6bb841043fb21c4da62b7dfa4d5605640accee8516585` | GPL-3.0 |
| `evidence/cbig/Schaefer2018_100Parcels_17Networks_order_LUT.txt` | github.com/ThomasYeoLab/CBIG master, commit `634f676630929a71297852d01dd92a287103e861` (Schaefer2018_LocalGlobal/Parcellations/project_to_individual) | `086b92da27b2152768f805909b838af06d8346cc59099a8662d287a7c5ba6c53` | MIT |
| `evidence/cbig/Schaefer2018_200Parcels_17Networks_order_LUT.txt` | github.com/ThomasYeoLab/CBIG master, commit `634f676630929a71297852d01dd92a287103e861` (Schaefer2018_LocalGlobal/Parcellations/project_to_individual) | `0c24bd3840a59461917c8b9813ec9e691ea02616e66e03166b20504724b524a4` | MIT |
| `evidence/domhof_s200_Modifications.sh` | read from the Domhof v1.1 `200-Schaefer17Networks.zip` (`0ImageProcessing/`) | `a1f170aef052daee49b58e15ce0da43ae2f14ce426cfeb5a4e5513e22bc254a3` | CC BY 4.0 |
| `evidence/domhof_s200_Modifications.md` | read from the Domhof v1.1 `200-Schaefer17Networks.zip` (`0ImageProcessing/`) | `c2cdf28bf97b61367de5b06c5d5311f8a15164ef7b2c8784687bc089dc6d2e86` | CC BY 4.0 |
| `evidence/domhof_s200_Link.txt` | read from the Domhof v1.1 `200-Schaefer17Networks.zip` (`0ImageProcessing/`) | `b8ceb724c78dfb7a8ff4f76c3f3c606b9a2dc033084c500b980fcc5622a1599d` | CC BY 4.0 |
| `configs/schaefer200_fsaverage5_vertex_index.npz` | CBIG tag v0.14.3, Schaefer2018 200-parcel 7-network fsaverage5 `.annot` (as stated in `docs/exploration_report.md`) | `224b72b6b5bb764ba0727e898a1ac49956f6f43f15ed7125498908d26ceb4c58` | MIT (derived) |
| `configs/schaefer200_geometry.npz` | built by `scripts/make_schaefer200_geometry.py` (centroids, fsaverage5 sphere centroids; its `sa_axis` field is a Yeo-7 rank placeholder used only by the synthetic benchmark) | `88b762f15ee73e7a7433ee55904261e460a758454f1e90fd4f558dc0426f476d` | MIT (derived) |

Schaefer 2018 volumetric atlas images (nilearn 0.14.1 `fetch_atlas_schaefer_2018(n_rois=N, yeo_networks=7)`, CBIG distribution; *not redistributed*, fetched by nilearn). sha256 as recorded in `scfc/data/atlas_build_report.json`:

| N | 2 mm image | sha256 | 1 mm image | sha256 |
|---|---|---|---|---|
| 100 | `Schaefer2018_100Parcels_7Networks_order_FSLMNI152_2mm.nii.gz` | `101cb2e643531826e5d52d35751f3cf7134c394b08b8ce0affa259a224350f67` | `Schaefer2018_100Parcels_7Networks_order_FSLMNI152_1mm.nii.gz` | `23d54226fc7fe5a1b20844a1c8f8d8e23b59888f6442d7590eb983dd8e682e9a` |
| 200 | `Schaefer2018_200Parcels_7Networks_order_FSLMNI152_2mm.nii.gz` | `474accdd951ecf80624cd445a1cb07a3caf93bb581bf55588da6f6e63189f2e7` | `Schaefer2018_200Parcels_7Networks_order_FSLMNI152_1mm.nii.gz` | `a47808f907f175f2e83f2c941bc68a766a8991b238e98457e9d27a8760ea21ec` |
| 400 | `Schaefer2018_400Parcels_7Networks_order_FSLMNI152_2mm.nii.gz` | `359da271b5d569ae76112693ef4f303cb744c5e060306ca45eca40bddacc85ac` | `Schaefer2018_400Parcels_7Networks_order_FSLMNI152_1mm.nii.gz` | `abb8032840af30603995fd59634fd6bcd816088870de9061bbf90ad42c408d4d` |

Package tables derived from these sources (verified on every load against `scfc/data/atlas_checksums.json`):

| file | sha256 |
|---|---|
| `scfc/data/schaefer100_nodes.csv` | `d4d4910999beca0a9fcb3b017b65e61990e5b172645513debfa773f34d31a0ae` |
| `scfc/data/schaefer100_17to7.csv` | `4b48a07b35d7834e67026a00d2a46565704360b430d8aeb9542b2567558202f9` |
| `scfc/data/schaefer200_nodes.csv` | `6c0659b66ee7d5322fc4256466b71a2ba779dac710fd0872143f4e77599b235d` |
| `scfc/data/schaefer200_17to7.csv` | `c41cf6fbea93bd184b31a2625debe0b925f5202a54272522dad26491eb640137` |
| `scfc/data/schaefer400_nodes.csv` | `b97156e4b4fe7eb47924a415f982b9b14046442c93ebfddf7087f53de7ac143b` |
| `scfc/data/schaefer400_17to7.csv` | `c1899b45342c68a44a576f56070c6fc915f0fe66a11d856fd27a12d47b3ab6a6` |
| `scfc/data/mica_schaefer100_layout.csv` | `2b758b9ab437eab93dad07a6d23f273703b819ada76cdae931aa5bc7c1ca2f30` |
| `scfc/data/mica_schaefer200_layout.csv` | `2a74b11597b5ae53e79c4fd8d378c6c858427e38877d1ee7fb422ba5a2ef6044` |
| `scfc/data/mica_schaefer400_layout.csv` | `88477bf2cc2e523a363d779706f3bfadacae72e942a50e8db6dc45a13824c84c` |

## 3. Sensorimotor–association axis (not redistributed)

- Source: Sydnor et al. 2021, Neuron 109:2820, doi:10.1016/j.neuron.2021.06.016; repository `github.com/PennLINC/S-A_ArchetypalAxis`, commit `edaad95a9c2eb3b5c44567907b8d4343d357651d`, file `FSLRVertex/SensorimotorAssociation_Axis_parcellated/SensorimotorAssociation.Axis.Schaefer200.17Networks.pscalar.nii`.
- Source sha256: `571fefdad412be36718c18145aee1c88be6be2058d0775bf2bec72ba5452d40d` (checked by `scripts/fetch_sa_axis.py`).
- Regenerated table `configs/schaefer200_sa_axis.csv` (canonical 7-network order): sha256 `2dcccc4db9bc03048984518838fda09e5b47723158422b14f57e32a2efbb0ff4`, as pinned in `configs/empirical_*.yaml`. During release preparation the table was regenerated from the source in the locked environment (nibabel 5.4.2, pandas 3.0.6) and was byte-identical to this hash.
- The source repository declares no licence (GitHub API: licence = none), so the values are not redistributed; `make sa-axis` regenerates them.

## 4. Software

- Environment: `locks/conda-linux-64.lock.txt` (explicit, linux-64), `locks/requirements-pip.txt` (pip-only, `--no-deps`), `locks/pip-freeze.txt` (record). Key versions: python 3.11.17, numpy 2.4.6, scipy 1.17.1, pandas 3.0.6, nibabel 5.4.2, nilearn 0.14.1, numba 0.68.0, brainsmash 0.11.0, netneurotools 0.3.0.
- lock sha256: conda `e041be3b652bb1d59626afbc224f37a7391d53422efce305eaf350b25e1e2da7`, pip `477ac0c3f8b6a015eb780388000c2a8f209affc596328cd9e0442c051ba385b2`.

## 5. Exploration / confirmatory split

- Manifest `scfc/data/split_manifest.json`, sha256 `a66ec6b548bd3647e637ad5818212a3103e505e65a7793a86daec5cda01f85e3`, created `2026-10-20T21:53:23+00:00` (before any data beyond the verification files were downloaded), salt `scfc-split-v1`.
- Rule (verbatim from the manifest): For each dataset, exploration set = subjects already opened during dataset verification (mica-mics: HC001, HC002; domhof-ebrains: 000) plus the remaining subjects with the lowest sha256(f'{dataset}:{subject}:scfc-split-v1') hex digest (lexicographic on the lowercase hex string, equivalent to numeric order) until the set has 10 subjects; every other subject is confirmatory. Hash strings use dataset keys 'mica-mics' / 'domhof-ebrains', MICA subject IDs without the 'sub-' prefix (e.g. 'HC001') and Domhof zero-padded IDs (e.g. '000'). Confirmatory subjects may be loaded only when environment variable SCFC_CONFIRMATORY_UNLOCK is set to a non-empty preregistration identifier.
- `mica-mics`: 50 subjects; seeds HC001, HC002; exploration = HC001, HC002, HC006, HC007, HC012, HC024, HC026, HC036, HC038, HC047; confirmatory = 40 subjects.
- `domhof-ebrains`: 200 subjects; seeds 000; exploration = 000, 052, 057, 059, 062, 104, 124, 132, 154, 187; confirmatory = 190 subjects.
- `load_manifest()` re-applies the rule to the stored subject lists and raises on mismatch; `check_access()` raises `FirewallError` for confirmatory subjects unless `SCFC_CONFIRMATORY_UNLOCK` is non-empty.

## 6. Firewall incident (disclosed)

Logged 2026-10-21T13:41:15Z (`docs/decisions/2026-10-21_firewall_incident_domhof001.md`). The exploration data bundle unintentionally contained the Schaefer-200 files of Domhof subject 001, which is confirmatory; they were not in `exploration_sha256.csv` or the download provenance log, most likely due to a packaging error during HTTP-range zip extraction. No loader read them (the loaders raise `FirewallError`; no provenance entry exists) and all workspace copies were deleted unread. Subject 001 stays in the confirmatory set. The bundle artifact itself still contains the files and must not be shared; rebuild it without 001 if it is ever needed. The incident is disclosed in the analysis plan (§0.7) and the manuscript.

## 7. Quality-control rule (qc-rule-v1, fixed before exploration group results)

Implemented in `scripts/qc_empirical.py`; rationale in `docs/qc_report.md`; copied in the analysis plan §2.

- Exclude if any holds: R1 integrity (loader raises, non-finite SC/FC, size mismatch); R2 (MICA) max|FC − corrcoef(ts)| > 1e-4; R3 degenerate FC (zero time-series variance or all-zero FC row); R4 (MICA) mean eddy restricted relative movement RMS > 1.0 mm; R5 (MICA) eddy outlier-slice fraction > 0.10; R6 (MICA) T < 0.8 × modal T.
- Flag for sensitivity only (robust z beyond ±3.5): F1 SC density; F2 total strength; F3 Domhof between-day FC similarity (mean of r(REST1-LR, REST2-LR) and r(REST1-RL, REST2-RL)); F4 MICA DWI motion.
- Neither release contains fMRI motion confounds; no fMRI motion criterion is possible. Missing files mean exclusion; no imputation.
- Open item: `scripts/run_empirical.py` does not read `qc_exclusion.csv`; `reproduce.sh confirmatory` refuses until the exclusions are wired in (see `docs/REPRODUCE.md`).

## 8. Files from upstream releases that are redistributed as test fixtures

| file | sha256 | licence |
|---|---|---|
| `tests/fixtures/domhof/100-Schaefer17Networks/1StructuralConnectivity/000/Counts.csv` | `f2197d5803283ca46d97f1af92ffd7dafdc8f6e6afb59b0dc7e313238efd215c` | CC BY 4.0 + HCP Open Access DUT (Domhof 000) |
| `tests/fixtures/domhof/100-Schaefer17Networks/1StructuralConnectivity/000/Lengths.csv` | `ad178455e911477465d27f29c2b7e05d03372160cc28e47d0270ade0b028e769` | CC BY 4.0 + HCP Open Access DUT (Domhof 000) |
| `tests/fixtures/domhof/100-Schaefer17Networks/2FunctionalConnectivity/000/EmpCorrFC_concatenated.csv` | `53e7a214c7ad0c673cf7c94b009aeed0476cdf45e304fe80324010f44af807a0` | CC BY 4.0 + HCP Open Access DUT (Domhof 000) |
| `tests/fixtures/mica/sub-HC001/ses-01/anat/geo_dist/sub-HC001_ses-01_space-fsnative_atlas-schaefer100_desc-gd.txt` | `367a3ba0fa4037e2175c307d9f652f60e4f3b436df00d6ce11fa978d786d89c9` | CC0 1.0 (MICA-MICs HC001) |
| `tests/fixtures/mica/sub-HC001/ses-01/dwi/sub-HC001_ses-01_space-dwinative_atlas-schaefer100_desc-edgeLength.txt` | `d3dd48d5132fb24c0df55879199d2ba76d5217be36192d49dee2a9148092c077` | CC0 1.0 (MICA-MICs HC001) |
| `tests/fixtures/mica/sub-HC001/ses-01/dwi/sub-HC001_ses-01_space-dwinative_atlas-schaefer100_desc-sc.txt` | `8dafbce2d6f496ba2f075da5c16b1332e63c077b58b2c8532c75ae2561deaf77` | CC0 1.0 (MICA-MICs HC001) |
| `tests/fixtures/mica/sub-HC001/ses-01/func/sub-HC001_ses-01_space-fsnative_atlas-schaefer100_desc-fc.txt` | `53a06bb5072960616ca2ea4bdd718bb92bc28df273946665b2c92af737c6356f` | CC0 1.0 (MICA-MICs HC001) |
| `tests/fixtures/mica/sub-HC001/ses-01/func/sub-HC001_ses-01_space-fsnative_atlas-schaefer100_desc-timeseries.txt` | `dda3b78babc5e7bfa8d939ea86559a9509fce86e6b4fbd99e30ee76378f87427` | CC0 1.0 (MICA-MICs HC001) |

The Domhof fixture is a set of HCP-derived matrices. The HCP Open Access Data Use Terms govern redistribution of HCP
data; whether shipping these three matrices in a public repository is permitted has not been assessed (see
`release_checklist.md`). Replacing them with synthetic matrices of the same format would remove the question.

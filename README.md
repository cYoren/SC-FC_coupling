# scfc — calibrating regional structure–function coupling estimators against spatial geometry

[![tests](https://github.com/cYoren/SC-FC_coupling/actions/workflows/ci.yml/badge.svg)](https://github.com/cYoren/SC-FC_coupling/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
<!-- TODO: add the Zenodo DOI badge after the v1.0.0 release is archived:
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.TODO.svg)](https://doi.org/10.5281/zenodo.TODO) -->

`scfc` is the code for the preprint *Calibrating regional structure–function coupling estimators against
spatial geometry: a ground-truth benchmark and two-dataset test* (Marcelino, 2026; TODO: bioRxiv DOI).

Structural connectivity (SC) and functional connectivity (FC) both decline with the distance between brain
regions. A per-region correlation between SC and FC profiles ("regional SFC") can therefore be large when FC
does not depend on SC at all. This package does two things:

1. **Calibration benchmark (synthetic).** It generates SC/FC pairs on real Schaefer-200 parcel centroids in
   which a single parameter `g` sets the SC→FC dependence (`g = 0`: none). It then measures the type-I error,
   power and spurious map-level association with a sensorimotor–association (S-A) axis of regional SFC
   estimators under parametric, permutation, rewiring and spatial nulls, and applies a certification rule
   that was fixed before results were seen (`docs/decisions/`).
2. **Empirical test (two datasets).** Using the estimator certified by the benchmark, it tests one
   pre-specified, two-sided hypothesis: that the group regional-SFC map is associated with the S-A axis after
   geometry residualisation. The test is run in MICA-MICs (primary) and in the Domhof et al. HCP-derived
   EBRAINS release (replication). It is a conjunction of a spin test, BrainSMASH surrogates and an SC
   weight-permutation negative control (`docs/analysis_plan_v1_DRAFT.md`).

## Status

- **v1.0.0** accompanies the preprint. **Results are reported in the paper, not in this README.**
- Scope of this release: estimators, nulls, simulators, benchmark harness, firewall-checked data loaders,
  empirical pipeline, decision script, environment lock and tests.
- Results produced by the pre-release v0.1 code are invalid and must not be cited (see [Legacy v0.1](#legacy-v01)).

## Install

Linux x86-64. The environment is pinned by an explicit conda lock plus a pip-only list.

```bash
git clone https://github.com/cYoren/SC-FC_coupling.git
cd SC-FC_coupling
make env            # = conda create -n scfc --file locks/conda-linux-64.lock.txt
                    #   + pip install --no-deps -r locks/requirements-pip.txt + pip install --no-deps -e .
conda activate scfc
```

`locks/pip-freeze.txt` records the full environment the tests were run in. On other platforms,
`pip install -e ".[test]"` resolves unpinned versions; this is not the tested configuration.

## Quick start

```bash
make test               # full test suite (no network, no data needed)
make benchmark-smoke    # harness check: 26 cells x 3 replicates of the synthetic benchmark (not evidence)
make fetch-exploration ACCEPT_HCP_TERMS=yes   # 10 + 10 exploration subjects (see Data access)
make sa-axis            # regenerate the S-A axis (see below)
make exploration        # exploratory run on the exploration split; outputs are labelled EXPLORATORY
```

Every target, its inputs, outputs and measured runtimes are listed in [docs/REPRODUCE.md](docs/REPRODUCE.md).
`./reproduce.sh <target>` runs the same steps without `make`.

## Exploration / confirmatory firewall

Subjects were split by a deterministic hash rule into an exploration set (10 per dataset) and a confirmatory
set (40 MICA-MICs, 190 Domhof). The split manifest was written before any data were downloaded
(`scfc/data/split_manifest.json`; rule text and hashes in `docs/DATA_PROVENANCE.md`).

- Every loader and downloader in `scfc.io` calls `scfc.io.split.check_access` before any file or network
  I/O. A confirmatory subject raises `FirewallError` unless the environment variable
  `SCFC_CONFIRMATORY_UNLOCK` is set to the identifier of the frozen analysis plan.
- `scripts/fetch_confirmatory.py` additionally refuses unless the frozen plan exists and is not marked DRAFT,
  and the confirmatory config no longer carries the primary-estimator placeholder.
- Every load and download appends a line with sha256 hashes to a provenance log (`SCFC_PROVENANCE_LOG`).
- Do **not** set `SCFC_CONFIRMATORY_UNLOCK` for tests, the benchmark or exploration runs.
- Firewall incident, disclosed: confirmatory Domhof subject 001 was found inside an exploration data
  bundle. It was never loaded and was deleted unread. It remains confirmatory
  (`docs/decisions/2026-10-21_firewall_incident_domhof001.md`).

## Data access

No subject data are distributed with this repository, except the small test fixtures listed below. Each user
downloads the data from the original providers and accepts their terms.

| dataset | role | source | licence / terms |
|---|---|---|---|
| MICA-MICs (Royer et al. 2022), micapipe v0.1.1 derivatives, `micapipe_MICs_v1.1.zip` | primary | OSF project j532r, doi:[10.17605/OSF.IO/J532R](https://doi.org/10.17605/OSF.IO/J532R) | CC0 1.0 |
| Domhof et al., *Parcellation-based structural and resting-state functional brain connectomes of a healthy cohort*, v1.1 | replication | EBRAINS, doi:[10.25493/NVS8-XS5](https://doi.org/10.25493/NVS8-XS5) (v1.2: doi:[10.25493/3PMM-FPW](https://doi.org/10.25493/3PMM-FPW)) | CC BY 4.0 **and** the HCP WU-Minn Open Access Data Use Terms |

**HCP terms.** The Domhof release is derived from the Human Connectome Project. Every user must accept the
[HCP WU-Minn Open Access Data Use Terms](https://www.humanconnectome.org/study/hcp-young-adult/document/wu-minn-hcp-consortium-open-access-data-use-terms)
before downloading it. The downloader refuses to run unless this is asserted explicitly
(`accept_hcp_terms=True` in Python, `--accept-hcp-terms` / `ACCEPT_HCP_TERMS=yes` on the command line). The
assertion is written to the provenance log.

Downloads use HTTP range requests to extract single members of the release zips; the full archives are not
downloaded. Layout, node order and verification checks are documented in `docs/README_data.md`; every
external input with version and checksum is listed in [docs/DATA_PROVENANCE.md](docs/DATA_PROVENANCE.md).

## The S-A axis is regenerated, not redistributed

The S-A axis (Sydnor et al. 2021, doi:10.1016/j.neuron.2021.06.016) is read from the authors' repository
`PennLINC/S-A_ArchetypalAxis` at commit `edaad95a9c2eb3b5c44567907b8d4343d357651d`. That repository declares no
licence, so its values are not redistributed here. Regenerate them with

```bash
make sa-axis    # scripts/fetch_sa_axis.py -> data/derived/schaefer200_sa_axis.csv -> configs/schaefer200_sa_axis.csv
```

The script checks the source file's sha256 (`571fefda…`), maps the 17-network parcels to the canonical
7-network order and writes the table. The target then checks the output against the sha256 recorded in the
configs (`2dcccc4d…`).

## Repository layout

| path | content |
|---|---|
| `scfc/` | package: `estimators`, `nulls`, `simulate`, `benchmark`, `empirical`, `geometry`, `atlas`, `io/` (loaders, firewall), `provenance` |
| `scfc/data/` | node tables, 17→7 mapping, MICA layout tables, split manifest (all sha256-checked on load) |
| `configs/` | benchmark, smoke, exploration and confirmatory configs; Schaefer-200 geometry |
| `scripts/` | empirical pipeline, QC, sensitivity, decision rule, data fetchers; `scripts/figures/` |
| `docs/` | analysis plan, decisions, data/methods reports, provenance, reproduction guide |
| `evidence/` | upstream files that document node order (micapipe v0.1.1, CBIG LUTs, Domhof processing notes) |
| `tests/` | unit and known-answer tests; small real-data fixtures (see Licence) |
| `locks/` | conda explicit lock, pip-only requirements, full pip freeze |
| `legacy/` | v0.1 modules, kept for the record and not imported |

## Legacy v0.1

Version 0.1.0 (commit `6482d64`) shipped a cross-parcellation demo whose numbers were **invalid**: its SC came
from one set of people (OpenNeuro ds000114 DWI) and its FC from different people (ADHD-200 resting-state fMRI),
so no coupling between a person's structure and function was ever measured. In addition, its FC edge-shuffle
null cannot reject a geometry-only system. A geometry-only negative control reproduced a v0.1-like headline
correlation with SC and FC generated independently from distance alone. The v0.1 modules are kept in `legacy/`
for transparency; none of their outputs should be used.

## Citation

Cite the preprint and this software. Metadata are in [CITATION.cff](CITATION.cff) (GitHub's "Cite this
repository" button) and `.zenodo.json`.

> Marcelino, G. C. S. B. (2026). *scfc: calibration of regional structure–function coupling estimators against
> spatial geometry* (v1.0.0) [Software]. Zenodo. TODO: software DOI

Please also cite the datasets (Royer et al. 2022; Domhof et al. 2021 and the EBRAINS release), the S-A axis
(Sydnor et al. 2021), the Schaefer atlas (Schaefer et al. 2018), micapipe (Cruces et al. 2022) and BrainSMASH
(Burt et al. 2020). HCP data: see the acknowledgement wording required by the HCP terms.

## Licence

Code: MIT (see [LICENSE](LICENSE)). Files that are not the author's work keep their own licences:

- `evidence/micapipe_v0.1.1/`: copied from micapipe v0.1.1, GPL-3.0 (redistributed unmodified as evidence of node order).
- `evidence/cbig/`, Schaefer-derived tables in `scfc/data/` and `configs/`: derived from CBIG (MIT).
- `tests/fixtures/mica/`: one MICA-MICs subject (HC001, Schaefer-100), CC0.
- `tests/fixtures/domhof/`: one Domhof subject (000, Schaefer-100), CC BY 4.0 + HCP Open Access Data Use Terms.
- `evidence/domhof_s200_*`: processing notes from the Domhof release, CC BY 4.0.

## Use of AI assistance

Analysis code, literature retrieval and drafting were assisted by an AI research assistant under the author's
direction. All analyses, references and text were checked by the author, who takes full responsibility for the
content.

## Contact

Gustavo Cesar Sola Barreto Marcelino, independent researcher, São Paulo, Brazil.
ORCID [0009-0000-8283-1737](https://orcid.org/0009-0000-8283-1737) · gustavo.marcelino@proton.me.
Issues: <https://github.com/cYoren/SC-FC_coupling/issues>.

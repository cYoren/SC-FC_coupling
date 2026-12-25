> Status: current for v1.0.0. Last verified: 2026-12-25 (classification only, analysis not rerun). Owner: this file (targets, inputs, outputs, measured runtimes). Runtimes and counts are dated measurements from the named reports, not guarantees; update here in the same PR as any target change.

# Reproducing scfc v1.0.0

Every step is a `make` target that calls `./reproduce.sh <target>`. Run from the repository root inside the
`scfc` environment. Runtimes below are **measured** unless marked *estimate*; they come from the reports named in
the last column and were taken on a 12-core Linux workstation that was often shared with other jobs.

| target | what it does | needs | outputs | runtime | source |
|---|---|---|---|---|---|
| `env` | `conda create -n scfc --file locks/conda-linux-64.lock.txt`; `pip install --no-deps -r locks/requirements-pip.txt`; `pip install --no-deps -e .` | conda, network | conda env `scfc` | not timed | — |
| `test` | `python -m pytest -q` (refuses if the unlock is set) | env | — | 144 passed in 113 s with the exploration data present (`SCFC_MICA_ROOT`/`SCFC_DOMHOF_ROOT`); without them 138 passed, 6 skipped in 83 s; `OMP_NUM_THREADS=1` (release preparation, 2026-10-21) | this document |
| `benchmark-smoke` | `python -m scfc.benchmark configs/smoke.yaml` (26 cells × 3 replicates; harness check, not evidence) | env | `smoke_out/` | 187 s wall at 11 workers | `docs/methods_layer_report.md` §6 |
| `benchmark-v1` | `python -m scfc.benchmark configs/benchmark_v1.yaml` (decides the primary estimator; resumable) | env | `benchmark_v1_out/` (`tidy.csv.gz`, `summary.csv`, `certification.csv`) | *estimate* 21–28 h on 11 cores (projected from the smoke run: 55–75 s per replicate × 76 cells × 200 replicates) | `docs/methods_layer_report.md` |
| `fetch-exploration` | `scripts/fetch_confirmatory.py --exploration --accept-hcp-terms` (10 + 10 subjects, 160 files) | `ACCEPT_HCP_TERMS=yes`, unlock **unset** | `data/mica-mics/`, `data/domhof-ebrains/`, `data/exploration_sha256.csv`, provenance JSONL | not timed (single-member HTTP range reads) | — |
| `sa-axis` | `scripts/fetch_sa_axis.py`, copy to `configs/schaefer200_sa_axis.csv`, check sha256 against both empirical configs | network (raw.githubusercontent.com) | `data/derived/`, `configs/schaefer200_sa_axis.csv` | seconds | release preparation |
| `exploration` | QC → `run_empirical.py configs/empirical_exploration.yaml` → sensitivity → `decide_primary.py` | exploration data, S-A axis | `exploration_results/` (every row labelled EXPLORATORY) | spatial nulls 4 min 08 s (one-off, cached); subject maps ≈ 2 s per dataset; negative controls (4 nulls × 2 datasets × K = 200) 25 min 08 s wall at 3 workers | `docs/exploration_report.md` §7 |
| `fetch-confirmatory` | `scripts/fetch_confirmatory.py --accept-hcp-terms` (40 + 190 subjects, 1690 files; resumable) | frozen plan, unlock set, `ACCEPT_HCP_TERMS=yes` | `data/…`, `data/confirmatory_sha256.csv`, `data/provenance_confirmatory_downloads.jsonl` | not timed | — |
| `confirmatory` | QC → `run_empirical.py configs/empirical_confirmatory.yaml` (K = 1000) → sensitivity → `run_empirical.py configs/empirical_confirmatory_secondary.yaml` (K = 200) | unlock, S-A axis | `confirmatory_results/` | *estimate* ≈ 49.7 worker-h for K = 1000 (weightperm, weightperm_strength, mismatch; the 71.9 worker-h figure in the exploration report included the dropped `rewire_binary` null); ≈ 5 h wall at the config's 10 workers if scaling is linear | `docs/exploration_report.md` §7 |
| `decide` | `decide_primary.py confirmatory_results --primary <config primary_estimator>` (conjunction, H2, H3, Holm) | confirmatory outputs | `decision.csv`, `decision.json` | seconds | — |
| `figures` | `benchmark_macros.py`, `make_all.py`, `fill_results.py`, `make_tables.py` | benchmark and confirmatory outputs (the cached `spatial_null_surrogates.npz`, or pass `--regenerate-surrogates` to `make_all.py`) | `manuscript/figures/`, `manuscript/tables/`, `manuscript/*_macros.tex` | minutes | — |
| `manuscript` | `cd manuscript && tectonic main.tex` | tectonic, `manuscript/` | `manuscript/main.pdf` | — | — |
| `release-check` | validates `CITATION.cff` (cffconvert) and `.zenodo.json`; lists TODOs; fails if `.zenodo.json` has TODO identifiers or the S-A table is tracked by git | cffconvert | — | seconds | — |

Variables: `WORKERS=<n>` overrides the benchmark worker count; `PYTHON=` selects the interpreter;
`ENV_NAME=` the conda env name. Worker counts in the configs (11 for the benchmark, 3 for exploration, 10 for
confirmatory) are the values used or planned on the author's machine; lower them on smaller machines.

## What was run for v1.0.0 (preregistered analysis)

1. `make benchmark-v1` (configs `configs/v1/*.json`) → no (estimator, inference) pair certified → plan v1 re-specified
   (C1/C2 co-primary; gSFC descriptive) and frozen: `docs/analysis_plan_v1.md`, SHA-256 `5567e3d4…`,
   frozen-plan commit `d38a0b6`, tag `frozen-plan-v1` (registered on OSF under its pre-publication hash `c7dfa2f`; see `docs/COMMIT_MAP.md`).
2. Plan and both confirmatory configs registered on OSF: [osf.io/a5xjc](https://osf.io/a5xjc/),
   doi:10.17605/OSF.IO/A5XJC (registered 2026-10-23 17:38:06 UTC).
3. `export SCFC_CONFIRMATORY_UNLOCK=osf.io/a5xjc`; `make fetch-confirmatory ACCEPT_HCP_TERMS=yes` (first file
   requested 2026-10-23 17:49:13 UTC; 1690/1690 files sha256-verified, manifest in
   `confirmatory_results/inputs/confirmatory_sha256.csv`); `make confirmatory`; `make decide`.
   The primary run took 66 min and the secondary 36 min (6 workers, one BLAS thread per worker, 12-core laptop).
4. `make figures`; `make manuscript`.

`scripts/fetch_confirmatory.py` refuses a real run unless the unlock is set, `docs/analysis_plan_v1.md`
exists and is not marked DRAFT, and the confirmatory config has no primary-estimator placeholder. Domhof files
are fetched only with `--accept-hcp-terms`. `--dry-run` lists all files offline. Without the unlock it does not
open (or hash) any confirmatory file.

**Threads.** OpenBLAS in the locked environment ignores `OMP_NUM_THREADS`; `reproduce.sh` therefore pins
`OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS` and `NUMBA_NUM_THREADS` to 1. Without this, 6 workers oversubscribed
12 cores and the negative control ran about 10 times slower.

## Known limitations of this release

- `configs/benchmark_v1.yaml` still carries `CALIBRATE` placeholders; the certifying run used the resolved
  configurations in `configs/v1/*.json` (their sha256 are listed in `manuscript/benchmark_macros.tex`). Their
  `output_dir`/`path` fields were written on the author's machine and are shown as `<repo>/…`.

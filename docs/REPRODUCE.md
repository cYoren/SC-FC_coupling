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
| `confirmatory` | QC → `run_empirical.py configs/empirical_confirmatory.yaml` → sensitivity | unlock, certified primary estimator in the config, QC exclusions wired in (see below) | `confirmatory_results/` | *estimate* ≈ 49.7 worker-h for K = 1000 (weightperm, weightperm_strength, mismatch; the 71.9 worker-h figure in the exploration report included the dropped `rewire_binary` null); ≈ 5 h wall at the config's 10 workers if scaling is linear | `docs/exploration_report.md` §7 |
| `decide` | `decide_primary.py confirmatory_results --primary <config primary_estimator>` (conjunction, H2, H3, Holm) | confirmatory outputs | `decision.csv`, `decision.json` | seconds | — |
| `figures` | `scripts/figures/make_all.py` (maintained with the manuscript) | outputs | figure files | — | — |
| `manuscript` | `cd manuscript && tectonic main.tex` | tectonic, `manuscript/` | `manuscript/main.pdf` | — | — |
| `release-check` | validates `CITATION.cff` (cffconvert) and `.zenodo.json`; lists TODOs; fails if `.zenodo.json` has TODO identifiers or the S-A table is tracked by git | cffconvert | — | seconds | — |

Variables: `WORKERS=<n>` overrides the benchmark worker count; `PYTHON=` selects the interpreter;
`ENV_NAME=` the conda env name. Worker counts in the configs (11 for the benchmark, 3 for exploration, 10 for
confirmatory) are the values used or planned on the author's machine; lower them on smaller machines.

## Order of operations for the preregistered analysis

1. `make test`, `make benchmark-v1` → certification table → primary estimator.
2. Fill the primary estimator into `docs/analysis_plan_v1_DRAFT.md` §4 and `configs/empirical_confirmatory.yaml`; save the plan as
   `docs/analysis_plan_v1.md` without the DRAFT status line; commit; record the plan's and the config's sha256;
   (optionally) register the plan on OSF. The identifier of the frozen plan is the unlock value.
3. `export SCFC_CONFIRMATORY_UNLOCK=<identifier>`; `make fetch-confirmatory ACCEPT_HCP_TERMS=yes`;
   `make confirmatory`; `make decide`. Unset the variable afterwards.
4. `make figures`, `make manuscript`.

`scripts/fetch_confirmatory.py` refuses a real run unless the unlock is set, `docs/analysis_plan_v1.md`
exists and is not marked DRAFT, and the confirmatory config has no primary-estimator placeholder. Domhof files
are fetched only with `--accept-hcp-terms`. `--dry-run` lists all files offline. Without the unlock it does not
open (or hash) any confirmatory file.

## Open items (must be resolved before step 3)

- **QC exclusions are not applied by the pipeline.** `scripts/run_empirical.py` resolves subjects from the
  manifest and does not read `qc_exclusion.csv`, so qc-rule-v1 (plan §2) would not reach the confirmatory run.
  `reproduce.sh confirmatory` therefore refuses until `run_empirical.py` applies the exclusions.
- **Benchmark-v1 config.** `configs/benchmark_v1.yaml` still carries `CALIBRATE` placeholders and the header
  "DO NOT RUN before generators are calibrated". The calibrated configuration used for the certifying run must
  be committed (with its sha256) so that `make benchmark-v1` reproduces it.
- **MICA eddy member names.** The four eddy paths in `scripts/fetch_confirmatory.py` follow the layout that
  `scripts/qc_empirical.py` reads. They were not re-checked against the OSF zip listing during release
  preparation; a wrong name fails loudly (`KeyError`) before anything is written.

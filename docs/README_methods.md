> Status: historical v0.2 METHODS-track summary. Last verified: 2026-12-25 (classification only, analysis not rerun). Owner: code in `scfc/` and `docs/REPRODUCE.md` for current commands. Module contents and counts are as of v0.2; the benchmark has since run, see `results/benchmark_v1/benchmark_v1_report.md`.

# scfc v0.2 — METHODS track (estimators, nulls, simulate, benchmark)

Synthetic-data methods layer for calibrating regional structure–function coupling (SFC) estimators against
spatial geometry.  DATA-track modules (`scfc/io`, `atlas.py`, `geometry.py`, `provenance.py`) are delivered
separately and merge into the same `scfc/` package (interface checked: see methods_layer_report.md §8).

| module | content |
|---|---|
| `scfc/estimators.py` | 10 regional + 9 global estimators (contract signatures), natural-spline geometry design, zero rules, VR features |
| `scfc/nulls.py` | degree/length-preserving rewiring (targeted MH swaps, ≥32 bins, length-rank weights), FC edge shuffle, spin (Váša/Hungarian), BrainSMASH, Moran |
| `scfc/simulate.py` | G1 (EDR + OU), G2 (matching-index growth + rate/HRF or communicability FC), G3 (empirical-surrogate interfaces), corruption, calibration |
| `scfc/benchmark.py` | scenario registry S1–S11, estimator × inference grid, tidy output, MC-SE summary, certification rule, resumable runner |
| `configs/benchmark_v1.yaml` | v1 specification (do not run before calibration on exploration data) |
| `configs/smoke.yaml` | harness smoke run |
| `configs/schaefer200_geometry.npz` | Schaefer-200 volumetric centroids + fsaverage5 sphere centroids (geometry only) |
| `scripts/` | geometry builder, rewiring-bin validation, gSFC df/zero sensitivity |
| `locks/` | conda explicit lock (linux-64, md5) + pip-only requirements + full pip freeze |

Environment: `conda create -n scfc --file locks/conda-linux-64.lock.txt && pip install --no-deps -r locks/requirements-pip.txt && pip install --no-deps -e .`
Tests: `python -m pytest` (≈2–3 min).  Benchmark: `python -m scfc.benchmark configs/smoke.yaml`.
All stochastic functions take an explicit `numpy.random.Generator`; no global seeds.

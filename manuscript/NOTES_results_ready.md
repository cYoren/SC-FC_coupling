# Notes for the lead — results-ready pass (2026-10-21)

## Not verified / needs input before freezing
1. **max-T bug fix (benchmark track).** No record of it exists in this repo snapshot (b16c2be) or in this track's
   archive; `scfc/benchmark.py::_maxT_p` here is the pre-fix code as far as can be told. Methods §Disclosures item 8
   uses `\PARAM{maxT-fix-description}`, `\PARAM{maxT-fix-commit}`, `\PARAM{maxT-fix-affected-outputs}`.
2. **Amended certification output.** This snapshot's `scfc.benchmark.certify` implements the ORIGINAL rule only
   (writes `certification.csv`). The Amendment-1 table is produced by the benchmark track; its file name and
   columns are assumed (`--cert-amended`, columns `estimator, inference[, calibration], admissible`). The
   benchmark-key parser was tested only against a 2-replicate smoke run (S2, S4; `configs/smoke.yaml`), with the
   original certification file standing in for the amended one.
3. **G3** is described as implemented but outside the certification cells (benchmark_v1.yaml lists G1, G2). Confirm.
4. **Calibrated generator parameters, g levels, replicate counts, P values** are `\PARAM{}` (params_TEMPLATE.tex).
5. **Centroid displacement** (median 3.67 mm, max 10.25 mm, r 0.997) is carried over from the scaffold; not recomputed.
6. **F1 synthetic panel** in the exploratory render uses `configs/benchmark_v1.yaml` as in this snapshot
   (UNCALIBRATED placeholder parameters, 10 reps x S2-G1/S2-G2); labelled in-figure. Rerun
   `make_synthetic_g0_maps.py` with the calibrated config.
7. **Holm1979** has no CrossRef record (10.2307/4615733 -> 404); metadata from OpenAlex, DOI omitted.
   Westfall & Young (1993, book) is not cited: no registry record could be verified.

## Plan/code wording mismatches found (fix in the plan text before freezing; Methods follows the CODE)
- Spatial-null p (spin, BrainSMASH): code (`SpatialNullTester`) uses two-sided |rho*| >= |rho|, not equal-tail.
  The scaffold Methods said equal-tail for spatial nulls; corrected. Weight-null p is equal-tail (decide_primary).
- H3: plan §6 says "exceeds the 95th percentile of its weight-permutation null"; decide_primary uses Holm-adjusted
  upper-tail p < 0.05 within {H2, H3}, which is stricter. Methods states the Holm version.
- H2 uses BrainSMASH rejections only (decide_primary); plan §6 says the same — consistent.
- Plan §0.5 "Raw estimators reject in >= 95.5% of null replicates" holds for BrainSMASH (raw Pearson/Spearman,
  partial r, VR R^2: 0.955-1.000) but not for the Váša spin test (raw Spearman MICA 0.890) nor for Hungarian spin
  (raw Pearson MICA 0.565). The disclosure table (tables/S_disclosure_exploration.tex) gives all three.
- The raw-vs-primary rho difference with bootstrap CI (plan §6 descriptive) is NOT computed by run_empirical.py;
  fill_results.py computes it from subject_maps.csv (paired BCa, 10,000 resamples, seed [20261021, ds, 'boot_diff']).
  Consider moving it into run_empirical.py before freezing so that it is part of the frozen pipeline.
- Exploration run manifests record git commit 493ba74 (run started before commit 9a966eb).

## Draft-only cosmetic
- Long red placeholder keys cause a few overfull lines (<= 21 pt) that disappear once values are filled.

# Benchmark v1 — estimator certification report (SYNTHETIC benchmark; exploration-only calibration)

All benchmark numbers below come from **synthetic** data. The generators were calibrated to the exploration subjects only: 10 MICA-MICs and 10 Domhof subjects at Schaefer-200. No confirmatory subject was loaded, and SCFC_CONFIRMATORY_UNLOCK was never set. Wording rule: effects produced by geometry are described as geometric, not biological.

## 1. Outcome (pre-specified rules applied exactly as coded)

**No (estimator, inference) pair is admissible, under either rule, in either calibration.**
- Original v0.2 rule (`benchmark.certify`): admissible pairs = 0.
- Amendment 1 (`benchmark.certify_amended`): admissible pairs = 0.
- **Primary estimator: none.** The pre-specified selection rule therefore returns no primary estimator; `primary_selection.json` records "no admissible pair" for all four (calibration × rule) combinations.

Where the failures come from:
- Every pair with full null-cell coverage that passes node-level type-I in most cells fails in the **S1 'geometry-only' cells**. These pairs are gSFC under parametric, edge-shuffle and weight-permutation inference, and partial r | D, raw r and VR ΔR² under weight permutation.
- For gSFC, every Amendment-1 failure lies in S1, apart from the pooled FWER, which S1 drives.
- For raw r and partial r | D under weight permutation, there are additional non-S1 failures. These are |mean ρ(map, S-A)| > 0.05 in further g = 0 cells (Domhof: S2, S3, S5, S10, S11, S7; MICA: S5, S7), pooled spin/smash S-A rates of 0.075–0.081, and an S8 node rate of 0.081 (raw Pearson, MICA).
- VR ΔR² under weight permutation also fails node-level in S8 (MICA, 0.075) and S6 density 0.10 (Domhof, 0.090).
- §6 diagnoses the S1 mechanism.
- A **post-hoc, non-certifying** sensitivity analysis excludes S1. In it, gSFC under parametric, edge-shuffle and weight-permutation inference meets every Amendment-1 criterion in both calibrations (§6). This is reported for the lead's decision. It does **not** change the pre-specified outcome.

Disclosure to the lead: **No** certification table or type-I summary from benchmark v1 had been computed before Amendment 1 arrived (09:53Z). Before that time I had looked at three things:
1. smoke-run structure (row counts, timings, frac_moved; no rejection rates), at about 09:15Z;
2. a 30-replicate kernel check of ρ(map, S-A) at g = 0 (raw −0.023, gSFC 0.034), at about 09:24Z;
3. one F1 replicate's node rejection fraction (raw 0.88, gSFC 0.07), at about 09:51Z.

Interim certification tables were computed after 09:53Z, while the run continued, to debug the analysis code. Neither rule was changed afterwards.

## 2. What was run (methods level)

**Code.** scfc v0.2 at commit 493ba74 plus the v1 patch (`scfc_v1_patch.diff`; tarball `scfc_repo_v1.tar.gz`). The patch contains:
- `scfc/nulls_wperm.py` (new): length-binned weight permutation, plain and strength-preserving.
- `scfc/calibrate_v1.py` (new): real Schaefer geometry with the Sydnor S-A axis, and the calibration functions.
- Backward-compatible generator options in `scfc/simulate.py`. Defaults reproduce v0.2 exactly; a test checks this.
- A numba Floyd–Warshall path length in `scfc/estimators.py`. It agrees with scipy Dijkstra to ≤ 7e-16 relative error.
- In `scfc/benchmark.py`:
  - the inference labels `wperm` and `wperm_str`;
  - the `real` geometry source;
  - a configurable S6 grid;
  - Amendment-1 certification (`certify_amended`);
  - the **max-T fix**;
  - tier controls `rep_start`, `null_scenarios` and `inference_skip_by_scenario`.
- `scripts/run_benchmark_v1.py` (prioritised resumable driver) and `scripts/analyse_benchmark_v1.py`.
- Tests: `tests/test_v1_extensions.py` (13 tests) and `tests/test_certification_amendment.py` (7 tests).
- Full suite: **133 passed** in env `scfc` (113 pre-existing + 20 new), run at the end of the run.

**Geometry.** Schaefer-200 volumetric 1 mm centroids and fsaverage5 sphere centroids, both from `configs/schaefer200_geometry.npz`. Euclidean distance and a hemisphere-pair indicator. The S-A target in every map-level test, every S4 map cell and S10 'sa' hubs is the **real Sydnor-2021 S-A axis**: ranks scaled to [0, 1], from artifact `schaefer200_sa_axis.csv`.

S7 uses N = 100 and N = 400:
- 1 mm centroids from the package node tables;
- S-A values transferred from the nearest Schaefer-200 centroid in the same hemisphere, then re-ranked (an approximation);
- sphere coordinates from the nearest fsaverage5 mid-thickness vertex of each parcel's fsaverage5 centroid.

**Calibration** (exploration subjects only; 10 MICA-MICs and 10 Domhof subjects; `calibration_params.json`; QC figure `calibration_qc`).
- **SC existence:** EDR top-M rule. Fitted to density, mean edge length, interhemispheric fraction and SD of log degree, using the existing `G1.calibrate` bisection. G2 uses matching-index growth (η, γ via `G2.calibrate`).
- **SC weights** (new `w_model='empirical'`), log w = f(D, h) + σ_str(z_i + z_j) + σ_w·q(u), where:
  - f is a piecewise-linear curve per hemisphere stratum, from Gaussian-kernel smoothing (3 mm bandwidth, 32 quantile knots) of subject-centred log w;
  - node fitness z has SD σ_str, estimated by least-squares additive node effects;
  - q is the empirical standardised residual quantile function.
- **Strength:** the strength distribution is matched by a post-hoc strength normalisation w_ij ← w_ij (s_i s_j)^-κ, with κ fitted by bisection to the SD of log strength. Without it the simulated SD of log strength is 0.73–1.07 against 0.47 in the data.
- **FC input correlation** (`fc_kernel='exp_floor'`): Σ = (1−γ)[(1−α−f)I + α e^{−D/λ}∘H + f] + γ·C_net.
  - C_net is a new SC-independent "network" component, the correlation of 5 smooth bilateral random fields (ℓ = 10 mm on |x|-mirrored coordinates), drawn afresh in every replicate.
  - (α, λ, f, c, γ) were fitted so that the exp-floor fit of the population FC reproduces the data's (a, λ, floor, c) and its structured residual variance (FC residual variance minus sampling noise).
- **FC sampling noise:** effective T was matched to the per-edge Fisher-z noise variance from split halves (MICA time series) or run pairs (Domhof). This gives T_eff ≈ 127 (MICA) and 303 (Domhof). The estimate includes non-stationarity, so the simulated noise is, if anything, too large.
  - G1 is OU with dt = 0.25 (lag-1 autocorrelation 0.78, near the MICA median).
  - G2 uses rate + HRF with 0.3 measurement noise.
- **T selection:** T was not taken from the calT_ratio routine's own final output (MICA G1 398, G2 551; Domhof G1 1157, G2 1812). Each single noise evaluation carries about ±15 % Monte-Carlo noise. Instead T = mean(T_k·v_k)/target over all evaluations (noise variance ∝ 1/T): 390, 585, 1102 and 1750. Relative to the calT_ratio output these differ by -2.0 %, +6.2 %, -4.8 % and -3.4 %. A post-hoc check with 6 independent pairs at the T values used gives simulated/target noise variance ratios of 1.047, 0.974, 1.055 and 1.079 (`calibration_T_check.csv`; also in `calibration_params.json`).
- **Effect size:** g_cal is the value of g at which the simulated mean gSFC equals the empirical exploration mean (§3).
- **S11:** MICA uses 10 mm FWHM centroid-space FC smoothing on top of the calibrated kernel. Domhof uses 0 mm (volumetric ICA-FIX pipeline). SC FP/FN parameters are the YAML values.

**Inference.**
- `parametric`: the estimator's own t/F test.
- `edge_shuffle`: P = 99.
- `wperm`: length-binned weight permutation. 32 equal-count length bins within each hemisphere-pair stratum, binary graph fixed, P = 99.
- `wperm_str`: as `wperm`, plus greedy within-group swaps reducing the strength error (20 swaps/edge), P = 99.
- `rewire`: degree- and length-preserving binary rewiring with length_rank weights (32 bins, hemisphere strata, targeted proposal, 100 attempts/edge), P = 99.
- Map level:
  - `map_fwer_any`: BH-any for parametric p; max-T for permutation nulls.
  - S-A association: spin (999 Váša rotations) and BrainSMASH (999 surrogates), both two-sided Spearman.
  - Equal-tail two-sided permutation p. With P = 99 its exact level is 4/100 = 0.04, not 0.05.

**Seeds.** default_rng([20261020, crc32(cell id), rep]). The same cell ids and seeds were used for both calibrations, so the calibrations share common random numbers. Spatial surrogates are seeded by node count.


## 3. Calibration (exploration data vs calibrated generators, g = 0, 8 draws per generator)

| statistic | mica_emp | domhof_emp | mica_G1 | mica_G2 | domhof_G1 | domhof_G2 |
|---|---|---|---|---|---|---|
| density | 0.951 | 0.82 | 0.951 | 0.951 | 0.82 | 0.82 |
| interhemi_frac | 0.486 | 0.444 | 0.486 | 0.484 | 0.443 | 0.422 |
| mean_edge_length | 79.916 | 77.182 | 79.833 | 79.627 | 77.023 | 76.376 |
| corr_lw_D | -0.577 | -0.54 | -0.577 | -0.582 | -0.526 | -0.537 |
| lw_sd | 2.563 | 2.192 | 2.338 | 2.367 | 2.015 | 2.078 |
| logdeg_sd | 0.068 | 0.158 | 0.065 | 0.239 | 0.152 | 0.047 |
| logstr_sd | 0.472 | 0.475 | 0.459 | 0.457 | 0.464 | 0.462 |
| deg_sa | 0.224 | 0.231 | -0.031 | -0.195 | -0.077 | -0.251 |
| str_sa | 0.097 | 0.041 | -0.036 | -0.029 | -0.073 | -0.066 |
| corr_fc_D | -0.311 | -0.211 | -0.378 | -0.38 | -0.216 | -0.219 |
| mean_fc | 0.427 | 0.257 | 0.466 | 0.429 | 0.255 | 0.261 |
| fc_a | 0.443 | 0.455 | 0.432 | 0.467 | 0.514 | 0.464 |
| fc_lam | 66.496 | 23.736 | 72.663 | 98.791 | 20.727 | 23.018 |
| fc_floor | 0.307 | 0.226 | 0.313 | 0.228 | 0.227 | 0.231 |
| fc_resid_var | 0.025 | 0.025 | 0.023 | 0.022 | 0.025 | 0.025 |
| mean_gsfc | 0.167 | 0.157 | -0.004 | -0.004 | 0.004 | 0.001 |
| mean_raw | 0.32 | 0.277 | 0.242 | 0.243 | 0.165 | 0.159 |


- lw = log SC weight on existing edges.
- fc_a, fc_lam, fc_floor, fc_resid_var: exp-floor fit of FC on distance.
- deg_sa, str_sa: Spearman correlation of degree / strength with the S-A axis.

Notes:
- The data's degree–S-A (0.22) and strength–S-A (0.10/0.04) associations are **not** reproduced by the base generators, which use iid hubs. S10 covers S-A-aligned hubs, with alignment 0.8.
- The empirical node-weight effects correlate 0.32–0.33 with the S-A axis and are reproducible across subjects (r = 0.77–0.79).
- G2 does not match the SD of log degree (0.24 vs 0.07 MICA; 0.05 vs 0.16 Domhof).

**Effect-size calibration (g_cal):**

| calibration | generator | g_cal | achieved | at_g_hi | target |
|---|---|---|---|---|---|
| mica | G1 | 0.95 | 0.107 | 0.107 | 0.167 |
| mica | G2 | 0.95 | 0.096 | 0.096 | 0.167 |
| domhof | G1 | 0.95 | 0.103 | 0.103 | 0.157 |
| domhof | G2 | 0.95 | 0.055 | 0.055 | 0.157 |


The empirical mean gSFC (MICA 0.167, Domhof 0.157) **exceeds what either generator produces at g = 0.95**. The power cell for the "empirically calibrated effect size" is therefore S4 at g = 0.95, a capped value. This is a declared deviation. It also means the generators' SC→FC mechanism cannot reproduce the magnitude of the empirical gSFC at this noise level.

## 4. How much each null changes the real exploration SC (`null_degeneracy_real_sc.csv`)

| quantity (mean over 10 exploration subjects, 3 draws each) | domhof | mica |
|---|---|---|
| density | 0.8201 | 0.9508 |
| n_edges | 16319.3 | 18920.4 |
| n_nonedges | 3580.7 | 979.6 |
| rewire_frac_edges_moved | 0.0546 | 0.0085 |
| rewire_swaps_accepted | 1006.7667 | 137.8 |
| rewire_frac_weights_changed | 0.7315 | 0.3463 |
| wperm_frac_weights_changed | 0.9566 | 0.9967 |
| wperm_corr_logw | 0.396 | 0.4164 |
| wperm_strength_spearman | -0.1512 | -0.1938 |
| wpermstr_frac_weights_changed | 0.9456 | 0.9956 |
| wpermstr_corr_logw | 0.5605 | 0.5764 |
| wpermstr_strength_spearman | 0.9997 | 0.9988 |
| wpermstr_strength_rel_rmse | 0.0245 | 0.0271 |
| min_group_size | 226.4 | 287.4 |
| rewire_corr_logw_shared | 0.5236 | 0.7826 |


- Binary degree- and length-preserving rewiring of the real SC is **nearly degenerate**. It moves 0.85 % (MICA) and 5.5 % (Domhof) of edges, with 138 / 1007 accepted swaps.
- Its length_rank weight re-assignment still changes many weights, through small length-rank shifts. The correlation of log w with the original on shared edges is 0.78 (MICA) and 0.52 (Domhof).
- The weight permutation changes 95.7–99.7 % of weights. The correlation of log w with the original is about 0.40, and strength order is destroyed (Spearman −0.15 to −0.19).
- The strength-preserving variant keeps strength order (Spearman ≥ 0.998) with relative strength RMSE 0.024–0.027.

The same quantities on the calibrated synthetic SC (S2 cells):

| null | metric | domhof S2_G1_g0.00 | domhof S2_G2_g0.00 | mica S2_G1_g0.00 | mica S2_G2_g0.00 |
|---|---|---|---|---|---|
| rewire | frac_moved | 0.0738 | 0.1046 | 0.0104 | 0.0162 |
| rewire | ks_length | 0.0011 | 0.0013 | 0.0004 | 0.0005 |
| wperm | frac_changed | 0.9961 | 0.9961 | 0.9966 | 0.9966 |
| wperm | strength_spearman | 0.2204 | 0.1392 | 0.1122 | 0.0918 |
| wperm_str | frac_changed | 0.9957 | 0.9956 | 0.9963 | 0.9962 |
| wperm_str | strength_rel_rmse | 0.1348 | 0.1557 | 0.1304 | 0.1222 |
| wperm_str | strength_spearman | 0.9797 | 0.9742 | 0.9823 | 0.9831 |


## 5. Weight-permutation null validated alongside binary rewiring (S1/S2 type-I, S4 g = 0.5 power)

Node-level rejection rate ± MC-SE, with the number of replicates in parentheses. Power for rewire and strength-preserving weight permutation used 30 replicates (VP tier; declared).

| calibration | estimator | inference | S1 G1 | S1 G2 | S2 G1 | S2 G2 | S4 G1 g=.5 | S4 G2 g=.5 |
|---|---|---|---|---|---|---|---|---|
| mica | raw Pearson | param. | 0.991 ± 0.001 (n=200) | 0.983 ± 0.001 (n=200) | 0.859 ± 0.004 (n=200) | 0.861 ± 0.004 (n=200) | 0.958 ± 0.002 (n=100) | 0.975 ± 0.002 (n=100) |
| mica | raw Pearson | edge shuffle | 0.985 ± 0.001 (n=200) | 0.977 ± 0.001 (n=200) | 0.821 ± 0.004 (n=200) | 0.827 ± 0.004 (n=200) | 0.943 ± 0.003 (n=100) | 0.965 ± 0.002 (n=100) |
| mica | raw Pearson | weight perm. | 0.064 ± 0.002 (n=200) | 0.083 ± 0.003 (n=200) | 0.041 ± 0.001 (n=200) | 0.041 ± 0.001 (n=200) | 0.092 ± 0.003 (n=100) | 0.093 ± 0.003 (n=100) |
| mica | raw Pearson | weight perm. (strength) | 0.125 ± 0.003 (n=100) | 0.128 ± 0.003 (n=100) | 0.087 ± 0.002 (n=100) | 0.085 ± 0.003 (n=100) | 0.134 ± 0.007 (n=30) | 0.116 ± 0.005 (n=30) |
| mica | raw Pearson | rewire | 0.016 ± 0.001 (n=100) | 0.062 ± 0.003 (n=100) | 0.029 ± 0.001 (n=100) | 0.042 ± 0.002 (n=100) | 0.065 ± 0.007 (n=30) | 0.091 ± 0.006 (n=30) |
| mica | partial r | D | param. | 0.162 ± 0.003 (n=200) | 0.238 ± 0.005 (n=200) | 0.086 ± 0.002 (n=200) | 0.090 ± 0.002 (n=200) | 0.179 ± 0.006 (n=100) | 0.184 ± 0.006 (n=100) |
| mica | partial r | D | edge shuffle | 0.134 ± 0.003 (n=200) | 0.204 ± 0.004 (n=200) | 0.070 ± 0.002 (n=200) | 0.073 ± 0.002 (n=200) | 0.149 ± 0.006 (n=100) | 0.154 ± 0.005 (n=100) |
| mica | partial r | D | weight perm. | 0.053 ± 0.002 (n=200) | 0.066 ± 0.002 (n=200) | 0.040 ± 0.001 (n=200) | 0.040 ± 0.001 (n=200) | 0.072 ± 0.003 (n=100) | 0.070 ± 0.002 (n=100) |
| mica | partial r | D | weight perm. (strength) | 0.120 ± 0.003 (n=100) | 0.126 ± 0.003 (n=100) | 0.073 ± 0.002 (n=100) | 0.073 ± 0.002 (n=100) | 0.095 ± 0.006 (n=30) | 0.083 ± 0.004 (n=30) |
| mica | partial r | D | rewire | 0.022 ± 0.001 (n=100) | 0.073 ± 0.003 (n=100) | 0.025 ± 0.001 (n=100) | 0.030 ± 0.001 (n=100) | 0.045 ± 0.004 (n=30) | 0.053 ± 0.005 (n=30) |
| mica | gSFC (spline) | param. | 0.102 ± 0.003 (n=200) | 0.127 ± 0.004 (n=200) | 0.052 ± 0.001 (n=200) | 0.051 ± 0.001 (n=200) | 0.088 ± 0.003 (n=100) | 0.085 ± 0.003 (n=100) |
| mica | gSFC (spline) | edge shuffle | 0.084 ± 0.003 (n=200) | 0.105 ± 0.003 (n=200) | 0.042 ± 0.001 (n=200) | 0.041 ± 0.001 (n=200) | 0.071 ± 0.002 (n=100) | 0.068 ± 0.002 (n=100) |
| mica | gSFC (spline) | weight perm. | 0.082 ± 0.002 (n=200) | 0.100 ± 0.003 (n=200) | 0.042 ± 0.001 (n=200) | 0.041 ± 0.001 (n=200) | 0.076 ± 0.002 (n=100) | 0.072 ± 0.002 (n=100) |
| mica | gSFC (spline) | weight perm. (strength) | 0.105 ± 0.002 (n=100) | 0.107 ± 0.003 (n=100) | 0.059 ± 0.002 (n=100) | 0.061 ± 0.002 (n=100) | 0.070 ± 0.005 (n=30) | 0.063 ± 0.004 (n=30) |
| mica | gSFC (spline) | rewire | 0.072 ± 0.003 (n=100) | 0.082 ± 0.004 (n=100) | 0.021 ± 0.001 (n=100) | 0.025 ± 0.001 (n=100) | 0.032 ± 0.003 (n=30) | 0.033 ± 0.002 (n=30) |
| mica | VR ΔR² | spline | param. | 0.150 ± 0.004 (n=200) | 0.189 ± 0.005 (n=200) | 0.081 ± 0.003 (n=200) | 0.082 ± 0.003 (n=200) | 0.222 ± 0.007 (n=100) | 0.206 ± 0.007 (n=100) |
| mica | VR ΔR² | spline | edge shuffle | 0.119 ± 0.005 (n=100) | 0.145 ± 0.007 (n=100) | 0.058 ± 0.003 (n=100) | 0.062 ± 0.003 (n=100) | — | — |
| mica | VR ΔR² | spline | weight perm. | 0.123 ± 0.005 (n=100) | 0.138 ± 0.006 (n=100) | 0.050 ± 0.003 (n=100) | 0.052 ± 0.003 (n=100) | 0.147 ± 0.006 (n=100) | 0.136 ± 0.006 (n=100) |
| mica | VR ΔR² | spline | weight perm. (strength) | 0.059 ± 0.002 (n=100) | 0.068 ± 0.003 (n=100) | 0.068 ± 0.004 (n=100) | 0.069 ± 0.003 (n=100) | 0.145 ± 0.011 (n=30) | 0.138 ± 0.012 (n=30) |
| mica | VR ΔR² | spline | rewire | 0.042 ± 0.004 (n=100) | 0.009 ± 0.001 (n=100) | 0.034 ± 0.002 (n=100) | 0.033 ± 0.002 (n=100) | 0.077 ± 0.009 (n=30) | 0.041 ± 0.005 (n=30) |
| domhof | raw Pearson | param. | 0.829 ± 0.002 (n=200) | 0.827 ± 0.003 (n=200) | 0.528 ± 0.005 (n=200) | 0.533 ± 0.004 (n=200) | 0.760 ± 0.005 (n=100) | 0.787 ± 0.006 (n=100) |
| domhof | raw Pearson | edge shuffle | 0.781 ± 0.002 (n=200) | 0.781 ± 0.003 (n=200) | 0.466 ± 0.005 (n=200) | 0.469 ± 0.004 (n=200) | 0.707 ± 0.006 (n=100) | 0.734 ± 0.006 (n=100) |
| domhof | raw Pearson | weight perm. | 0.052 ± 0.002 (n=200) | 0.055 ± 0.002 (n=200) | 0.039 ± 0.001 (n=200) | 0.037 ± 0.001 (n=200) | 0.067 ± 0.002 (n=100) | 0.061 ± 0.002 (n=100) |
| domhof | raw Pearson | weight perm. (strength) | 0.114 ± 0.003 (n=100) | 0.107 ± 0.002 (n=100) | 0.088 ± 0.002 (n=100) | 0.091 ± 0.002 (n=100) | 0.099 ± 0.006 (n=30) | 0.104 ± 0.004 (n=30) |
| domhof | raw Pearson | rewire | 0.028 ± 0.001 (n=100) | 0.040 ± 0.002 (n=100) | 0.034 ± 0.001 (n=100) | 0.038 ± 0.002 (n=100) | 0.050 ± 0.003 (n=30) | 0.047 ± 0.003 (n=30) |
| domhof | partial r | D | param. | 0.246 ± 0.004 (n=200) | 0.267 ± 0.004 (n=200) | 0.088 ± 0.002 (n=200) | 0.087 ± 0.002 (n=200) | 0.171 ± 0.004 (n=100) | 0.166 ± 0.004 (n=100) |
| domhof | partial r | D | edge shuffle | 0.206 ± 0.003 (n=200) | 0.228 ± 0.004 (n=200) | 0.071 ± 0.002 (n=200) | 0.071 ± 0.001 (n=200) | 0.140 ± 0.004 (n=100) | 0.139 ± 0.004 (n=100) |
| domhof | partial r | D | weight perm. | 0.050 ± 0.002 (n=200) | 0.054 ± 0.002 (n=200) | 0.041 ± 0.001 (n=200) | 0.039 ± 0.001 (n=200) | 0.060 ± 0.002 (n=100) | 0.058 ± 0.002 (n=100) |
| domhof | partial r | D | weight perm. (strength) | 0.110 ± 0.002 (n=100) | 0.106 ± 0.002 (n=100) | 0.076 ± 0.002 (n=100) | 0.077 ± 0.002 (n=100) | 0.086 ± 0.004 (n=30) | 0.085 ± 0.004 (n=30) |
| domhof | partial r | D | rewire | 0.037 ± 0.002 (n=100) | 0.046 ± 0.002 (n=100) | 0.036 ± 0.001 (n=100) | 0.038 ± 0.002 (n=100) | 0.046 ± 0.003 (n=30) | 0.044 ± 0.002 (n=30) |
| domhof | gSFC (spline) | param. | 0.086 ± 0.002 (n=200) | 0.091 ± 0.002 (n=200) | 0.052 ± 0.001 (n=200) | 0.052 ± 0.001 (n=200) | 0.074 ± 0.002 (n=100) | 0.068 ± 0.002 (n=100) |
| domhof | gSFC (spline) | edge shuffle | 0.071 ± 0.002 (n=200) | 0.075 ± 0.002 (n=200) | 0.042 ± 0.001 (n=200) | 0.041 ± 0.001 (n=200) | 0.061 ± 0.002 (n=100) | 0.057 ± 0.002 (n=100) |
| domhof | gSFC (spline) | weight perm. | 0.075 ± 0.002 (n=200) | 0.078 ± 0.002 (n=200) | 0.043 ± 0.001 (n=200) | 0.041 ± 0.001 (n=200) | 0.064 ± 0.002 (n=100) | 0.058 ± 0.002 (n=100) |
| domhof | gSFC (spline) | weight perm. (strength) | 0.099 ± 0.002 (n=100) | 0.094 ± 0.002 (n=100) | 0.065 ± 0.002 (n=100) | 0.065 ± 0.002 (n=100) | 0.070 ± 0.003 (n=30) | 0.066 ± 0.003 (n=30) |
| domhof | gSFC (spline) | rewire | 0.067 ± 0.003 (n=100) | 0.067 ± 0.003 (n=100) | 0.037 ± 0.001 (n=100) | 0.036 ± 0.001 (n=100) | 0.048 ± 0.003 (n=30) | 0.041 ± 0.003 (n=30) |
| domhof | VR ΔR² | spline | param. | 0.162 ± 0.004 (n=200) | 0.181 ± 0.004 (n=200) | 0.079 ± 0.003 (n=200) | 0.083 ± 0.003 (n=200) | 0.186 ± 0.006 (n=100) | 0.191 ± 0.007 (n=100) |
| domhof | VR ΔR² | spline | edge shuffle | 0.148 ± 0.006 (n=100) | 0.159 ± 0.006 (n=100) | 0.069 ± 0.003 (n=100) | 0.074 ± 0.004 (n=100) | — | — |
| domhof | VR ΔR² | spline | weight perm. | 0.128 ± 0.005 (n=100) | 0.130 ± 0.005 (n=100) | 0.050 ± 0.003 (n=100) | 0.053 ± 0.003 (n=100) | 0.109 ± 0.005 (n=100) | 0.122 ± 0.006 (n=100) |
| domhof | VR ΔR² | spline | weight perm. (strength) | 0.068 ± 0.003 (n=100) | 0.061 ± 0.002 (n=100) | 0.065 ± 0.003 (n=100) | 0.069 ± 0.003 (n=100) | 0.112 ± 0.007 (n=30) | 0.140 ± 0.010 (n=30) |
| domhof | VR ΔR² | spline | rewire | 0.100 ± 0.005 (n=100) | 0.053 ± 0.004 (n=100) | 0.045 ± 0.003 (n=100) | 0.046 ± 0.003 (n=100) | 0.078 ± 0.009 (n=30) | 0.075 ± 0.007 (n=30) |


Reading (ranges taken from the table above):
- **Plain weight permutation** (binary graph fixed, 32 length bins × hemisphere strata):
  - S2 type-I: 0.037–0.043 for raw r, partial r | D and gSFC; 0.050–0.053 for VR ΔR².
  - S1 type-I: 0.050–0.083 for raw r and partial r, 0.075–0.100 for gSFC, 0.12–0.14 for VR ΔR².
  - Power at g = 0.5: 0.06–0.09 for raw r, 0.06–0.07 for partial r, 0.06–0.08 for gSFC, 0.11–0.15 for VR ΔR².
  - Across all 42 null cells it is the inference under which raw r and partial r | D come closest to nominal (§7).
- **Binary rewiring:**
  - S2 type-I: 0.021–0.046. gSFC is conservative in MICA (0.021–0.025).
  - S1 type-I is erratic, 0.009–0.100.
  - Power at g = 0.5 (30 replicates): 0.03–0.09.
  - It is nearly degenerate on dense SC (§4).
- The **strength-preserving weight permutation** is **anti-conservative**: 0.059–0.128 across S1/S2 for every estimator shown. It is not a usable null in these generators.

## 6. Why S1 fails, and the post-hoc sensitivity analysis (diagnostic only)

**Mechanism.** In v1, S1 ('geometry only') sets the SC residual noise to σ_w = 0.25 and the node fitness to 0. It keeps two calibrated features:
- the strength normalisation (κ), which gives SC a smooth node-level structure that depends on position;
- the SC-independent structured FC component (C_net).

Both residuals are then spatially structured over target nodes j, which inflates the variance of the per-node residual correlation. A targeted check removed each ingredient in turn (G1, MICA calibration, 100 replicates, gSFC parametric):

| S1-like G1 (MICA calibration), gSFC parametric, 100 reps | node type-I | MC-SE | map FWER (BH-any) |
|---|---|---|---|
| S1 as run (kappa=0.49, net on) | 0.105 | 0.004 | 0.32 |
| kappa=0 | 0.059 | 0.002 | 0.07 |
| net_gamma=0 | 0.053 | 0.002 | 0.07 |
| kappa=0 & net=0 | 0.053 | 0.002 | 0.06 |
| S2-like sigma_w cal, static FC | 0.052 | 0.001 | 0.08 |


**Concern (reported alongside the pre-specified outcome, not acted on).**
- S1 in v1 is a stronger stress test than in v0.2. Its SC contains position-dependent node structure that a pairwise-distance spline cannot remove.
- One reading is that this is legitimate "residual geometry", the go/no-go threat #10.
- The other is that it is an artefact of the κ normalisation, which was added to match the empirical strength distribution.
- Either way, the result is that gSFC (any inference) is anti-conservative whenever SC and FC both carry spatially smooth node-level residual structure and the SC noise is small.

**Post-hoc analysis excluding the two S1 cells** (Amendment-1 logic, 40 remaining null cells, full-coverage pairs with ≤ 3 failures). This is NOT a certification:

| calibration | estimator | inference | admissible | node_type1_min | node_type1_max | fwer_pooled | sa_spin_pooled | sa_smash_pooled | max_abs_rho | failures |
|---|---|---|---|---|---|---|---|---|---|---|
| mica | gSFC (spline) | edge shuffle | True | 0.038 | 0.058 | 0.054 | 0.065 | 0.062 | 0.027 |  |
| mica | gSFC (spline) | param. | True | 0.048 | 0.073 | 0.056 | 0.065 | 0.062 | 0.027 |  |
| mica | gSFC (spline) | weight perm. | True | 0.039 | 0.061 | 0.062 | 0.065 | 0.062 | 0.027 |  |
| mica | partial r | D | weight perm. | False | 0.037 | 0.063 | 0.049 | 0.08 | 0.072 | 0.031 | sa_spin: pooled=0.080 outside [0.025, 0.075] |
| mica | raw Pearson | weight perm. | False | 0.035 | 0.081 | 0.043 | 0.058 | 0.041 | 0.056 | rho@S7_G2_N100_g0.00=-0.056; node@S8_G1_mismatch_sharedhubs=0.081 |
| mica | raw Spearman | weight perm. | False | 0.032 | 0.073 | 0.048 | 0.063 | 0.039 | 0.064 | rho@S5_G1_deg1.0_g0.00=-0.054; rho@S7_G1_N400_g0.00=-0.064; rho@S7_G2_N100_g0.00=-0.058 |
| mica | VR ΔR² | spline | weight perm. | False | 0.041 | 0.075 |  | 0.067 | 0.058 | 0.015 | node@S8_G1_mismatch_sharedhubs=0.075; fwer: not evaluated |
| domhof | gSFC (spline) | edge shuffle | True | 0.038 | 0.049 | 0.051 | 0.058 | 0.06 | 0.039 |  |
| domhof | gSFC (spline) | param. | True | 0.048 | 0.059 | 0.056 | 0.058 | 0.06 | 0.039 |  |
| domhof | gSFC (spline) | weight perm. | True | 0.039 | 0.05 | 0.054 | 0.058 | 0.06 | 0.039 |  |
| domhof | partial r | D | weight perm. | False | 0.038 | 0.051 | 0.045 | 0.074 | 0.073 | 0.058 | rho@S7_G1_N400_g0.00=-0.058 |
| domhof | VR ΔR² | spline | weight perm. | False | 0.042 | 0.09 |  | 0.07 | 0.062 | 0.016 | node@S6_G2_dens0.10_g0.00=0.090; fwer: not evaluated |


## 7. Certification tables

### 7.1 Amendment 1 (`rule = amendment_1`; 42 null cells per calibration = 40 g = 0 cells on the amended S6 grid + 4 S8 cells − the 2 S6 0.35 cells)

| calibration | estimator | inference | verdict | n_cells_evaluated | min_reps | node_type1_min | node_type1_max | n_failures | fwer_pooled | sa_spin_pooled | sa_smash_pooled | max_abs_rho | n_conservative |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| mica | CV ΔR² | sign rule | INADMISSIBLE | 42 | 200 | 0.171 | 0.312 | 43 |  | 0.064 | 0.056 | 0.049 | 0.0 |
| mica | CV ΔR² | weight perm. | INADMISSIBLE | 4 | 100 | 0.051 | 0.076 | 3 | 0.117 | 0.064 | 0.056 | 0.049 | 0.0 |
| mica | gSFC (spline) | edge shuffle | INADMISSIBLE | 42 | 200 | 0.037 | 0.105 | 6 | 0.068 | 0.067 | 0.065 | 0.045 | 2.0 |
| mica | gSFC (spline) | param. | INADMISSIBLE | 42 | 200 | 0.048 | 0.127 | 6 | 0.072 | 0.067 | 0.065 | 0.045 | 0.0 |
| mica | gSFC (spline) | rewire | INADMISSIBLE | 4 | 100 | 0.021 | 0.082 | 7 | 0.121 | 0.067 | 0.065 | 0.045 | 2.0 |
| mica | gSFC (spline) | weight perm. | INADMISSIBLE | 42 | 200 | 0.039 | 0.100 | 7 | 0.075 | 0.067 | 0.065 | 0.045 | 0.0 |
| mica | gSFC (spline) | weight perm. (strength) | INADMISSIBLE | 4 | 100 | 0.059 | 0.107 | 6 | 0.333 | 0.067 | 0.065 | 0.045 | 0.0 |
| mica | partial r | D | edge shuffle | INADMISSIBLE | 42 | 200 | 0.041 | 0.204 | 43 | 0.242 | 0.081 | 0.073 | 0.032 | 1.0 |
| mica | partial r | D | param. | INADMISSIBLE | 42 | 200 | 0.051 | 0.238 | 65 | 0.268 | 0.081 | 0.073 | 0.032 | 0.0 |
| mica | partial r | D | rewire | INADMISSIBLE | 4 | 100 | 0.022 | 0.073 | 5 | 0.092 | 0.081 | 0.073 | 0.032 | 2.0 |
| mica | partial r | D | weight perm. | INADMISSIBLE | 42 | 200 | 0.037 | 0.066 | 2 | 0.052 | 0.081 | 0.073 | 0.032 | 5.0 |
| mica | partial r | D | weight perm. (strength) | INADMISSIBLE | 4 | 100 | 0.073 | 0.126 | 7 | 0.487 | 0.081 | 0.073 | 0.032 | 0.0 |
| mica | raw Pearson | edge shuffle | INADMISSIBLE | 42 | 200 | 0.041 | 0.985 | 85 | 0.948 | 0.058 | 0.042 | 0.061 | 10.0 |
| mica | raw Pearson | param. | INADMISSIBLE | 42 | 200 | 0.052 | 0.991 | 85 | 0.949 | 0.058 | 0.042 | 0.061 | 10.0 |
| mica | raw Pearson | rewire | INADMISSIBLE | 4 | 100 | 0.016 | 0.062 | 4 | 0.087 | 0.058 | 0.042 | 0.061 | 10.0 |
| mica | raw Pearson | weight perm. | INADMISSIBLE | 42 | 200 | 0.035 | 0.083 | 6 | 0.051 | 0.058 | 0.042 | 0.061 | 15.0 |
| mica | raw Pearson | weight perm. (strength) | INADMISSIBLE | 4 | 100 | 0.085 | 0.128 | 10 | 0.629 | 0.058 | 0.042 | 0.061 | 10.0 |
| mica | raw Spearman | edge shuffle | INADMISSIBLE | 42 | 200 | 0.042 | 0.965 | 87 | 0.940 | 0.064 | 0.040 | 0.072 | 7.0 |
| mica | raw Spearman | param. | INADMISSIBLE | 42 | 200 | 0.051 | 0.977 | 87 | 0.956 | 0.064 | 0.040 | 0.072 | 7.0 |
| mica | raw Spearman | rewire | INADMISSIBLE | 4 | 100 | 0.017 | 0.058 | 5 | 0.071 | 0.064 | 0.040 | 0.072 | 9.0 |
| mica | raw Spearman | weight perm. | INADMISSIBLE | 42 | 200 | 0.032 | 0.073 | 5 | 0.054 | 0.064 | 0.040 | 0.072 | 14.0 |
| mica | raw Spearman | weight perm. (strength) | INADMISSIBLE | 4 | 100 | 0.102 | 0.134 | 12 | 0.738 | 0.064 | 0.040 | 0.072 | 7.0 |
| mica | VR ΔR² | spline | edge shuffle | INADMISSIBLE | 4 | 100 | 0.058 | 0.145 | 4 | 0.271 | 0.067 | 0.058 | 0.022 | 0.0 |
| mica | VR ΔR² | spline | param. | INADMISSIBLE | 42 | 200 | 0.041 | 0.189 | 58 | 0.241 | 0.067 | 0.058 | 0.022 | 3.0 |
| mica | VR ΔR² | spline | rewire | INADMISSIBLE | 4 | 100 | 0.009 | 0.042 | 2 | 0.008 | 0.067 | 0.058 | 0.022 | 2.0 |
| mica | VR ΔR² | spline | weight perm. | INADMISSIBLE | 42 | 100 | 0.041 | 0.138 | 4 |  | 0.067 | 0.058 | 0.022 | 0.0 |
| mica | VR ΔR² | spline | weight perm. (strength) | INADMISSIBLE | 4 | 100 | 0.059 | 0.069 | 1 | 0.104 | 0.067 | 0.058 | 0.022 | 0.0 |
| mica | VR R² | edge shuffle | INADMISSIBLE | 4 | 100 | 0.954 | 0.985 | 32 | 1.000 | 0.130 | 0.069 | 0.067 | 0.0 |
| mica | VR R² | param. | INADMISSIBLE | 42 | 200 | 0.843 | 0.991 | 109 | 1.000 | 0.130 | 0.069 | 0.067 | 0.0 |
| mica | VR R² | rewire | INADMISSIBLE | 4 | 100 | 0.019 | 0.037 | 26 | 0.017 | 0.130 | 0.069 | 0.067 | 2.0 |
| mica | VR R² | weight perm. | INADMISSIBLE | 42 | 100 | 0.045 | 0.145 | 29 |  | 0.130 | 0.069 | 0.067 | 0.0 |
| mica | VR R² | weight perm. (strength) | INADMISSIBLE | 4 | 100 | 0.065 | 0.080 | 29 | 0.163 | 0.130 | 0.069 | 0.067 | 0.0 |
| domhof | CV ΔR² | sign rule | INADMISSIBLE | 42 | 200 | 0.166 | 0.354 | 53 |  | 0.086 | 0.087 | 0.161 | 2.0 |
| domhof | CV ΔR² | weight perm. | INADMISSIBLE | 4 | 100 | 0.053 | 0.070 | 10 | 0.060 | 0.086 | 0.087 | 0.161 | 2.0 |
| domhof | gSFC (spline) | edge shuffle | INADMISSIBLE | 42 | 200 | 0.038 | 0.075 | 2 | 0.059 | 0.059 | 0.062 | 0.039 | 3.0 |
| domhof | gSFC (spline) | param. | INADMISSIBLE | 42 | 200 | 0.048 | 0.091 | 4 | 0.066 | 0.059 | 0.062 | 0.039 | 0.0 |
| domhof | gSFC (spline) | rewire | INADMISSIBLE | 4 | 100 | 0.036 | 0.067 | 3 | 0.138 | 0.059 | 0.062 | 0.039 | 0.0 |
| domhof | gSFC (spline) | weight perm. | INADMISSIBLE | 42 | 200 | 0.039 | 0.078 | 4 | 0.064 | 0.059 | 0.062 | 0.039 | 6.0 |
| domhof | gSFC (spline) | weight perm. (strength) | INADMISSIBLE | 4 | 100 | 0.065 | 0.099 | 7 | 0.357 | 0.059 | 0.062 | 0.039 | 0.0 |
| domhof | partial r | D | edge shuffle | INADMISSIBLE | 42 | 200 | 0.039 | 0.228 | 40 | 0.242 | 0.076 | 0.075 | 0.072 | 0.0 |
| domhof | partial r | D | param. | INADMISSIBLE | 42 | 200 | 0.049 | 0.267 | 72 | 0.266 | 0.076 | 0.075 | 0.072 | 0.0 |
| domhof | partial r | D | rewire | INADMISSIBLE | 4 | 100 | 0.036 | 0.046 | 5 | 0.062 | 0.076 | 0.075 | 0.072 | 1.0 |
| domhof | partial r | D | weight perm. | INADMISSIBLE | 42 | 200 | 0.038 | 0.054 | 5 | 0.047 | 0.076 | 0.075 | 0.072 | 6.0 |
| domhof | partial r | D | weight perm. (strength) | INADMISSIBLE | 4 | 100 | 0.076 | 0.110 | 14 | 0.458 | 0.076 | 0.075 | 0.072 | 0.0 |
| domhof | raw Pearson | edge shuffle | INADMISSIBLE | 42 | 200 | 0.040 | 0.781 | 154 | 0.911 | 0.128 | 0.128 | 0.144 | 0.0 |
| domhof | raw Pearson | param. | INADMISSIBLE | 42 | 200 | 0.049 | 0.829 | 154 | 0.918 | 0.128 | 0.128 | 0.144 | 0.0 |
| domhof | raw Pearson | rewire | INADMISSIBLE | 4 | 100 | 0.028 | 0.040 | 71 | 0.040 | 0.128 | 0.128 | 0.144 | 1.0 |
| domhof | raw Pearson | weight perm. | INADMISSIBLE | 42 | 200 | 0.033 | 0.055 | 71 | 0.035 | 0.128 | 0.128 | 0.144 | 15.0 |
| domhof | raw Pearson | weight perm. (strength) | INADMISSIBLE | 4 | 100 | 0.088 | 0.114 | 80 | 0.562 | 0.128 | 0.128 | 0.144 | 0.0 |
| domhof | raw Spearman | edge shuffle | INADMISSIBLE | 42 | 200 | 0.040 | 0.600 | 149 | 0.871 | 0.128 | 0.117 | 0.129 | 0.0 |
| domhof | raw Spearman | param. | INADMISSIBLE | 42 | 200 | 0.048 | 0.656 | 151 | 0.915 | 0.128 | 0.117 | 0.129 | 0.0 |
| domhof | raw Spearman | rewire | INADMISSIBLE | 4 | 100 | 0.027 | 0.039 | 68 | 0.052 | 0.128 | 0.117 | 0.129 | 0.0 |
| domhof | raw Spearman | weight perm. | INADMISSIBLE | 42 | 200 | 0.030 | 0.051 | 68 | 0.039 | 0.128 | 0.117 | 0.129 | 12.0 |
| domhof | raw Spearman | weight perm. (strength) | INADMISSIBLE | 4 | 100 | 0.102 | 0.117 | 77 | 0.583 | 0.128 | 0.117 | 0.129 | 0.0 |
| domhof | VR ΔR² | spline | edge shuffle | INADMISSIBLE | 4 | 100 | 0.069 | 0.159 | 6 | 0.365 | 0.070 | 0.063 | 0.016 | 0.0 |
| domhof | VR ΔR² | spline | param. | INADMISSIBLE | 42 | 200 | 0.045 | 0.181 | 66 | 0.234 | 0.070 | 0.063 | 0.016 | 1.0 |
| domhof | VR ΔR² | spline | rewire | INADMISSIBLE | 4 | 100 | 0.045 | 0.100 | 3 | 0.152 | 0.070 | 0.063 | 0.016 | 0.0 |
| domhof | VR ΔR² | spline | weight perm. | INADMISSIBLE | 42 | 100 | 0.042 | 0.130 | 4 |  | 0.070 | 0.063 | 0.016 | 0.0 |
| domhof | VR ΔR² | spline | weight perm. (strength) | INADMISSIBLE | 4 | 100 | 0.061 | 0.069 | 2 | 0.133 | 0.070 | 0.063 | 0.016 | 0.0 |
| domhof | VR R² | edge shuffle | INADMISSIBLE | 4 | 100 | 0.738 | 0.819 | 127 | 1.000 | 0.182 | 0.171 | 0.148 | 0.0 |
| domhof | VR R² | param. | INADMISSIBLE | 42 | 200 | 0.475 | 0.921 | 203 | 1.000 | 0.182 | 0.171 | 0.148 | 0.0 |
| domhof | VR R² | rewire | INADMISSIBLE | 4 | 100 | 0.036 | 0.046 | 118 | 0.055 | 0.182 | 0.171 | 0.148 | 0.0 |
| domhof | VR R² | weight perm. | INADMISSIBLE | 42 | 100 | 0.046 | 0.120 | 124 |  | 0.182 | 0.171 | 0.148 | 0.0 |
| domhof | VR R² | weight perm. (strength) | INADMISSIBLE | 4 | 100 | 0.069 | 0.074 | 119 | 0.115 | 0.182 | 0.171 | 0.148 | 0.0 |


### 7.2 Original rule as coded (`rule = original_v0.2_as_coded`; 34 null cells, S8 excluded, S6 grid 0.05–0.50)

| calibration | estimator | inference | verdict | n_cells_evaluated | min_reps | node_type1_min | node_type1_max | n_failures | sa_bound |
|---|---|---|---|---|---|---|---|---|---|
| mica | CV ΔR² | sign rule | INADMISSIBLE | 34 | 200 | 0.171 | 0.312 | 41 | 0.060 |
| mica | CV ΔR² | weight perm. | INADMISSIBLE | 4 | 100 | 0.051 | 0.076 | 8 | 0.060 |
| mica | gSFC (spline) | edge shuffle | INADMISSIBLE | 34 | 200 | 0.037 | 0.105 | 23 | 0.062 |
| mica | gSFC (spline) | param. | INADMISSIBLE | 34 | 200 | 0.048 | 0.127 | 22 | 0.062 |
| mica | gSFC (spline) | rewire | INADMISSIBLE | 4 | 100 | 0.021 | 0.082 | 20 | 0.062 |
| mica | gSFC (spline) | weight perm. | INADMISSIBLE | 34 | 200 | 0.039 | 0.100 | 28 | 0.062 |
| mica | gSFC (spline) | weight perm. (strength) | INADMISSIBLE | 4 | 100 | 0.059 | 0.107 | 18 | 0.062 |
| mica | partial r | D | edge shuffle | INADMISSIBLE | 34 | 200 | 0.041 | 0.204 | 67 | 0.052 |
| mica | partial r | D | param. | INADMISSIBLE | 34 | 200 | 0.051 | 0.238 | 81 | 0.052 |
| mica | partial r | D | rewire | INADMISSIBLE | 4 | 100 | 0.022 | 0.073 | 36 | 0.052 |
| mica | partial r | D | weight perm. | INADMISSIBLE | 34 | 200 | 0.037 | 0.066 | 41 | 0.052 |
| mica | partial r | D | weight perm. (strength) | INADMISSIBLE | 4 | 100 | 0.073 | 0.126 | 37 | 0.052 |
| mica | raw Pearson | edge shuffle | INADMISSIBLE | 34 | 200 | 0.041 | 0.985 | 80 | 0.078 |
| mica | raw Pearson | param. | INADMISSIBLE | 34 | 200 | 0.052 | 0.991 | 80 | 0.078 |
| mica | raw Pearson | rewire | INADMISSIBLE | 4 | 100 | 0.016 | 0.062 | 16 | 0.078 |
| mica | raw Pearson | weight perm. | INADMISSIBLE | 34 | 200 | 0.035 | 0.083 | 26 | 0.078 |
| mica | raw Pearson | weight perm. (strength) | INADMISSIBLE | 4 | 100 | 0.085 | 0.128 | 21 | 0.078 |
| mica | raw Spearman | edge shuffle | INADMISSIBLE | 34 | 200 | 0.042 | 0.965 | 82 | 0.087 |
| mica | raw Spearman | param. | INADMISSIBLE | 34 | 200 | 0.051 | 0.977 | 82 | 0.087 |
| mica | raw Spearman | rewire | INADMISSIBLE | 4 | 100 | 0.017 | 0.058 | 19 | 0.087 |
| mica | raw Spearman | weight perm. | INADMISSIBLE | 34 | 200 | 0.032 | 0.072 | 27 | 0.087 |
| mica | raw Spearman | weight perm. (strength) | INADMISSIBLE | 4 | 100 | 0.102 | 0.134 | 22 | 0.087 |
| mica | VR ΔR² | spline | edge shuffle | INADMISSIBLE | 4 | 100 | 0.058 | 0.145 | 21 | 0.035 |
| mica | VR ΔR² | spline | param. | INADMISSIBLE | 34 | 200 | 0.041 | 0.189 | 65 | 0.035 |
| mica | VR ΔR² | spline | rewire | INADMISSIBLE | 4 | 100 | 0.009 | 0.042 | 20 | 0.035 |
| mica | VR ΔR² | spline | weight perm. | INADMISSIBLE | 34 | 100 | 0.041 | 0.138 | 20 | 0.035 |
| mica | VR ΔR² | spline | weight perm. (strength) | INADMISSIBLE | 4 | 100 | 0.059 | 0.069 | 20 | 0.035 |
| mica | VR R² | edge shuffle | INADMISSIBLE | 4 | 100 | 0.954 | 0.985 | 52 | 0.090 |
| mica | VR R² | param. | INADMISSIBLE | 34 | 200 | 0.843 | 0.990 | 113 | 0.090 |
| mica | VR R² | rewire | INADMISSIBLE | 4 | 100 | 0.019 | 0.037 | 48 | 0.090 |
| mica | VR R² | weight perm. | INADMISSIBLE | 34 | 100 | 0.045 | 0.145 | 49 | 0.090 |
| mica | VR R² | weight perm. (strength) | INADMISSIBLE | 4 | 100 | 0.065 | 0.080 | 50 | 0.090 |
| domhof | CV ΔR² | sign rule | INADMISSIBLE | 34 | 200 | 0.166 | 0.354 | 55 | 0.172 |
| domhof | CV ΔR² | weight perm. | INADMISSIBLE | 4 | 100 | 0.053 | 0.070 | 21 | 0.172 |
| domhof | gSFC (spline) | edge shuffle | INADMISSIBLE | 34 | 200 | 0.038 | 0.075 | 18 | 0.050 |
| domhof | gSFC (spline) | param. | INADMISSIBLE | 34 | 200 | 0.048 | 0.091 | 18 | 0.050 |
| domhof | gSFC (spline) | rewire | INADMISSIBLE | 4 | 100 | 0.036 | 0.067 | 12 | 0.050 |
| domhof | gSFC (spline) | weight perm. | INADMISSIBLE | 34 | 200 | 0.039 | 0.078 | 25 | 0.050 |
| domhof | gSFC (spline) | weight perm. (strength) | INADMISSIBLE | 4 | 100 | 0.065 | 0.099 | 16 | 0.050 |
| domhof | partial r | D | edge shuffle | INADMISSIBLE | 34 | 200 | 0.039 | 0.228 | 67 | 0.087 |
| domhof | partial r | D | param. | INADMISSIBLE | 34 | 200 | 0.049 | 0.267 | 83 | 0.087 |
| domhof | partial r | D | rewire | INADMISSIBLE | 4 | 100 | 0.036 | 0.046 | 33 | 0.087 |
| domhof | partial r | D | weight perm. | INADMISSIBLE | 34 | 200 | 0.038 | 0.054 | 43 | 0.087 |
| domhof | partial r | D | weight perm. (strength) | INADMISSIBLE | 4 | 100 | 0.076 | 0.110 | 39 | 0.087 |
| domhof | raw Pearson | edge shuffle | INADMISSIBLE | 34 | 200 | 0.040 | 0.781 | 119 | 0.161 |
| domhof | raw Pearson | param. | INADMISSIBLE | 34 | 200 | 0.049 | 0.829 | 119 | 0.161 |
| domhof | raw Pearson | rewire | INADMISSIBLE | 4 | 100 | 0.028 | 0.040 | 54 | 0.161 |
| domhof | raw Pearson | weight perm. | INADMISSIBLE | 34 | 200 | 0.033 | 0.055 | 65 | 0.161 |
| domhof | raw Pearson | weight perm. (strength) | INADMISSIBLE | 4 | 100 | 0.088 | 0.114 | 61 | 0.161 |
| domhof | raw Spearman | edge shuffle | INADMISSIBLE | 34 | 200 | 0.040 | 0.600 | 114 | 0.145 |
| domhof | raw Spearman | param. | INADMISSIBLE | 34 | 200 | 0.048 | 0.656 | 116 | 0.145 |
| domhof | raw Spearman | rewire | INADMISSIBLE | 4 | 100 | 0.027 | 0.039 | 50 | 0.145 |
| domhof | raw Spearman | weight perm. | INADMISSIBLE | 34 | 200 | 0.030 | 0.051 | 62 | 0.145 |
| domhof | raw Spearman | weight perm. (strength) | INADMISSIBLE | 4 | 100 | 0.102 | 0.117 | 58 | 0.145 |
| domhof | VR ΔR² | spline | edge shuffle | INADMISSIBLE | 4 | 100 | 0.069 | 0.159 | 29 | 0.028 |
| domhof | VR ΔR² | spline | param. | INADMISSIBLE | 34 | 200 | 0.045 | 0.181 | 77 | 0.028 |
| domhof | VR ΔR² | spline | rewire | INADMISSIBLE | 4 | 100 | 0.045 | 0.100 | 25 | 0.028 |
| domhof | VR ΔR² | spline | weight perm. | INADMISSIBLE | 34 | 100 | 0.042 | 0.130 | 27 | 0.028 |
| domhof | VR ΔR² | spline | weight perm. (strength) | INADMISSIBLE | 4 | 100 | 0.061 | 0.069 | 25 | 0.028 |
| domhof | VR R² | edge shuffle | INADMISSIBLE | 4 | 100 | 0.738 | 0.819 | 76 | 0.164 |
| domhof | VR R² | param. | INADMISSIBLE | 34 | 200 | 0.475 | 0.921 | 136 | 0.164 |
| domhof | VR R² | rewire | INADMISSIBLE | 4 | 100 | 0.036 | 0.046 | 69 | 0.164 |
| domhof | VR R² | weight perm. | INADMISSIBLE | 34 | 100 | 0.046 | 0.120 | 74 | 0.164 |
| domhof | VR R² | weight perm. (strength) | INADMISSIBLE | 4 | 100 | 0.069 | 0.074 | 70 | 0.164 |


Verdict column:
- **INADMISSIBLE** = failed in at least one evaluated null cell. This is definitive.
- **NOT CERTIFIABLE** = passed the cells it was evaluated in, but coverage is incomplete or there were fewer than 100 replicates. No pair received this verdict: every restricted-coverage pair (rewire, wperm_str, VR edge shuffle, dR2_cv weight permutation) already failed in S1/S2.

The rule code (`certify`) does not itself check coverage; the coverage columns were added.

Failure digest for the closest candidates (Amendment 1):

- **mica · gSFC (spline) · param.** (6 failures; first ≤12 listed): sa_spin@S1_G2_geometry_only=30/200 (binom p=0.00023 < 0.0012); sa_smash@S1_G2_geometry_only=30/200 (binom p=0.00023 < 0.0012); node@S1_G1_geometry_only=0.102; node@S1_G2_geometry_only=0.127; fwer@S1_G1_geometry_only=56/200 (binom p=3.4e-18 < 0.0012); fwer@S1_G2_geometry_only=98/200 (binom p=1.9e-55 < 0.0012)
- **mica · gSFC (spline) · weight perm.** (7 failures; first ≤12 listed): sa_spin@S1_G2_geometry_only=30/200 (binom p=0.00023 < 0.0012); sa_smash@S1_G2_geometry_only=30/200 (binom p=0.00023 < 0.0012); node@S1_G1_geometry_only=0.082; node@S1_G2_geometry_only=0.100; fwer@S1_G1_geometry_only=22/100 (binom p=4.1e-06 < 0.0012); fwer@S1_G2_geometry_only=46/100 (binom p=2.2e-25 < 0.0012); fwer: pooled=0.075 outside [0.025, 0.075]
- **mica · partial r | D · weight perm.** (2 failures; first ≤12 listed): sa_spin@S1_G2_geometry_only=29/200 (binom p=0.0005 < 0.0012); sa_spin: pooled=0.081 outside [0.025, 0.075]
- **mica · raw Spearman · weight perm.** (5 failures; first ≤12 listed): rho@S1_G1_geometry_only=-0.072; rho@S5_G1_deg1.0_g0.00=-0.054; rho@S7_G1_N400_g0.00=-0.064; rho@S7_G2_N100_g0.00=-0.058; fwer@S1_G2_geometry_only=19/100 (binom p=0.00015 < 0.0012)
- **mica · raw Pearson · weight perm.** (6 failures; first ≤12 listed): rho@S1_G1_geometry_only=-0.061; rho@S7_G2_N100_g0.00=-0.056; node@S1_G2_geometry_only=0.083; node@S8_G1_mismatch_sharedhubs=0.081; fwer@S1_G1_geometry_only=18/100 (binom p=0.00044 < 0.0012); fwer@S1_G2_geometry_only=25/100 (binom p=6.9e-08 < 0.0012)
- **mica · VR ΔR² | spline · weight perm.** (4 failures; first ≤12 listed): node@S1_G1_geometry_only=0.123; node@S1_G2_geometry_only=0.138; node@S8_G1_mismatch_sharedhubs=0.075; fwer: not evaluated
- **domhof · gSFC (spline) · param.** (4 failures; first ≤12 listed): node@S1_G1_geometry_only=0.086; node@S1_G2_geometry_only=0.091; fwer@S1_G1_geometry_only=50/200 (binom p=2.8e-14 < 0.0012); fwer@S1_G2_geometry_only=53/200 (binom p=3.4e-16 < 0.0012)
- **domhof · gSFC (spline) · weight perm.** (4 failures; first ≤12 listed): node@S1_G1_geometry_only=0.075; node@S1_G2_geometry_only=0.078; fwer@S1_G1_geometry_only=23/100 (binom p=1.1e-06 < 0.0012); fwer@S1_G2_geometry_only=29/100 (binom p=1.4e-10 < 0.0012)
- **domhof · partial r | D · weight perm.** (5 failures; first ≤12 listed): rho@S1_G1_geometry_only=-0.072; rho@S1_G2_geometry_only=-0.059; rho@S7_G1_N400_g0.00=-0.058; sa_spin: pooled=0.076 outside [0.025, 0.075]; sa_smash: pooled=0.075 outside [0.025, 0.075]
- **domhof · raw Spearman · weight perm.** (68 failures; first ≤12 listed): rho@S1_G1_geometry_only=-0.129; rho@S1_G2_geometry_only=-0.113; rho@S10_G1_hubs_sa_g0.00=-0.054; rho@S10_G1_hubs_spatial_g0.00=-0.082; rho@S10_G2_hubs_spatial_g0.00=-0.063; rho@S11_G1_corrupt_g0.00=-0.075; rho@S11_G2_corrupt_g0.00=-0.065; rho@S2_G1_g0.00=-0.081; rho@S2_G2_g0.00=-0.078; rho@S3_G2_topology_only_g0.00=-0.087; rho@S5_G1_deg0.5_g0.00=-0.077; rho@S5_G1_deg1.0_g0.00=-0.077
- **domhof · raw Pearson · weight perm.** (71 failures; first ≤12 listed): rho@S1_G1_geometry_only=-0.144; rho@S1_G2_geometry_only=-0.122; rho@S10_G1_hubs_spatial_g0.00=-0.091; rho@S10_G2_hubs_spatial_g0.00=-0.071; rho@S11_G1_corrupt_g0.00=-0.077; rho@S11_G2_corrupt_g0.00=-0.069; rho@S2_G1_g0.00=-0.088; rho@S2_G2_g0.00=-0.086; rho@S3_G2_topology_only_g0.00=-0.094; rho@S5_G1_deg0.5_g0.00=-0.082; rho@S5_G1_deg1.0_g0.00=-0.084; rho@S5_G1_deg1.5_g0.00=-0.095
- **domhof · VR ΔR² | spline · weight perm.** (4 failures; first ≤12 listed): node@S1_G1_geometry_only=0.128; node@S1_G2_geometry_only=0.130; node@S6_G2_dens0.10_g0.00=0.090; fwer: not evaluated

## 8. Power at the calibrated effect size (S4, g = 0.95 cap; mean over G1 and G2; 100 replicates each)

| calibration | estimator | inference | power ± MC-SE |
|---|---|---|---|
| domhof | CV ΔR² | sign rule | 0.481 ± 0.006 |
| domhof | gSFC (spline) | edge shuffle | 0.156 ± 0.004 |
| domhof | gSFC (spline) | param. | 0.186 ± 0.004 |
| domhof | gSFC (spline) | weight perm. | 0.162 ± 0.004 |
| domhof | partial r | D | edge shuffle | 0.266 ± 0.005 |
| domhof | partial r | D | param. | 0.313 ± 0.005 |
| domhof | partial r | D | weight perm. | 0.145 ± 0.004 |
| domhof | raw Pearson | edge shuffle | 0.869 ± 0.003 |
| domhof | raw Pearson | param. | 0.901 ± 0.003 |
| domhof | raw Pearson | weight perm. | 0.159 ± 0.004 |
| domhof | raw Spearman | edge shuffle | 0.764 ± 0.005 |
| domhof | raw Spearman | param. | 0.812 ± 0.004 |
| domhof | raw Spearman | weight perm. | 0.106 ± 0.003 |
| domhof | VR ΔR² | spline | param. | 0.546 ± 0.011 |
| domhof | VR ΔR² | spline | weight perm. | 0.432 ± 0.012 |
| domhof | VR R² | param. | 0.974 ± 0.001 |
| domhof | VR R² | weight perm. | 0.453 ± 0.011 |
| mica | CV ΔR² | sign rule | 0.499 ± 0.007 |
| mica | gSFC (spline) | edge shuffle | 0.209 ± 0.004 |
| mica | gSFC (spline) | param. | 0.251 ± 0.005 |
| mica | gSFC (spline) | weight perm. | 0.216 ± 0.004 |
| mica | partial r | D | edge shuffle | 0.286 ± 0.006 |
| mica | partial r | D | param. | 0.332 ± 0.007 |
| mica | partial r | D | weight perm. | 0.188 ± 0.004 |
| mica | raw Pearson | edge shuffle | 0.978 ± 0.002 |
| mica | raw Pearson | param. | 0.984 ± 0.001 |
| mica | raw Pearson | weight perm. | 0.220 ± 0.004 |
| mica | raw Spearman | edge shuffle | 0.967 ± 0.002 |
| mica | raw Spearman | param. | 0.976 ± 0.001 |
| mica | raw Spearman | weight perm. | 0.166 ± 0.004 |
| mica | VR ΔR² | spline | param. | 0.675 ± 0.007 |
| mica | VR ΔR² | spline | weight perm. | 0.559 ± 0.008 |
| mica | VR R² | param. | 0.998 ± 0.000 |
| mica | VR R² | weight perm. | 0.542 ± 0.008 |


The power of inadmissible pairs is reported for orientation only. Raw r and VR R² have high "power" because they reject at g = 0 too.

## 8b. Bias mechanics (F4; node-mean estimate, G1; 100–200 replicates per cell; tier C cells at g = 0.5 are parametric-only, 100 replicates)

| calibration | estimator | g0_S2_G1 | g05_dens005_G1 | g05_dens095_G1 | g05_N100_G1 | g05_N200_G1 | g05_N400_G1 | rho_deg_S5_15_g05_G1 |
|---|---|---|---|---|---|---|---|---|
| mica | raw Pearson | 0.242 | 0.384 | 0.324 | 0.318 | 0.322 | 0.324 | 0.201 |
| mica | partial r | D | 0.022 | 0.114 | 0.057 | 0.061 | 0.062 | 0.059 | 0.206 |
| mica | gSFC (spline) | -0.003 | 0.112 | 0.035 | 0.045 | 0.036 | 0.029 | 0.261 |
| mica | VR ΔR² | spline | 0.002 | 0.006 | 0.008 | 0.011 | 0.008 | 0.007 | 0.252 |
| domhof | raw Pearson | 0.159 | 0.319 | 0.213 | 0.223 | 0.218 | 0.223 | 0.131 |
| domhof | partial r | D | 0.036 | 0.139 | 0.067 | 0.08 | 0.071 | 0.072 | 0.126 |
| domhof | gSFC (spline) | -0.003 | 0.097 | 0.029 | 0.048 | 0.031 | 0.024 | 0.164 |
| domhof | VR ΔR² | spline | 0.002 | 0.004 | 0.007 | 0.012 | 0.007 | 0.006 | 0.171 |


- At constant g = 0.5, gSFC and partial r | D fall with SC density (columns dens0.05 → dens0.95). Under the calibrated density their estimate is a small fraction of the low-density value. Node count has a weaker effect.
- At g = 0.5, increasing hub heterogeneity (S5 σ_deg 1.5) induces a positive correlation between the estimate and degree for all estimators (last column).
- At g = 0 the raw estimators carry a large positive bias (column g0_S2_G1) that is absent for gSFC and VR ΔR².

**S4 coupling-map recovery** (Spearman ρ between the estimated map and the true node-wise g map; 100 replicates; `recovery_spearman` in the summary): gSFC 0.06–0.18, raw r 0.08–0.36, partial r 0.04–0.10, VR ΔR² 0.06–0.16. Raw r recovers the S-A-shaped map best (0.26–0.36) and a random map worst (0.08–0.11), which is consistent with its geometric S-A tilt.

## 9. Deviations from configs/benchmark_v1.yaml and the task (all declared)

1. **Replicates.**
   - Original-rule null cells: 200 replicates for gSFC, partial r, raw Pearson and raw Spearman under parametric, edge-shuffle and weight-permutation inference.
   - New Amendment-1 cells (S6 0.75/0.90/0.95): 200 replicates for those estimators.
   - The parametric and sign-rule rows of all 7 regional estimators: 200 replicates.
   - VR R² and VR ΔR² under weight permutation: 100 replicates.
   - S4 power cells: 100 replicates.
   - rewire, wperm_str, VR edge-shuffle and dR2_cv weight-permutation: **S1/S2 only** (100 replicates), plus S4 g = 0.5 at **30** replicates (VP). These pairs therefore have incomplete null-cell coverage.
2. **Map-level FWER for permutation nulls** comes from replicates 100–199 only (100 replicates, cheap estimators). Replicates 0–99 were run before the max-T fix (item 8), and their permutation map_fwer_any rows (106 400) were discarded. VR under weight permutation therefore has **no valid map-level FWER**; its verdict rests on node-level failures (unaffected by the bug). V-tier blocks run before the fix (16 MICA blocks) have no valid permutation FWER.
3. **Global estimators.** All 9 global estimators are computed with parametric p in every cell. Under permutation they were run only in the V tier (S1/S2; cheap global estimators only). Whole-matrix certification was not attempted ((c) cut).
4. **dR2_cv** has no parametric test. Its permutation test was run only under weight permutation in S1/S2.
5. **g_cal** is capped at 0.95, because the empirical gSFC is unattainable (§3).
6. **Generator extensions** (declared):
   - empirical weight model, strength normalisation κ, exp-floor FC kernel, SC-independent network FC component, G2 `T_com`;
   - S1 sets σ_str = 0;
   - the S5/S10/S8 σ_deg overrides scale σ_str proportionally (`strength_follows_sigma_deg`);
   - S11 FC smoothing is 0 mm for Domhof;
   - G1 S3 removes the distance curve from the weights (v0.2 semantics).
7. **S7 N = 100/400:** the S-A axis was transferred by nearest Schaefer-200 centroid, and sphere coordinates were approximated from fsaverage5 centroids.
8. **Bug fix in pre-existing code.** `benchmark._maxT_p` standardised by the null draws only, which gave FWER 0.127 under exact exchangeability. It now uses observed-inclusive standardisation (0.046–0.052), covered by a regression test.
9. **(c) cells.** The S3/S5/S6/S7/S10/S11 g = 0.5 cells and the S4 map cells were run parametric-only (tier C, 100 replicates) for F4 and map recovery. All of them completed at 100 replicates.
10. **Common random numbers.** Both calibrations use the same master seed and the same cell ids.
11. **Workers.** 8 workers were used, with no overlap with any other run.

## 10. Limitations

- Generator dependence: two generator families were calibrated (G1 OU, G2 rate+HRF). G3 empirical surrogates were not run in v1.
- The SC-independent FC structure (C_net) and the strength normalisation are modelling choices. They drive the S1 failure.
- The empirical node-effect pattern, which is S-A-correlated, is not built into the base cells. S10 replaces it with a stronger alignment.
- FC noise was calibrated from split-half and run-pair differences, which include non-stationarity.
- MICA smoothing is modelled in centroid space. At 10 mm FWHM over parcel centroids this operator is weak, because nearest-centroid spacing: median 14.5 mm, 5th–95th percentile 9.5–19.8 mm.
- Binary map-level rates with 100–200 replicates have MC-SE ≈ 0.015–0.022. The original rule's per-cell band therefore fails exactly calibrated tests often, which is the reason for Amendment 1.
- Equal-tail permutation p with P = 99 has exact level 0.04.
- Every result is synthetic. It says nothing about empirical SFC until the matched-surrogate negative control is run on real data.

## 11. Artifacts

PDF versions of each figure are saved alongside the PNGs.

- [benchmark_v1_results.parquet]({{artifact:b3281062-0acc-4ee8-9bc8-6d84f91c69e1}})
- [benchmark_v1_results.csv.gz]({{artifact:8bbb0c27-7f0d-4db9-b19d-4e6364cd1e50}})
- [benchmark_v1_summary.csv]({{artifact:b9bfeb67-647f-41a8-89a5-d8be365c0753}})
- [certification_v1.csv]({{artifact:1a26bae6-ab3e-4afd-a8f9-b562634a8400}})
- [calibration_params.json]({{artifact:217956d4-4b63-41ed-a820-3e8a8f6aac4f}})
- [power_at_gcal.csv]({{artifact:17c04823-a3b9-4a0e-9333-c6fbe3af9e43}})
- [primary_selection.json]({{artifact:770f78d9-17a2-4973-a3fb-1352954c57b3}})
- [null_degeneracy_real_sc.csv]({{artifact:53f63ef1-8a51-4b30-bf4c-231a0a0d1252}})
- [calibration_qc.png]({{artifact:1e1da89d-689d-4714-88d7-b0eac914c683}})
- [F1_synthetic_g0_maps.png]({{artifact:a768b1cf-222c-435e-9603-42cba540f4d1}})
- [F2_calibration_heatmap_power.png]({{artifact:e9e50a2f-33c6-4607-a198-5b10b86601b8}})
- [F2S_maplevel_heatmap.png]({{artifact:b5328c62-77d6-4256-9cc6-44ef8b9762f1}})
- [F4_bias_mechanics.png]({{artifact:a6446784-c71e-4665-b9d5-be59ff5cdcf5}})
- [scfc_v1_patch.diff]({{artifact:4a9bb6c3-d425-4e35-a996-e79b570286da}})
- [scfc_repo_v1.tar.gz]({{artifact:29689726-0ed2-452b-85e5-5971cfee6c3b}})
- [calibration_T_check.csv]({{artifact:c9cd9802-2fa9-4656-8cba-e98c4e18c3b7}})
- [analysis_log.txt]({{artifact:ab8c51f0-3734-4568-a89c-4063d331d871}})

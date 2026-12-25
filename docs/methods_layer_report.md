> Status: historical v0.2 METHODS-track report. Last verified: 2026-12-25 (classification only, analysis not rerun). Owner: `results/benchmark_v1/benchmark_v1_report.md` for benchmark v1 outcome; code and tests for current behaviour. Its statement that benchmark v1 had not been run is superseded. Provisional reduced-replicate numbers are not benchmark-v1 evidence, as the report itself states.

# scfc v0.2 — METHODS track report (estimators, nulls, simulate, benchmark)

**Data scope.** Synthetic data only. No real connectome was downloaded or read. The only external inputs are geometry: the Schaefer-2018 200-parcel 7-network atlas volume (nilearn 0.14.1 fetch) and the fsaverage5 surfaces bundled with nilearn. Every number below comes from simulated SC/FC. All rates are Monte-Carlo estimates with the stated replicate counts. Results from reduced replicate counts are **provisional** and are not benchmark-v1 evidence.

**What "validated" means here.** A module counts as validated only through tests that check known answers: closed forms, independent reference implementations (statsmodels, scipy, patsy), exact invariances, exact enumeration, and Monte-Carlo bounds. A module that merely runs does not count. §2 lists every test. Benchmark v1 has **not** been run; it requires calibration on exploration data first.

## 1. Modules

**`scfc/estimators.py`** — contract signatures `f(sc, fc, D, hemi_pair=None, **kw) -> RegionalResult | GlobalResult`.
- Regional estimators:
  - `raw_pearson_nonzero` (repo: log10 SC>0 vs FC)
  - `raw_spearman_nonzero` (average ranks for ties)
  - `raw_pearson_all` (all j≠i; `zero` rule)
  - `partial_corr_distance` (per node; linear D with intercept; t on k−3 df)
  - `gsfc_spline` (see below)
  - `gsfc_spline_log1p` (registry alias with `zero='log1p'`, kept for sensitivity)
  - `dR2_insample` (linear baseline: identical to the partial-r F test; or a spline baseline)
  - `dR2_cv` (leave-neighbours-out, described below)
  - `vr_r2` (FC ~ 1 + D + SPL + COM over all j≠i; adjusted R²; overall F)
  - `vr_dR2_spline` (increment in adjusted R² of SPL + COM over the full geometry design; partial F)
- `dR2_cv` detail: for each held-out target j, both models are fitted on targets more than `radius_mm` (default 20 mm) from j. It returns no p-value, because "ΔR²_cv > 0" is a decision rule, not a test.
- Global estimators: the `g_*` versions of all of the above, over upper-triangle pairs.
- **gSFC.** Within subject:
  1. log SC (zero rule) is regressed on the geometry design over the used upper-triangle pairs.
  2. FC (Fisher z) is regressed on the same design over all upper-triangle pairs.
  3. Each node's value is the Pearson correlation of its residual rows over the used j≠i, with a t-test on df = k_i − 2.
- **Geometry design** = [1, ns(D), h, h·ns(D)], with h = hemisphere pair.
  - ns(D) is a natural cubic spline with `df` columns: boundary knots at the min/max of the fitted distances and df−1 interior knots at the j/df quantiles (R `ns(df)` placement).
  - It is built from cubic B-splines restricted to the null space of f''(lo) = f''(hi) = 0 and f(lo) = 0, with linear extrapolation. cond([1, B]) < 1e3; the earlier truncated-power construction gave per-node condition numbers around 1e8 (§10).
  - Pre-specified fallback: if fewer than 10·(df+1) between-hemisphere pairs are present, the design drops to [1, ns(D), h]; below 5 such pairs, to [1, ns(D)]. The choice is recorded in `meta`.
- **df default = 5.** Reasons: (i) node-level type-I is flat at 0.047–0.051 for df ∈ {2, 3, 5, 8} in all null cells tested (§5); (ii) power at g = 0.5 plateaus at df ≥ 5 (0.146 / 0.223 / 0.247 / 0.248 for df 2/3/5/8); (iii) df is fixed rather than data-selected, so the estimator can be preregistered.
- **Zero rule** (argument `zero`): `'mask'` (log10 w on w>0, zeros excluded), `'pseudocount'` (log10(w + c), c = ½·min w>0) or `'log1p'` (log(1 + w/s), s = median w>0).
- **Default for gSFC = `'mask'`**, for four reasons:
  - The two all-pairs rules were anti-conservative in §5 (node type-I 0.107–0.17 in S2-G2 and S10 at df ≥ 5; whole-matrix type-I up to 0.57).
  - They depend on an arbitrary constant. This is tested: gSFC with mask is exactly invariant to scaling SC, and log1p is not.
  - Under the all-pairs rules, the per-node correlation is dominated by the existence indicator, whose spatial structure (hubs, homophily) is not removed by a global spline.
  - Existence is the quantity most exposed to distance-dependent tractography error (S11).
  - The cost of masking: the sample is the node's neighbour set, and nodes with k_i < 5 are set to NaN.
- **VR weight→length transform** (`length_transform`): `'inverse'` (pilot), l = 1/(w/max w); or `'neglog'`, l = −log(w/max w/(1+1e-9)). Disconnected pairs are set to 2× the largest finite path length.
  - Communicability is Crofts–Higham, expm(S^{-1/2} W S^{-1/2}), computed by eigendecomposition.
  - Fixed defect: scipy's dense-input `shortest_path` treats near-zero entries (~1e-9, the strongest edge under `neglog`) as missing edges. Paths are now computed on an explicit sparse matrix; a test covers this.
- `SCContext` caches the SC-side quantities for FC-permutation nulls. It checks a SHA-1 fingerprint of (SC, D, hemi_pair) on every use.

**`scfc/nulls.py`**
- `rewire_degree_length(sc, D, rng, n_bins=32, attempts_per_edge=100, clip_range=True, weight_mode='length_rank', strata=None, proposal='targeted')` returns `RewireResult` with the rewired SC, attempts, accepted swaps, accept rate, fraction of edges moved (set-based), KS distance of edge lengths, and the log-weight–length correlation before and after.
- **Exactly preserved** (tested): node degrees, the weight multiset, symmetry, the zero diagonal, the number of edges per length class (×stratum), and no edge outside the observed length range (closed end bins).
- **New targeted MH proposal.** Pick edge (i,j) and l uniformly among nodes in the same length class from i, then a uniform edge (l,k) of l. The Hastings ratio sums the four anchors that can generate the same swap. The pilot's random proposal collapses with fine bins: at 32 bins with hemisphere strata it accepts 0.06 % of attempts and moves 9 % of edges at 100 attempts/edge, against 1.6 % and ~50 % for the targeted proposal.
- **Exact-enumeration check** on a graph with 62 admissible configurations (6000 chains each):
  - The targeted chain is consistent with uniform (χ² p = 0.87).
  - The pilot random-proposal chain is **not** (χ² = 207, df = 61, p = 8e-18). A plausible mechanism, not proven: that chain is symmetric on (graph, stored edge orientation) states rather than on graphs.
  - My first MH version counted only 2 of the 4 paths and also failed this check. It was fixed before any results were produced.
- `weight_mode='length_rank'` re-assigns weights by length rank (Betzel & Bassett 2018 style). It is the default because of §3–§4. `'travel'` is the pilot behaviour.
- `rewire_netneurotools` wraps netneurotools `match_length_degree_distribution`, used only as an external cross-check.
- `edge_shuffle_fc`: the repository null. FC is permuted symmetrically within the SC>0 class and within the SC=0 class.
- `perm_pvalue`: the default two-sided rule is **equal-tail**, 2·min(upper, lower), minimum 2/(P+1). `'two_abs'` (|null| ≥ |obs|, the pilot convention) is kept for diagnosis only; §4 explains why.
- Spatial nulls:
  - Spin: `random_rotations` (Haar), `spin_permutations` (Alexander-Bloch rotations with the right hemisphere reflected across x; Váša greedy or Hungarian re-assignment), and `sphere_centroids_from_vertex_labels`.
  - BrainSMASH (`brainsmash_surrogates`, seeded from the Generator through a local RandomState).
  - Moran spectral randomisation.
  - `map_null_test` / `spin_test` (two-sided Spearman).
  - The netneurotools 0.3.0 `stats` module, which holds its spin generator, does not import under scipy 1.17, so the spin test is implemented here.
  - Sphere coordinates for Schaefer-200 come from projecting the atlas onto the fsaverage5 pial surface (nilearn, nearest-most-frequent), averaging each parcel's vertex sphere coordinates and re-projecting onto the sphere (`scripts/make_schaefer200_geometry.py`; 21–87 vertices per parcel, none missing).

**`scfc/simulate.py`**
- `Geometry`:
  - `make_synthetic_geometry(n)` builds two mirrored ellipsoidal shells with exact sphere coordinates, plus a smooth S-A-like **test axis** (rank of the minimum angular distance to three poles).
  - `geometry_from_arrays` and `geometry_from_atlas` (an adapter for the DATA-track `Atlas`; checked in §8).
- **G1** (pilot):
  - SC follows the EDR rule with exact density (Gumbel top-M); FC is OU with exact discretisation.
  - Options: `interhemi_logit` (between-hemisphere edge penalty), `interhemi_input` (between-hemisphere attenuation of the input kernel, PSD by the Schur product theorem), and `hubs ∈ {iid, spatial, sa}` (log-fitness as iid, as a smooth GRF, or correlated 0.8 with the S-A axis). The last two address pilot limitations 2 and 3.
  - Static kernel FC for S1.
- **G2**:
  - SC grows by Betzel-2016 matching-index growth, P ∝ D^η (m+ε)^γ θ_iθ_j. It is implemented in numba with O(N) updates per edge; a test checks the incremental common-neighbour bookkeeping against A@A.
  - Weights = lognormal × exp(−D/λ_w) × (1+m)^β.
  - FC model `rate_hrf`: Euler–Maruyama with dx = [−x + diag(g)W tanh(x)]dt/τ + spatial noise, canonical double-gamma HRF, TR sampling, i.i.d. measurement noise.
  - FC model `communicability`: Gaussian frames with covariance Σ_geo + diag(√g)K_com diag(√g).
- **G3**: `rewired_sc` (fine-bin, hemisphere-stratified rewiring of supplied SC); `sa_surrogate_fc` (Shinn-2023 SA-λ/SA-∞ target correlation with AR(1) temporal autocorrelation, optionally coupled to the paired SC through g); `matched_negative_control` (real FC with rewired SC; go/no-go item 9); `fit_sa_params`; `lag1_autocorr`. Tested on synthetic inputs only.
- Every generator exposes `g`, with g = 0 meaning no SC→FC dependence. A test checks this as an exact identity for G1, G2-rate, G2-com and G3: with the same random stream, two different SC matrices give identical FC at g = 0.
- **`calibrate()`**:
  - G1 fits density, λ (matching the mean edge length), interhemi_logit (matching the interhemispheric edge fraction) and σ_deg (matching the SD of log degree) by coordinate bisection with common random numbers. λ_w and σ_w come from regressing ln w on D; α, σ_k and interhemi_input from the g = 0 FC kernel.
  - G2 fits η by bisection and γ on a grid (matching the SD of log degree).
  - Tested against known parameters.
- S11 operators: `corrupt_sc` (distance-dependent false positives exp(−D/λ) and false negatives ∝ (D/D_max)^p) and `smooth_fc` (Gaussian kernel at a given FWHM).

**`scfc/benchmark.py`**
- Registry S1–S11 × {G1, G2}, 76 cells. G3 has stand-in cells driven by G1 draws.
  - S10 = spatially organised hubs ('sa', 'spatial').
  - S11 = SC false positives/negatives plus 10 mm FC smoothing.
- Estimator × inference grid: parametric, edge_shuffle, rewire, sign_rule; map-level naive, spin and BrainSMASH tests against the S-A axis, plus GRF targets in S9.
- Map-level FWER metric `map_fwer_any`: BH-any for parametric p; max-T (Westfall–Young, node statistics standardised by their null mean/SD) for permutation nulls.
  - The extra metric is needed because BH-any is unattainable under permutation nulls: with P = 99 the minimum p is 0.01 or 0.02, far above α/N = 0.00025.
- Tidy columns: `scenario, generator, cell, estimator, inference, n_nodes, density, g, rep, metric, value`. `cell` was added because S5 and S10 levels share n_nodes, density and g. `g` is NaN for regional-map cells.
- `summarise` gives the mean, SD, n_reps and MC-SE.
- `certify` implements the pre-specified rule (module docstring; YAML block `certification`). An (estimator, inference) pair is admissible iff, in **every** null cell of every generator:
  - node type-I ∈ [0.025, 0.075];
  - each of map_fwer_any, map_sa_reject_spin and map_sa_reject_smash ∈ [0.025, 0.075];
  - |mean ρ(map, SA)| + 1.96·MC-SE ≤ 0.10.
- Seeds: `default_rng([master_seed, crc32(cell_id), rep])`, independent of order and worker count.
- Resumable shards (cell × rep block, atomic write). YAML configs: `configs/benchmark_v1.yaml` (spec) and `configs/smoke.yaml`.

**Environment.**
- conda env `scfc`, python 3.11.17.
- `locks/conda-linux-64.lock.txt`: explicit, md5-pinned, 83 packages, e.g. numpy 2.4.6, scipy 1.17.1, numba 0.68.0, nilearn 0.14.1, pandas 3.0.6, scikit-learn 1.9.1, statsmodels 0.15.0, pytest 9.1.1.
- `locks/requirements-pip.txt`: the 11 pip-only packages, incl. brainsmash 0.11.0 and netneurotools 0.3.0. `locks/pip-freeze.txt` is the full freeze.
- `pyproject.toml` uses `setuptools.build_meta` with pinned minimum versions; a wheel was built successfully.
- There is no hosted CI. `make test` runs pytest in the locked environment.
- **Lock reproducibility was verified:** a fresh prefix created from the explicit lock plus the pip requirements passed all 60 tests.

## 2. Test results

`python -m pytest -v` in env `scfc` (output: `results/pytest_output.txt` in the tarball): **62 passed, 6 warnings in 36.50s**. Warnings are third-party deprecation notices (brainsmash `row_stack`) and one scipy ConstantInputWarning.

What each group checks:
- **Spline basis:** natural spline space = patsy `cr()` space (equal projection matrices); linear extrapolation outside the boundary knots; exact reproduction of lines; hemisphere-interaction fallback rule.
- **gSFC:**
  - Residuals are orthogonal to both design matrices, and any function inside the geometry space leaves residual < 1e-10.
  - The per-node value and p equal a manual lstsq + `scipy.stats.pearsonr` reference.
  - It is exactly invariant to SC scaling under the mask rule, and not under log1p.
  - With SC = f(D) + noise and FC = f(D) + independent noise, the mean gSFC lies within 3 MC-SE of 0 over 30 replicates, while raw Pearson exceeds 0.2.
- **Partial r and ΔR²:**
  - `partial_corr_distance` equals lstsq residual correlation, and its p equals the statsmodels OLS t-test.
  - `dR2_insample` (linear and spline baselines) equals statsmodels ΔR², and its p equals `compare_f_test`.
  - The default spline baseline (full hemisphere interaction + per-node fallback) equals an SVD fit on patsy `cr()` columns of the same space.
  - The basis has cond < 1e3 for df ∈ {3, 5, 8}.
  - The raw estimators match scipy, including with tied weights.
  - Batched OLS equals per-group `lstsq`, including for rank-deficient groups and PRESS.
- **VR model** (hand-built path graph):
  - SPL = |i−j| exactly, COM = scipy `expm`, `neglog` lengths correct, disconnected pairs = 2·max.
  - An exact linear FC gives adjusted R² = 1.
  - Noisy FC gives `vr_r2` and `vr_dR2_spline` equal to statsmodels `rsquared_adj` / `f_pvalue` / `compare_f_test`.
  - Global estimators match statsmodels/scipy.
- **Monte-Carlo type-I** (S3-like: distance-independent SC, OU g = 0, N = 100, 40 replicates; bound |rate − 0.05| ≤ 3·SE + 0.01). Observed rates:

| estimator | type-I |
|---|---|
| raw_pearson_nonzero | 0.0530 ± 0.0037 |
| raw_spearman_nonzero | 0.0570 ± 0.0035 |
| raw_pearson_all | 0.0437 ± 0.0034 |
| partial_corr_distance | 0.0510 ± 0.0032 |
| gsfc_spline | 0.0533 ± 0.0038 |
| gsfc_spline_log1p | 0.0478 ± 0.0033 |
| dR2_insample | 0.0510 ± 0.0032 |
| vr_dR2_spline | 0.0495 ± 0.0031 |
| vr_r2 (excluded by design) | 1.000 |

`vr_r2`'s F-test includes distance, which FC depends on, so it is not a test of SC.

- **Nulls:**
  - Exact preservation under all 8 combinations of proposal × weight mode × strata.
  - Exact-enumeration uniformity (targeted chain p > 1e-3; random chain p < 1e-6).
  - Determinism given the Generator, and a TypeError for non-Generator input.
  - length_rank keeps the Spearman correlation of weight and length exactly.
  - KS < 0.03 and moved fraction > 0.3 at 32 bins; netneurotools preserves degree.
  - Edge-shuffle preserves the multiset within each class.
  - `perm_pvalue` known values, including the shifted-null case.
  - Rotations are orthogonal with det = 1; spin outputs are true permutations within each hemisphere; the identity rotation gives the identity assignment; the Hungarian cost is ≤ the Váša cost.
  - Sphere centroids are correct on known caps.
  - Moran surrogates preserve the mean and the in-space norm; BrainSMASH is deterministic.
- **Simulate:**
  - Geometry mirror symmetry.
  - G1 population FC at g = 0 equals Σ_geo exactly (Lyapunov closed form); exact-discretisation sample FC → population FC at T = 60000.
  - g = 0 FC is independent of SC (exact identity) for G1/G2-rate/G2-com/G3, and g > 0 FC depends on SC.
  - Exact EDR density; Σ_geo is PSD.
  - G2 growth bookkeeping (C = A@A, degrees); homophily raises clustering; HRF shape.
  - SA fit recovers λ and ∞ exactly; the surrogate FC converges to its target.
  - **G1 calibration recovers known parameters** (density ±0.001, λ ±10 %, λ_w ±10 %, σ_w ±5 %, interhemi_logit ±0.3, σ_deg ±0.15, α ±0.05, σ_k ±10 %, interhemi_input ±0.1), and **G2 calibration recovers η** (±0.4).
  - Corruption is distance-dependent; FWHM → 0 smoothing is the identity.
- **Benchmark:**
  - Registry covers S1–S11 for G1 and G2 with correct null flags.
  - `analyse_rep` is deterministic (identical rows on repeat).
  - Tidy schema and value ranges.
  - Resumability (second run: 0 pending blocks).
  - max-T known values.
  - The certification rule gives the expected verdicts on a constructed summary.

<details><summary>Full list of passing tests</summary>

- `tests/test_benchmark.py::test_registry_covers_s1_to_s11_for_each_generator` PASSED
- `tests/test_benchmark.py::test_analyse_rep_deterministic_and_tidy` PASSED
- `tests/test_benchmark.py::test_maxT_known_values` PASSED
- `tests/test_benchmark.py::test_run_is_resumable_and_summarises` PASSED
- `tests/test_benchmark.py::test_certification_rule_known_verdicts` PASSED
- `tests/test_estimators.py::test_ns_basis_spans_patsy_natural_cubic_space` PASSED
- `tests/test_estimators.py::test_ns_basis_linear_beyond_boundary_and_reproduces_lines` PASSED
- `tests/test_estimators.py::test_geometry_design_interaction_fallback` PASSED
- `tests/test_estimators.py::test_gsfc_residuals_orthogonal_to_basis` PASSED
- `tests/test_estimators.py::test_gsfc_manual_reference` PASSED
- `tests/test_estimators.py::test_gsfc_scale_invariance_mask_vs_log1p` PASSED
- `tests/test_estimators.py::test_gsfc_mean_zero_when_sc_and_fc_are_functions_of_D_plus_independent_noise` PASSED
- `tests/test_estimators.py::test_partial_corr_matches_lstsq_and_statsmodels` PASSED
- `tests/test_estimators.py::test_dR2_insample_matches_statsmodels` PASSED
- `tests/test_estimators.py::test_raw_estimators_match_scipy` PASSED
- `tests/test_estimators.py::test_batched_ols_matches_lstsq` PASSED
- `tests/test_estimators.py::test_path_length_and_communicability_hand_values` PASSED
- `tests/test_estimators.py::test_vr_r2_hand_example_and_statsmodels` PASSED
- `tests/test_estimators.py::test_vr_dR2_spline_matches_statsmodels` PASSED
- `tests/test_estimators.py::test_global_estimators_match_references` PASSED
- `tests/test_estimators.py::test_context_cache_guard` PASSED
- `tests/test_estimators.py::test_transform_sc_zero_rules` PASSED
- `tests/test_estimators.py::test_parametric_type1_distance_independent_sc_g0` PASSED
- `tests/test_estimators.py::test_ns_basis_well_conditioned` PASSED
- `tests/test_estimators.py::test_dR2_spline_full_interaction_matches_wellconditioned_reference` PASSED
- `tests/test_nulls.py::test_rewire_exact_preservation[False-travel-random]` PASSED
- `tests/test_nulls.py::test_rewire_exact_preservation[False-travel-targeted]` PASSED
- `tests/test_nulls.py::test_rewire_exact_preservation[False-length_rank-random]` PASSED
- `tests/test_nulls.py::test_rewire_exact_preservation[False-length_rank-targeted]` PASSED
- `tests/test_nulls.py::test_rewire_exact_preservation[True-travel-random]` PASSED
- `tests/test_nulls.py::test_rewire_exact_preservation[True-travel-targeted]` PASSED
- `tests/test_nulls.py::test_rewire_exact_preservation[True-length_rank-random]` PASSED
- `tests/test_nulls.py::test_rewire_exact_preservation[True-length_rank-targeted]` PASSED
- `tests/test_nulls.py::test_targeted_chain_uniform_over_admissible_graphs` PASSED
- `tests/test_nulls.py::test_rewire_deterministic_given_generator` PASSED
- `tests/test_nulls.py::test_length_rank_preserves_weight_length_rank_relation` PASSED
- `tests/test_nulls.py::test_rewire_fine_bins_length_distribution_close` PASSED
- `tests/test_nulls.py::test_netneurotools_reference_preserves_degree` PASSED
- `tests/test_nulls.py::test_edge_shuffle_fc_properties` PASSED
- `tests/test_nulls.py::test_perm_pvalue_known_values` PASSED
- `tests/test_nulls.py::test_rotations_and_spin_permutations` PASSED
- `tests/test_nulls.py::test_hungarian_cost_not_worse_than_vasa` PASSED
- `tests/test_nulls.py::test_sphere_centroids_from_vertex_labels` PASSED
- `tests/test_nulls.py::test_moran_surrogates_preserve_mean_and_variance` PASSED
- `tests/test_nulls.py::test_brainsmash_deterministic_and_map_tests` PASSED
- `tests/test_simulate.py::test_synthetic_geometry_properties` PASSED
- `tests/test_simulate.py::test_g1_population_fc_equals_input_kernel_at_g0` PASSED
- `tests/test_simulate.py::test_g1_exact_discretisation_moments` PASSED
- `tests/test_simulate.py::test_g0_fc_independent_of_sc[G1]` PASSED
- `tests/test_simulate.py::test_g0_fc_independent_of_sc[G2rate]` PASSED
- `tests/test_simulate.py::test_g0_fc_independent_of_sc[G2com]` PASSED
- `tests/test_simulate.py::test_g0_fc_independent_of_sc[G3]` PASSED
- `tests/test_simulate.py::test_edr_exact_density_and_topology_only` PASSED
- `tests/test_simulate.py::test_input_covariance_psd_and_hemi_attenuation` PASSED
- `tests/test_simulate.py::test_g2_growth_bookkeeping_matches_direct_computation` PASSED
- `tests/test_simulate.py::test_g2_homophily_raises_clustering` PASSED
- `tests/test_simulate.py::test_hrf_shape` PASSED
- `tests/test_simulate.py::test_sa_fit_recovers_parameters` PASSED
- `tests/test_simulate.py::test_g1_calibration_recovers_known_parameters` PASSED
- `tests/test_simulate.py::test_g2_calibration_recovers_eta` PASSED
- `tests/test_simulate.py::test_corruption_is_distance_dependent` PASSED
- `tests/test_simulate.py::test_g_map_and_validation` PASSED
</details>

## 3. Rewiring validation — mechanics (S2, pilot G1 generator)

Design: `scripts/validate_rewiring.py`.
- Generator: G1 pilot parameters (EDR, OU, no hemisphere structure) on Schaefer-200 volumetric centroids. These differ from the pilot's cut coords by 0.12 mm on average and 1.1 mm at most, so the pilot geometry is reproduced.
- Each replicate's SC/FC pair is shared by all configurations (common random numbers); each configuration has its own null stream.
- 80 replicates per cell, P = 39 nulls. The netneurotools reference uses 20 replicates.
- Configurations:
  - `pilot8`: replica of the pilot (random proposal, 8 open-ended bins, weights travel, 200 attempts/edge).
  - `T{nb}`: targeted proposal, closed bins, weights travel.
  - `R{nb}`: targeted proposal, closed bins, length_rank weights.
  - `nnt10`: netneurotools, 10 bins.
- "frac. edges moved" is set-based (edges absent from the rewired set). The pilot's 0.88 counted slot changes.

| config | proposal | bins | end bins | weights | accept rate | frac. edges moved | KS(length) | s / null |
|---|---|---|---|---|---|---|---|---|
| pilot8 | random | 8 | open | travel | 0.0159 | 0.690 | 0.0257 | 0.124 |
| T8 | targeted | 8 | closed | travel | 0.0981 | 0.718 | 0.0235 | 0.169 |
| T16 | targeted | 16 | closed | travel | 0.0478 | 0.708 | 0.0109 | 0.161 |
| T32 | targeted | 32 | closed | travel | 0.0215 | 0.642 | 0.0063 | 0.152 |
| T64 | targeted | 64 | closed | travel | 0.0087 | 0.443 | 0.0040 | 0.155 |
| R8 | targeted | 8 | closed | length_rank | 0.0981 | 0.718 | 0.0235 | 0.158 |
| R16 | targeted | 16 | closed | length_rank | 0.0478 | 0.708 | 0.0109 | 0.151 |
| R32 | targeted | 32 | closed | length_rank | 0.0215 | 0.643 | 0.0063 | 0.146 |
| R64 | targeted | 64 | closed | length_rank | 0.0087 | 0.444 | 0.0040 | 0.147 |
| nnt10 | netneurotools | 10 | — | re-sorted | — | 0.780 | 0.0190 | 0.596 |

## 4. Rewiring validation — type-I / power for n_bins ∈ {8, 16, 32, 64}, and diagnosis of the pilot failures

Two-sided permutation p is shown under both conventions: equal-tail (the new default) and |null| ≥ |obs| (the pilot convention). Reject iff p ≤ 0.05. Values are mean ± MC-SE.

**Whole-matrix (global) estimators, S2 (g = 0, type-I):**

| config | n reps | G Pearson (eq-tail) | G partial (eq-tail) | G gSFC (eq-tail) | G Pearson (|·|) | G partial (|·|) | G gSFC (|·|) |
|---|---|---|---|---|---|---|---|
| pilot8 | 80 | 0.713 ± 0.051 | 1.000 ± 0.000 | 0.013 ± 0.013 | 0.863 ± 0.039 | 0.000 ± 0.000 | 0.025 ± 0.018 |
| T8 | 80 | 0.825 ± 0.043 | 1.000 ± 0.000 | 0.062 ± 0.027 | 0.912 ± 0.032 | 0.000 ± 0.000 | 0.050 ± 0.025 |
| T16 | 80 | 0.125 ± 0.037 | 0.950 ± 0.025 | 0.013 ± 0.012 | 0.188 ± 0.044 | 0.037 ± 0.021 | 0.037 ± 0.021 |
| T32 | 80 | 0.050 ± 0.025 | 0.400 ± 0.055 | 0.050 ± 0.025 | 0.062 ± 0.027 | 0.138 ± 0.039 | 0.037 ± 0.021 |
| T64 | 80 | 0.025 ± 0.018 | 0.113 ± 0.036 | 0.000 ± 0.000 | 0.025 ± 0.018 | 0.062 ± 0.027 | 0.050 ± 0.025 |
| R8 | 80 | 0.025 ± 0.018 | 0.975 ± 0.018 | 0.062 ± 0.027 | 0.050 ± 0.025 | 0.025 ± 0.018 | 0.050 ± 0.025 |
| R16 | 80 | 0.087 ± 0.032 | 0.588 ± 0.055 | 0.037 ± 0.021 | 0.037 ± 0.021 | 0.138 ± 0.039 | 0.050 ± 0.025 |
| R32 | 80 | 0.075 ± 0.030 | 0.138 ± 0.039 | 0.062 ± 0.027 | 0.050 ± 0.025 | 0.113 ± 0.036 | 0.050 ± 0.025 |
| R64 | 80 | 0.013 ± 0.012 | 0.100 ± 0.034 | 0.050 ± 0.025 | 0.025 ± 0.018 | 0.050 ± 0.025 | 0.062 ± 0.027 |
| nnt10 | 20 | 0.200 ± 0.092 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.200 ± 0.092 | 0.000 ± 0.000 | 0.050 ± 0.050 |

**Whole-matrix estimators, S4 (g = 0.5, power):**

| config | n reps | G Pearson (eq-tail) | G partial (eq-tail) | G gSFC (eq-tail) | G Pearson (|·|) | G partial (|·|) | G gSFC (|·|) |
|---|---|---|---|---|---|---|---|
| pilot8 | 80 | 1.000 ± 0.000 | 0.438 ± 0.056 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.000 ± 0.000 | 1.000 ± 0.000 |
| T8 | 80 | 1.000 ± 0.000 | 0.400 ± 0.055 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.450 ± 0.056 | 1.000 ± 0.000 |
| T16 | 80 | 1.000 ± 0.000 | 0.875 ± 0.037 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.925 ± 0.030 | 1.000 ± 0.000 |
| T32 | 80 | 0.988 ± 0.012 | 0.925 ± 0.030 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.975 ± 0.018 | 1.000 ± 0.000 |
| T64 | 80 | 0.938 ± 0.027 | 0.850 ± 0.040 | 0.975 ± 0.018 | 0.963 ± 0.021 | 0.925 ± 0.030 | 0.975 ± 0.018 |
| R8 | 80 | 1.000 ± 0.000 | 0.925 ± 0.030 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.925 ± 0.030 | 1.000 ± 0.000 |
| R16 | 80 | 1.000 ± 0.000 | 0.975 ± 0.018 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.988 ± 0.012 | 1.000 ± 0.000 |
| R32 | 80 | 1.000 ± 0.000 | 0.988 ± 0.012 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| R64 | 80 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| nnt10 | 20 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |

**Regional (node-level) estimators under rewiring (equal-tail p), S2 (type-I):**

| config | n reps | raw Pearson | partial r | D | gSFC |
|---|---|---|---|---|
| pilot8 | 80 | 0.021 ± 0.001 | 0.037 ± 0.001 | 0.035 ± 0.002 |
| T8 | 80 | 0.047 ± 0.002 | 0.049 ± 0.001 | 0.053 ± 0.002 |
| T16 | 80 | 0.037 ± 0.001 | 0.035 ± 0.001 | 0.044 ± 0.002 |
| T32 | 80 | 0.022 ± 0.001 | 0.024 ± 0.001 | 0.032 ± 0.001 |
| T64 | 80 | 0.013 ± 0.001 | 0.016 ± 0.001 | 0.017 ± 0.001 |
| R8 | 80 | 0.049 ± 0.002 | 0.051 ± 0.002 | 0.048 ± 0.002 |
| R16 | 80 | 0.048 ± 0.002 | 0.049 ± 0.002 | 0.052 ± 0.002 |
| R32 | 80 | 0.044 ± 0.002 | 0.046 ± 0.001 | 0.048 ± 0.002 |
| R64 | 80 | 0.040 ± 0.002 | 0.041 ± 0.002 | 0.045 ± 0.002 |
| nnt10 | 20 | 0.045 ± 0.004 | 0.046 ± 0.004 | 0.050 ± 0.004 |

**Regional, S4 (power):**

| config | n reps | raw Pearson | partial r | D | gSFC |
|---|---|---|---|---|
| pilot8 | 80 | 0.037 ± 0.002 | 0.038 ± 0.002 | 0.117 ± 0.004 |
| T8 | 80 | 0.074 ± 0.002 | 0.062 ± 0.002 | 0.211 ± 0.006 |
| T16 | 80 | 0.049 ± 0.002 | 0.054 ± 0.002 | 0.168 ± 0.005 |
| T32 | 80 | 0.027 ± 0.001 | 0.035 ± 0.001 | 0.091 ± 0.003 |
| T64 | 80 | 0.015 ± 0.001 | 0.019 ± 0.001 | 0.031 ± 0.001 |
| R8 | 80 | 0.066 ± 0.002 | 0.069 ± 0.002 | 0.206 ± 0.006 |
| R16 | 80 | 0.065 ± 0.002 | 0.074 ± 0.002 | 0.200 ± 0.005 |
| R32 | 80 | 0.059 ± 0.002 | 0.070 ± 0.002 | 0.184 ± 0.005 |
| R64 | 80 | 0.048 ± 0.001 | 0.060 ± 0.002 | 0.140 ± 0.004 |
| nnt10 | 20 | 0.070 ± 0.003 | 0.081 ± 0.004 | 0.223 ± 0.009 |

**Diagnostics (S2, g = 0; replicate means):**

| config | partial r obs | null mean | null SD | z(obs) | r(log w, D) obs | null | r(FC, D) obs | null | Pearson obs | null mean | null SD |
|---|---|---|---|---|---|---|---|---|---|---|---|
| pilot8 | 0.0023 | 0.0926 | 0.0102 | -9.00 | -0.799 | -0.766 | -0.825 | -0.802 | 0.6598 | 0.6505 | 0.0034 |
| T8 | 0.0023 | 0.0787 | 0.0104 | -7.41 | -0.799 | -0.767 | -0.825 | -0.806 | 0.6598 | 0.6481 | 0.0035 |
| T16 | 0.0023 | 0.0383 | 0.0094 | -3.86 | -0.799 | -0.788 | -0.825 | -0.817 | 0.6598 | 0.6573 | 0.0031 |
| T32 | 0.0023 | 0.0174 | 0.0078 | -1.98 | -0.799 | -0.796 | -0.825 | -0.822 | 0.6598 | 0.6596 | 0.0029 |
| T64 | 0.0023 | 0.0076 | 0.0060 | -0.89 | -0.799 | -0.798 | -0.825 | -0.824 | 0.6598 | 0.6598 | 0.0024 |
| R8 | 0.0023 | 0.0447 | 0.0090 | -4.77 | -0.799 | -0.798 | -0.825 | -0.806 | 0.6598 | 0.6596 | 0.0030 |
| R16 | 0.0023 | 0.0218 | 0.0086 | -2.29 | -0.799 | -0.799 | -0.825 | -0.817 | 0.6598 | 0.6600 | 0.0029 |
| R32 | 0.0023 | 0.0107 | 0.0078 | -1.09 | -0.799 | -0.799 | -0.825 | -0.822 | 0.6598 | 0.6602 | 0.0029 |
| R64 | 0.0023 | 0.0050 | 0.0069 | -0.42 | -0.799 | -0.799 | -0.825 | -0.824 | 0.6598 | 0.6599 | 0.0027 |
| nnt10 | -0.0017 | -0.0025 | 0.0078 | 0.09 | -0.800 | -0.800 | -0.824 | -0.821 | 0.6588 | 0.6558 | 0.0030 |

**Replication of the pilot failures.**
- `pilot8` under the |·| convention gives whole-matrix Pearson type-I **0.863 ± 0.039** (pilot: 0.81 ± 0.04).
- It gives global partial r | linear D **0.000** rejections at g = 0 and at g = 0.5 (pilot: "0 rejections at g ≤ 0.5").

**Diagnosis of the global-partial failure.** It is not a code error: two effects compound.
1. **The rewiring null is not centred where the observed statistic is under H0.**
   - In the EDR generator, log w = noise − D/λ_w is exactly linear in D, so the observed partial r | linear D at g = 0 is ≈ 0 (0.0023).
   - Under `pilot8`, each weight moves to a pair of different length within a coarse, open-ended bin. The log-weight–length correlation weakens from −0.799 to −0.766, and the FC–D correlation over the new edge set from −0.825 to −0.802.
   - Partialling out linear D in the null therefore leaves a geometric residual association. The null partial r is centred at **+0.093 (SD 0.010)**, and the observed value lies **9.0 null-SDs below** it.
   - The same displacement, in the other direction, makes whole-matrix Pearson anti-conservative: observed 0.660 vs null mean 0.651, null SD 0.003, z = 2.76.
2. **The |null| ≥ |obs| two-sided p assumes a null symmetric about 0.**
   - With the null centred at +0.09 and the observed value near 0, every |null| exceeds |obs|, so p = 1 and the test never rejects.
   - At g = 0.5 the observed value (0.096) is still below the null mean (0.118, z = −1.97), giving 0 rejections again.
   - Under the equal-tail rule the same cell shows its real behaviour: **type-I 1.000** at 8 bins. The null is grossly misspecified, not merely low-powered.

**Effect of the fixes.**
- Finer bins shrink the displacement monotonically. The partial-r null mean is 0.079 / 0.038 / 0.017 / 0.008 for travel 8/16/32/64 bins.
- length_rank weights restore the log-weight–length relation exactly (null −0.799 vs observed −0.799 at every bin count). With them, whole-matrix Pearson is within or near [0.025, 0.075] at every bin count (0.025 / 0.087 / 0.075 / 0.013 at 8/16/32/64 bins).
- **Global partial r | linear D is not calibrated under any configuration up to 64 bins** (equal-tail type-I: travel 1.000 / 0.950 / 0.400 / 0.113; length_rank 0.975 / 0.588 / 0.138 / 0.100). Its remaining bias comes from small changes in the length distribution of the edge set, which a linear-in-D adjustment amplifies because FC is nonlinear in D. Recommendation: do not use whole-matrix partial correlation with a rewiring null. Whole-matrix gSFC (spline residualisation) is not anti-conservative in any configuration (type-I 0.000–0.062), but several configurations are below 0.025, so it is not shown to be calibrated.
- **Regional** estimators under length_rank rewiring at 8–32 bins have node type-I 0.044–0.052. With travel weights at 32–64 bins they are conservative (0.013–0.032), and power drops with the moved fraction (gSFC 0.211 → 0.031 from T8 to T64).
- **Chosen default:** `weight_mode='length_rank'`, `n_bins=32`, targeted proposal, closed bins, hemisphere strata (v1 YAML).
- These are provisional at 80 replicates. Whole-matrix MC-SE is about 0.025–0.04, too coarse to separate 0.05 from 0.075. The v1 run (200 replicates, P = 99) must re-confirm the choice in S1–S2 before use, as the go/no-go spec requires.

## 5. gSFC sensitivity: spline df × zero rule (parametric p; 60 replicates; provisional)

Setup: `scripts/gsfc_sensitivity.py` with v1 base parameters (hemisphere structure on) and Schaefer-200 geometry. The first four cells are nulls (g = 0); S4 is power at g = 0.5.

**Node-level rejection rate:**

| zero rule | df | S2_G1_g0.00 | S2_G2_g0.00 | S10_G1_hubs_sa_g0.00 | S11_G1_corrupt_g0.00 | S4_G1_g0.50 |
|---|---|---|---|---|---|---|
| log1p | 2 | 0.450 ± 0.005 | 0.309 ± 0.006 | 0.351 ± 0.008 | 0.473 ± 0.005 | 0.797 ± 0.008 |
| log1p | 3 | 0.102 ± 0.003 | 0.118 ± 0.003 | 0.178 ± 0.004 | 0.126 ± 0.003 | 0.576 ± 0.013 |
| log1p | 5 | 0.053 ± 0.002 | 0.109 ± 0.003 | 0.155 ± 0.005 | 0.074 ± 0.003 | 0.511 ± 0.015 |
| log1p | 8 | 0.051 ± 0.002 | 0.107 ± 0.003 | 0.154 ± 0.005 | 0.073 ± 0.002 | 0.506 ± 0.015 |
| mask | 2 | 0.050 ± 0.002 | 0.048 ± 0.002 | 0.048 ± 0.002 | 0.049 ± 0.002 | 0.146 ± 0.004 |
| mask | 3 | 0.049 ± 0.002 | 0.048 ± 0.002 | 0.050 ± 0.002 | 0.048 ± 0.002 | 0.223 ± 0.007 |
| mask | 5 | 0.049 ± 0.002 | 0.050 ± 0.002 | 0.050 ± 0.002 | 0.047 ± 0.002 | 0.247 ± 0.008 |
| mask | 8 | 0.049 ± 0.002 | 0.050 ± 0.002 | 0.051 ± 0.002 | 0.048 ± 0.002 | 0.248 ± 0.008 |
| pseudocount | 2 | 0.150 ± 0.004 | 0.188 ± 0.005 | 0.214 ± 0.005 | 0.174 ± 0.004 | 0.368 ± 0.008 |
| pseudocount | 3 | 0.065 ± 0.002 | 0.155 ± 0.004 | 0.178 ± 0.005 | 0.074 ± 0.002 | 0.270 ± 0.008 |
| pseudocount | 5 | 0.050 ± 0.002 | 0.151 ± 0.005 | 0.171 ± 0.005 | 0.057 ± 0.002 | 0.261 ± 0.009 |
| pseudocount | 8 | 0.050 ± 0.002 | 0.150 ± 0.005 | 0.171 ± 0.005 | 0.057 ± 0.002 | 0.263 ± 0.009 |

**ρ(g = 0 gSFC map, S-A axis):**

| zero rule | df | S2_G1_g0.00 | S2_G2_g0.00 | S10_G1_hubs_sa_g0.00 | S11_G1_corrupt_g0.00 | S4_G1_g0.50 |
|---|---|---|---|---|---|---|
| log1p | 2 | 0.002 ± 0.009 | 0.008 ± 0.012 | 0.229 ± 0.010 | -0.010 ± 0.009 | -0.024 ± 0.010 |
| log1p | 3 | 0.002 ± 0.010 | 0.014 ± 0.012 | 0.061 ± 0.010 | -0.005 ± 0.009 | -0.040 ± 0.010 |
| log1p | 5 | -0.006 ± 0.010 | -0.001 ± 0.012 | -0.004 ± 0.011 | 0.003 ± 0.009 | -0.048 ± 0.009 |
| log1p | 8 | -0.007 ± 0.010 | -0.003 ± 0.012 | -0.005 ± 0.010 | 0.006 ± 0.009 | -0.049 ± 0.009 |
| mask | 2 | 0.013 ± 0.008 | 0.018 ± 0.011 | -0.004 ± 0.011 | 0.016 ± 0.010 | 0.003 ± 0.010 |
| mask | 3 | 0.013 ± 0.010 | 0.016 ± 0.010 | -0.006 ± 0.010 | 0.010 ± 0.008 | -0.009 ± 0.010 |
| mask | 5 | 0.009 ± 0.010 | 0.015 ± 0.010 | -0.011 ± 0.009 | -0.004 ± 0.008 | -0.016 ± 0.011 |
| mask | 8 | 0.008 ± 0.010 | 0.015 ± 0.010 | -0.009 ± 0.009 | -0.007 ± 0.008 | -0.018 ± 0.011 |
| pseudocount | 2 | -0.001 ± 0.009 | 0.060 ± 0.012 | 0.145 ± 0.009 | -0.013 ± 0.010 | -0.021 ± 0.009 |
| pseudocount | 3 | -0.008 ± 0.009 | 0.028 ± 0.012 | 0.052 ± 0.010 | -0.007 ± 0.010 | -0.032 ± 0.010 |
| pseudocount | 5 | -0.018 ± 0.010 | 0.003 ± 0.012 | 0.001 ± 0.011 | -0.001 ± 0.009 | -0.041 ± 0.010 |
| pseudocount | 8 | -0.018 ± 0.010 | 0.000 ± 0.012 | 0.003 ± 0.011 | 0.001 ± 0.010 | -0.042 ± 0.010 |

**Whole-matrix gSFC rejection (df = 5):**

| zero rule | df | S2_G1_g0.00 | S2_G2_g0.00 | S10_G1_hubs_sa_g0.00 | S11_G1_corrupt_g0.00 | S4_G1_g0.50 |
|---|---|---|---|---|---|---|
| log1p | 5 | 0.033 ± 0.023 | 0.250 ± 0.056 | 0.417 ± 0.064 | 0.100 ± 0.039 | 1.000 ± 0.000 |
| mask | 5 | 0.067 ± 0.032 | 0.100 ± 0.039 | 0.050 ± 0.028 | 0.050 ± 0.028 | 1.000 ± 0.000 |
| pseudocount | 5 | 0.050 ± 0.028 | 0.317 ± 0.061 | 0.567 ± 0.065 | 0.050 ± 0.028 | 1.000 ± 0.000 |

Conclusions:
- `mask` is calibrated at every df in every null cell tested, and its maps show no S-A association (|ρ| ≤ 0.018).
- `log1p` and `pseudocount` are anti-conservative wherever the existence pattern has spatial structure that a global spline does not remove (G2 homophily, S10 hubs). With df = 2 they also produce S-A-correlated g = 0 maps under S-A-aligned hubs (ρ = 0.229 / 0.145).
- Defaults: `zero='mask'`, `df=5`. The power figure (0.247 at g = 0.5) is specific to this generator. As in the pilot, the estimate is attenuated by finite T and depends on density and node count.

## 6. Smoke run (harness check; not evidence)

- Command: `python -m scfc.benchmark configs/smoke.yaml --workers 11`.
- Scope: S2, S4, S9, S10, S11 × G1, G2 = 26 cells × 3 replicates; P = 39 edge-shuffle and 39 rewiring nulls; 199 spin and 199 BrainSMASH surrogates of the S-A axis.
- Wall time **187 s** (limit 20 min). Log: `26 cells, 78 pending blocks`.
- Output: the tidy table (19212 rows, required columns plus `cell`, no NaN values), `summary.csv` (MC-SE) and `certification.csv`. A re-run reported 0 pending blocks, so the run is resumable.
- Mean time per replicate: G1 28.7 s, G2 21.3 s. Mean fraction of edges moved by 32-bin stratified length_rank rewiring: G1 0.435, G2 **0.169** (see limitations).
- Certification: 0 of 30 (estimator, inference) pairs admissible. This is expected and uninformative at 3 replicates, since binary map-level rates can only be 0, ⅓, ⅔ or 1 and the S-A bound's MC-SE is large.
- Node-level rejection rates (3 replicates; illustrative only):

| estimator | inference | S10_G1_hubs_sa_g0.00 | S2_G1_g0.00 | S2_G2_g0.00 | S4_G1_g0.50 |
|---|---|---|---|---|---|
| dR2_cv | edge_shuffle | 0.020 | 0.010 | 0.019 | 0.008 |
| dR2_cv | rewire | 0.058 | 0.043 | 0.036 | 0.072 |
| dR2_cv | sign_rule | 0.234 | 0.202 | 0.220 | 0.287 |
| dR2_insample | edge_shuffle | 0.002 | 0.002 | 0.004 | 0.000 |
| dR2_insample | parametric | 0.056 | 0.042 | 0.062 | 0.097 |
| dR2_insample | rewire | 0.074 | 0.042 | 0.043 | 0.080 |
| gsfc_spline | edge_shuffle | 0.056 | 0.053 | 0.073 | 0.252 |
| gsfc_spline | parametric | 0.062 | 0.050 | 0.054 | 0.283 |
| gsfc_spline | rewire | 0.058 | 0.038 | 0.040 | 0.205 |
| gsfc_spline_log1p | edge_shuffle | 0.580 | 0.732 | 0.498 | 0.242 |
| gsfc_spline_log1p | parametric | 0.150 | 0.048 | 0.120 | 0.548 |
| gsfc_spline_log1p | rewire | 0.030 | 0.028 | 0.025 | 0.290 |
| partial_corr_distance | edge_shuffle | 0.060 | 0.045 | 0.059 | 0.085 |
| partial_corr_distance | parametric | 0.056 | 0.042 | 0.062 | 0.097 |
| partial_corr_distance | rewire | 0.041 | 0.052 | 0.043 | 0.090 |
| raw_pearson_all | edge_shuffle | 0.397 | 0.195 | 0.280 | 0.227 |
| raw_pearson_all | parametric | 0.902 | 0.998 | 0.928 | 1.000 |
| raw_pearson_all | rewire | 0.025 | 0.027 | 0.018 | 0.028 |
| raw_pearson_nonzero | edge_shuffle | 0.820 | 0.973 | 0.872 | 0.980 |
| raw_pearson_nonzero | parametric | 0.849 | 0.985 | 0.902 | 0.995 |
| raw_pearson_nonzero | rewire | 0.049 | 0.040 | 0.055 | 0.057 |
| raw_spearman_nonzero | edge_shuffle | 0.785 | 0.952 | 0.835 | 0.970 |
| raw_spearman_nonzero | parametric | 0.829 | 0.980 | 0.891 | 0.990 |
| raw_spearman_nonzero | rewire | 0.051 | 0.040 | 0.038 | 0.055 |
| vr_dR2_spline | edge_shuffle | 0.000 | 0.000 | 0.003 | 0.000 |
| vr_dR2_spline | parametric | 0.183 | 0.242 | 0.092 | 0.588 |
| vr_dR2_spline | rewire | 0.047 | 0.063 | 0.070 | 0.232 |
| vr_r2 | edge_shuffle | 1.000 | 1.000 | 0.962 | 1.000 |
| vr_r2 | parametric | 1.000 | 1.000 | 0.998 | 1.000 |
| vr_r2 | rewire | 0.033 | 0.037 | 0.052 | 0.143 |

The pattern matches the pilot: `raw_pearson_nonzero`, `raw_spearman_nonzero` and `vr_r2` reject at g = 0 under parametric and edge-shuffle inference (0.78–1.00), and `raw_pearson_all` under parametric p (0.90–1.00; 0.20–0.40 under edge shuffle); `vr_dR2_spline` parametric is 0.09–0.24; gSFC (mask), partial r and the rewiring-based rows sit near 0.02–0.07. This is **not** a certification result.

## 7. Compute estimate for benchmark v1 (not run)

- At P = 39 + 39 the smoke run took about 29 s per G1 replicate and 21 s per G2 replicate. Null cost scales roughly linearly with P.
- So v1 (P = 99 + 99) needs about 55–75 s per replicate. Over 76 cells × 200 replicates that is about 0.8–1.1 × 10⁶ CPU-s, roughly 21–28 h on 11 cores.
- Cost is dominated by `dR2_cv` and `vr_dR2_spline` inside the null loops. `inference_skip` can drop them from specific nulls if needed.

## 8. Interface check with the DATA track

- The DATA-track tarball (`scfc_data_layer.tar.gz`) was extracted into a scratch merge with this package: `atlas.py`, `geometry.py`, `data/`.
- `geometry_from_atlas(get_atlas('schaefer200'))` works and uses `scfc.geometry.euclidean` / `hemi_pair`.
- Labels and hemispheres match `configs/schaefer200_geometry.npz` exactly. The DATA-track 2 mm centroids differ from my 1 mm centroids by 0.09 mm on average (0.72 mm at most).
- `benchmark.get_geometry(source='atlas')` takes sphere coordinates from the npz after checking label order. `Atlas.centroids_fsaverage5` holds surface coordinates, not sphere coordinates, so it cannot drive the spin test.
- Both tracks set `scfc/__init__.py` to `__version__ = "0.2.0.dev0"`; the DATA-track file (with docstring) should win the merge.
- Old repository modules → `legacy/`: only a README placeholder is included. The move is done on the repository clone, which this track did not touch.

## 9. Known limitations

1. **No calibration to real data yet.** The `calibrate()` functions are tested only on synthetic data with known parameters. Benchmark-v1 parameters marked CALIBRATE in the YAML are placeholders.
2. **The S-A axis is a placeholder** (Yeo-7 rank for Schaefer-200; a pole-distance axis for synthetic geometry). Pilot limitation 4 stays open until the DATA track supplies the Sydnor-2021 axis.
3. **Rewiring on clustered SC moves few edges:** 17 % for G2 at 32 bins with hemisphere strata, against 44 % for G1. A rewiring null that barely moves edges stays close to the observed SC and loses power. v1 must report `frac_moved` per cell. Fine-bin rewiring of real SC (G3, negative control) must be checked the same way.
4. **The gSFC parametric p** ignores dependence across targets j. It was calibrated in every generator tested here, but G1/G2 SC weight residuals are i.i.d. given geometry. Spatially autocorrelated weight residuals (e.g. tractography bundles) are not yet simulated; this is the main untested threat to the masked estimator.
5. **Whole-matrix partial r | linear D under rewiring is invalid at all tested bin counts.** Whole-matrix gSFC under rewiring ranged 0.000–0.062 (80 replicates; MC-SE ≈ 0.02), so it is not shown to be anti-conservative, but calibration is not established.
6. **The pilot random-proposal chain is non-uniform.** This was shown on one 62-graph exact-enumeration example, which is not a general proof; the mechanism is a hypothesis. The targeted chain passed on two examples.
7. **G2 `rate_hrf` has no closed-form population FC** (`fc_pop = None`), so attenuation relative to T → ∞ can be computed only for G1 and G2-communicability.
8. **Per-node spline-baseline ΔR²** (`dR2_insample(baseline='spline')`) remains numerically fragile at a minority of nodes, even after the basis and per-node-fallback fixes (§10). When a node's neighbour distances cover only part of the global knot range, some spline directions have relative singular values between 1e-12 and 1e-8. Its F-test df then depends on the rank tolerance: results are stable for tolerances from about 7e-15 to 1e-12, but differ by up to Δp = 0.66 at 1e-8. It is not a recommended estimator, and no reported result uses it. `vr_dR2_spline` (all 199 targets) is not affected.
9. **`dR2_cv` has no calibrated test.** Its permutation p-values are produced by the harness but were not validated here.
10. **No geodesic distance and no edge-length (tractography) matrix** is used by any estimator yet. The `gd` / `length` fields exist in the contract but are unused.
11. **netneurotools 0.3.0 `stats` is incompatible with scipy 1.17.** The spin test is in-house and tested for its properties, but not compared numerically with netneurotools/neuromaps.
12. The S9 GRF-target BrainSMASH surrogates use 199 maps per replicate in v1 (49 in the smoke run).

## 10. Post-review correction (reviewer finding 8a6d1c0c, addressed)

**Finding.** After the batched-OLS rewrite, `dR2_insample(baseline='spline')` drifted from its pre-refactor values (Δp up to 0.02), and this was not investigated.

**Investigation.**
- ΔR² depends only on the column space of each design, so I compared against a well-conditioned basis of the same space (patsy `cr()` columns, SVD fit).
- With the original truncated-power basis, the per-node design (df = 5, full hemisphere interaction forced on every node) had median cond 1e8. Its numerical rank disagreed with the reference at 37/200 nodes.
- Error against the reference: up to Δp = 0.043 for the shipped SVD code, and up to 0.66 for both the old `pinv` path and statsmodels on the same columns. The old reference was therefore not the correct one either, and the earlier statsmodels agreement test (df = 3, no interaction) did not cover this case.

**Fixes.**
1. `ns_basis` now uses constrained B-splines, spanning the same function space (patsy-equivalence test still passes) with cond < 1e3.
2. `dR2_insample(baseline='spline')` applies the pre-specified hemisphere-interaction fallback **per node**, dropping the h·ns(D)/h columns by exact zeroing. Most nodes have few between-hemisphere neighbours (187/200 'none' in the check).
3. After both fixes the shipped values match the reference at tolerance 1e-12 (Δp ≤ 7e-8, two seeds). The new regression test is `test_dR2_spline_full_interaction_matches_wellconditioned_reference`.

**Impact on reported results: none.**
- gSFC (regional and global), `vr_dR2_spline`, `g_dR2_insample` and `g_vr_dR2_spline` changed by ≤ 3.4e-12 in value and ≤ 1.1e-9 in p across 12 test datasets.
- `dR2_insample` with its default linear baseline is unaffected.
- The validation (§3–4), sensitivity (§5) and smoke (§6) runs never used the spline-baseline ΔR², so they were not re-run.
- All 62 tests pass in env `scfc` and again in a fresh environment built from the explicit lock.

**Residual issue:** limitation 8.

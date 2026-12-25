> Status: historical, EXPLORATORY exploration-split report. Last verified: 2026-12-25 (classification only, analysis not rerun). Owner: the frozen plan `docs/analysis_plan_v1.md` and `confirmatory_results*/` for confirmatory claims. Pipeline checks on 10 plus 10 exploration subjects, not findings. The firewall incident it raises was decided in `docs/decisions/2026-10-21_firewall_incident_domhof001.md`.

# Empirical pipeline — exploration run report (EXPLORATORY)

**Everything in this document is EXPLORATORY.** It covers the exploration split only: 10 MICA-MICs and 10 Domhof
HCP subjects at Schaefer-200. The numbers are pipeline checks, not findings, and must not be cited as evidence for
or against the preregistered hypothesis. No confirmatory subject was loaded or downloaded, and
`SCFC_CONFIRMATORY_UNLOCK` was never set (the provenance logs in `exploration_results/provenance_*.jsonl` record
`partition: exploration` for every load).

## 0. Firewall incident found on input (action needed by the lead)

The exploration data artifact `scfc_exploration_data_s200.tar.gz` (v63a2370d) contains **Domhof subject 001**:
`Counts.csv`, `Lengths.csv` and five FC files. According to `split_manifest.json`, subject 001 is **confirmatory**.
It is not listed in `exploration_sha256.csv` or `provenance_downloads.jsonl`. I deleted these files from my
workspace copy without opening them. The scfc loaders would refuse to read the subject anyway (firewall). The
artifact itself is unchanged and should be rebuilt without 001; whether this counts as a firewall breach (file
presence vs access) should be recorded in the preregistration.

## 1. What was built

| file | content |
|---|---|
| `scfc/empirical.py` | `length_binned_weight_permutation` (with optional strength-preserving annealing), `edge_classes`, `count_changed`, `random_derangement`, `fisher_z`, `bh_fdr`, `group_node_stats`, `SpatialNullTester` (precomputed-rank spin/BrainSMASH tests of a map against fixed target surrogates; equals `scfc.nulls.map_null_test`), `bootstrap_rho` (subject bootstrap, BCa via scipy + percentile), `heldout_delta_r2` |
| `scripts/run_empirical.py` | config-driven pipeline (`--only real \| nc \| all \| subjp`) |
| `scripts/qc_empirical.py` | QC metrics + pre-specified exclusion rule qc-rule-v1 (see `qc_report.md`) |
| `scripts/sensitivity_empirical.py` | pre-specified sensitivity analyses: s1 drop flagged subjects; s2 MICA T truncation |
| `scripts/figures/make_{f1_empirical,qc_figures,nc_figure}.py` | figures |
| `configs/empirical_exploration.yaml` | exploration run (label EXPLORATORY) |
| `configs/empirical_confirmatory_TEMPLATE.yaml` | frozen confirmatory run. Differs from the exploration config only in label, subjects, K (1000), n_boot (10000), output/cache paths, and `primary_estimator: __SET_AFTER_BENCHMARK_V1_CERTIFICATION__`; this equality is checked by a test. The script refuses to run while the placeholder is present, refuses subjects `confirmatory` unless the label is CONFIRMATORY, and refuses without `SCFC_CONFIRMATORY_UNLOCK` |
| `configs/schaefer200_sa_axis.csv` | copy of the S-A axis artifact; sha256 is checked at run time |
| `configs/schaefer200_fsaverage5_vertex_index.npz` | fsaverage5 vertex → canonical node index, from the CBIG Schaefer2018 200-parcel 7-network fsaverage5 `.annot` (CBIG tag v0.14.3, the same source nilearn uses for the volume; no new licence). All 200 parcels are present; 91.5 % of vertices are labelled, the rest is medial wall |
| `tests/test_empirical.py` | 14 tests. The full suite passed: **127 passed** (113 previous + 14 new), `pytest -q` in env `scfc`, 84 s |

Tests of the weight null:
- The binary graph is unchanged exactly.
- The weight multiset of every (distance bin × hemisphere-pair) class is unchanged exactly.
- The matrix stays symmetric with a zero diagonal.
- Classes never mix strata.
- The result is deterministic given the Generator.
- The strength variant reduces the strength error at least 5-fold and reaches r(strength) > 0.98.
- A planted node-specific weight effect is removed.

Other tests:
- BH equals statsmodels.
- The group t-test equals scipy.
- `SpatialNullTester` equals the reference, including the NaN path.
- The BCa interval contains the point estimate.
- Held-out ΔR² is ≈ 0 when FC does not depend on SC and > 0.05 when it does.
- Config validation, including the placeholder refusal.
- The subject-map and group pipeline run on synthetic data.

## 2. Pipeline as run

Common settings:
- Geometry: `scfc.atlas` Schaefer-200 volumetric 2 mm MNI centroids → Euclidean D, plus the hemisphere-pair
  indicator, for both datasets. These are group-level centroids, an approximation that the README_data §5 quantifies.
- Estimators (per subject): `raw_pearson_nonzero`, `raw_spearman_nonzero`, `partial_corr_distance`,
  `gsfc_spline` (df = 5, zero = mask), `vr_r2`, `vr_dR2_spline` (df = 5). All use package defaults otherwise.
- Domhof FC = the `concatenated` file.

Per-subject p:
- Parametric t-test p is reported for the four correlation-type estimators, labelled `parametric_uncertified`.
- No parametric p is reported for `vr_r2` (its F includes distance) or `vr_dR2_spline` (its F was invalid in the
  pilot).
- Additionally, a per-node permutation p from the weight-permutation null: equal-tail, P = K = 200, minimum
  attainable p = 0.00995.

Group level:
- Per-node mean on the Fisher-z scale for correlation estimators; arithmetic mean for the two VR estimators
  (declared in the config).
- One-sample t across subjects, then BH-FDR over 200 nodes.
- Spearman ρ(group map, S-A axis), tested against 10,000 Váša spins, 10,000 Hungarian spins and 10,000 BrainSMASH
  surrogates of the S-A axis. Spins use fsaverage5 sphere centroids; BrainSMASH runs on whole-brain Euclidean D.
- Subject bootstrap: B = 2000, BCa and percentile.

Held-out ΔR²:
- Leave-one-subject-out. FC (Fisher z) ~ [1, ns(D), h, h·ns(D)] vs the same + log10 SC, on pairs with SC > 0.
- Reported for both `center = none` (as specified) and `center = subject` (added, see §6).

Negative controls (K = 200 each, both datasets):
- `weightperm`: within (32 quantile distance bins per hemisphere-pair stratum) weight permutation.
- `weightperm_strength`: the same, then 50 within-class swap attempts per edge by simulated annealing towards the
  observed node strengths.
- `rewire_binary`: `scfc.nulls.rewire_degree_length` with 32 bins, hemisphere strata, the targeted MH proposal,
  100 attempts per edge and length_rank weights.
- `mismatch`: a random derangement of subjects within the dataset, so subject i's FC is paired with subject j's SC.

Each rep reruns the whole group pipeline (maps → group stats → spin/SMASH tests → held-out ΔR²).

Workers: 3 processes (`ProcessPoolExecutor`), with BLAS/numba threads = 1.

Determinism: re-running the weightperm null in a separate process (`--only subjp`) reproduced all 2400 rep rows
exactly (max |Δρ| = 0, max |Δp| = 0).

## 3. Null-SC diagnostics on the real exploration SC (how much each null changes)

Averages over K = 200 reps × 10 subjects (`exploration_results/null_sc_diagnostics.csv`):

| dataset | null | frac_weight_changed | frac_binary_moved_mean | frac_binary_moved_max | corr_logw_orig | strength_corr | strength_rel_err | accept_rate | min_class_size |
|---|---|---|---|---|---|---|---|---|---|
| domhof-ebrains | rewire_binary | 0.737 | 0.055 | 0.078 | 0.521 | 0.792 | 0.245 | 0.001 | nan |
| domhof-ebrains | weightperm | 0.956 | 0.000 | 0.000 | 0.396 | -0.169 | 0.555 | nan | 191.000 |
| domhof-ebrains | weightperm_strength | 0.955 | 0.000 | 0.000 | 0.449 | 1.000 | 0.001 | nan | 191.000 |
| mica-mics | rewire_binary | 0.373 | 0.009 | 0.053 | 0.778 | 0.967 | 0.091 | 0.000 | nan |
| mica-mics | weightperm | 0.997 | 0.000 | 0.000 | 0.417 | -0.201 | 0.561 | nan | 208.000 |
| mica-mics | weightperm_strength | 0.996 | 0.000 | 0.000 | 0.463 | 1.000 | 0.002 | nan | 208.000 |

Per-subject fraction of binary edges moved by `rewire_binary` (mean over 200 reps):

| dataset | subject | frac_binary_moved |
|---|---|---|
| domhof-ebrains | 000 | 0.055 |
| domhof-ebrains | 052 | 0.037 |
| domhof-ebrains | 057 | 0.055 |
| domhof-ebrains | 059 | 0.052 |
| domhof-ebrains | 062 | 0.044 |
| domhof-ebrains | 104 | 0.074 |
| domhof-ebrains | 124 | 0.062 |
| domhof-ebrains | 132 | 0.070 |
| domhof-ebrains | 154 | 0.041 |
| domhof-ebrains | 187 | 0.059 |
| mica-mics | HC001 | 0.003 |
| mica-mics | HC002 | 0.001 |
| mica-mics | HC006 | 0.012 |
| mica-mics | HC007 | 0.007 |
| mica-mics | HC012 | 0.002 |
| mica-mics | HC024 | 0.006 |
| mica-mics | HC026 | 0.049 |
| mica-mics | HC036 | 0.002 |
| mica-mics | HC038 | 0.002 |
| mica-mics | HC047 | 0.003 |

Reading:
- **Binary degree + length rewiring is nearly degenerate at this density.** In MICA it moves 0.1–1.2 % of edges
  (HC026, the sparsest subject, 4.9 %), with an acceptance rate of 0.01 %. In Domhof it moves 3.7–7.4 %.
- The weights it does change (37 % of MICA edges, 74 % of Domhof edges) change because the length_rank weight
  reassignment re-sorts weights among edges. The real weight pattern is largely retained: r(log w, original) =
  0.78 in MICA.
- It is therefore **not a null** of SC → FC dependence here, and its results below must not be read as
  type-I rates.
- The weight-permutation nulls change the value of 99.7 % (MICA) and 95.6 % (Domhof) of edge weights; the
  remainder are ties. They leave the binary graph untouched, and r(log w, original) = 0.40–0.46.
- The pure permutation destroys node strength (r(strength) = −0.20 MICA, −0.17 Domhof). The annealed variant
  restores it to r ≥ 0.9965, with a mean relative error of 0.1–0.3 % (max 3.9 %), while keeping every class
  multiset exact.

## 4. Real data (EXPLORATORY pipeline check)

Group ρ(map, S-A axis). Low S-A rank = sensorimotor, so negative ρ means higher values toward the sensorimotor end:

| dataset | estimator | rho | p_spin_vasa | p_spin_hungarian | p_smash | boot_bca_lo | boot_bca_hi | boot_pct_lo | boot_pct_hi | n_sig_fdr |
|---|---|---|---|---|---|---|---|---|---|---|
| MICA | raw_pearson_nonzero | -0.156 | 0.519 | 0.564 | 0.328 | -0.313 | 0.005 | -0.310 | 0.008 | 197 |
| MICA | raw_spearman_nonzero | -0.053 | 0.855 | 0.864 | 0.766 | -0.218 | 0.106 | -0.225 | 0.101 | 194 |
| MICA | partial_corr_distance | 0.449 | 0.002 | 0.009 | 0.000 | 0.388 | 0.519 | 0.339 | 0.496 | 148 |
| MICA | gsfc_spline | 0.293 | 0.064 | 0.094 | 0.026 | 0.190 | 0.389 | 0.105 | 0.357 | 167 |
| MICA | vr_r2 | -0.469 | 0.010 | 0.032 | 0.007 | -0.569 | -0.370 | -0.558 | -0.357 | 199 |
| MICA | vr_dR2_spline | 0.381 | 0.005 | 0.010 | 0.005 | 0.290 | 0.487 | 0.204 | 0.449 | 177 |
| Domhof | raw_pearson_nonzero | -0.476 | 0.003 | 0.009 | 0.004 | -0.578 | -0.375 | -0.559 | -0.332 | 192 |
| Domhof | raw_spearman_nonzero | -0.421 | 0.014 | 0.027 | 0.010 | -0.523 | -0.297 | -0.511 | -0.263 | 189 |
| Domhof | partial_corr_distance | 0.449 | 0.005 | 0.017 | 0.002 | 0.373 | 0.549 | 0.347 | 0.527 | 175 |
| Domhof | gsfc_spline | 0.136 | 0.569 | 0.603 | 0.332 | 0.030 | 0.303 | 0.008 | 0.266 | 170 |
| Domhof | vr_r2 | -0.605 | 0.000 | 0.001 | 0.001 | -0.675 | -0.553 | -0.659 | -0.540 | 195 |
| Domhof | vr_dR2_spline | 0.492 | 0.000 | 0.000 | 0.000 | 0.408 | 0.578 | 0.335 | 0.551 | 145 |

Reading (pipeline check only):
- Raw estimators give negative ρ: −0.16 / −0.05 in MICA and −0.48 / −0.42 in Domhof.
- gSFC gives positive ρ: 0.293 in MICA (spin Váša p = 0.064, BrainSMASH p = 0.026) and 0.136 in Domhof (p = 0.57 /
  0.33).
- The sign of the gSFC–S-A association is opposite to the raw one in both exploration sets. The preregistered
  hypothesis specifies "sign as in the raw gradient". This exploratory sign difference must not alter that
  pre-specification. It is flagged here so that the lead can decide, before unlock, whether the hypothesis
  wording needs a one- vs two-sided clarification; it is already two-sided.
- The BCa and percentile intervals differ (e.g. MICA gSFC BCa [0.190, 0.389] vs percentile [0.105, 0.357]).
  Resampling subjects with replacement duplicates subjects, which makes the resampled group map noisier and pulls
  ρ towards 0; a test documents this. **Recommendation: pre-register BCa** as the reported interval.

Held-out-subject global ΔR² (descriptive; `full` interaction; mean over held-out subjects), with the
negative-control means below it:

| dataset | center | r2_geo_mean | r2_geo_logsc_mean | delta_r2_mean | delta_r2_min | delta_r2_max |
|---|---|---|---|---|---|---|
| domhof-ebrains | none | -0.105 | -0.083 | 0.022 | 0.007 | 0.040 |
| domhof-ebrains | subject | 0.075 | 0.098 | 0.023 | 0.008 | 0.036 |
| mica-mics | none | -0.278 | -0.271 | 0.007 | -0.057 | 0.027 |
| mica-mics | subject | 0.138 | 0.158 | 0.020 | 0.001 | 0.033 |

| dataset | null | heldout_dr2_none_null_mean | heldout_dr2_subject_null_mean |
|---|---|---|---|
| mica-mics | weightperm | 0.001 | -0.000 |
| domhof-ebrains | weightperm | -0.000 | 0.000 |
| mica-mics | weightperm_strength | -0.000 | 0.000 |
| domhof-ebrains | weightperm_strength | 0.000 | 0.001 |
| mica-mics | rewire_binary | 0.000 | 0.008 |
| domhof-ebrains | rewire_binary | 0.002 | 0.002 |
| mica-mics | mismatch | 0.017 | 0.017 |
| domhof-ebrains | mismatch | 0.018 | 0.019 |

- With `center = none` (as specified), R² is negative for several held-out subjects (MICA min −1.68): the pooled
  intercept mismatches subjects whose mean FC is atypical (MICA mean FC ranges 0.22–0.55).
- With subject-centred z(FC) and log SC, ΔR² is 0.020 (MICA) and 0.023 (Domhof).
- Under the weight nulls it is ≤ 0.0007 in absolute value.
- Under mismatched pairing it is 0.017–0.018. Most of the held-out increment is therefore shared across subjects
  and not subject-specific.

Per-subject node-level rejection at p < 0.05 (fraction of 200 nodes × 10 subjects):

| dataset | estimator | frac_nodes_p_weightperm_lt_.05 | frac_nodes_p_parametric_lt_.05 |
|---|---|---|---|
| domhof-ebrains | gsfc_spline | 0.551 | 0.565 |
| domhof-ebrains | partial_corr_distance | 0.559 | 0.652 |
| domhof-ebrains | raw_pearson_nonzero | 0.559 | 0.832 |
| domhof-ebrains | raw_spearman_nonzero | 0.462 | 0.736 |
| domhof-ebrains | vr_dR2_spline | 0.226 | nan |
| domhof-ebrains | vr_r2 | 0.281 | nan |
| mica-mics | gsfc_spline | 0.621 | 0.628 |
| mica-mics | partial_corr_distance | 0.582 | 0.606 |
| mica-mics | raw_pearson_nonzero | 0.622 | 0.884 |
| mica-mics | raw_spearman_nonzero | 0.562 | 0.810 |
| mica-mics | vr_dR2_spline | 0.301 | nan |
| mica-mics | vr_r2 | 0.327 | nan |

- For gSFC, the parametric t-test and the weight-permutation null agree: 0.628 vs 0.621 in MICA, 0.565 vs 0.551 in
  Domhof.
- For raw Pearson, the parametric test rejects far more often than the weight null: 0.884 vs 0.622 and
  0.832 vs 0.559.

Pre-specified sensitivity analyses (`group_sa_sensitivity.csv`):

| dataset | analysis | dropped | estimator | rho | p_spin_vasa | p_smash |
|---|---|---|---|---|---|---|
| mica-mics | s1_drop_flagged | HC001;HC026 | raw_pearson_nonzero | -0.192 | 0.365 | 0.200 |
| mica-mics | s1_drop_flagged | HC001;HC026 | raw_spearman_nonzero | -0.103 | 0.687 | 0.511 |
| mica-mics | s1_drop_flagged | HC001;HC026 | partial_corr_distance | 0.437 | 0.003 | 0.000 |
| mica-mics | s1_drop_flagged | HC001;HC026 | gsfc_spline | 0.259 | 0.066 | 0.037 |
| mica-mics | s1_drop_flagged | HC001;HC026 | vr_r2 | -0.481 | 0.007 | 0.005 |
| mica-mics | s1_drop_flagged | HC001;HC026 | vr_dR2_spline | 0.359 | 0.008 | 0.011 |
| mica-mics | s2_T_truncated | HC001:795->695;HC002:795->695 | raw_pearson_nonzero | -0.159 | 0.502 | 0.317 |
| mica-mics | s2_T_truncated | HC001:795->695;HC002:795->695 | raw_spearman_nonzero | -0.053 | 0.853 | 0.766 |
| mica-mics | s2_T_truncated | HC001:795->695;HC002:795->695 | partial_corr_distance | 0.441 | 0.003 | 0.000 |
| mica-mics | s2_T_truncated | HC001:795->695;HC002:795->695 | gsfc_spline | 0.287 | 0.066 | 0.025 |
| mica-mics | s2_T_truncated | HC001:795->695;HC002:795->695 | vr_r2 | -0.468 | 0.011 | 0.007 |
| mica-mics | s2_T_truncated | HC001:795->695;HC002:795->695 | vr_dR2_spline | 0.379 | 0.005 | 0.005 |
| domhof-ebrains | s1_drop_flagged | 059 | raw_pearson_nonzero | -0.513 | 0.001 | 0.001 |
| domhof-ebrains | s1_drop_flagged | 059 | raw_spearman_nonzero | -0.469 | 0.003 | 0.002 |
| domhof-ebrains | s1_drop_flagged | 059 | partial_corr_distance | 0.416 | 0.011 | 0.006 |
| domhof-ebrains | s1_drop_flagged | 059 | gsfc_spline | 0.079 | 0.741 | 0.589 |
| domhof-ebrains | s1_drop_flagged | 059 | vr_r2 | -0.615 | 0.000 | 0.001 |
| domhof-ebrains | s1_drop_flagged | 059 | vr_dR2_spline | 0.485 | 0.000 | 0.000 |

## 5. Negative control — every estimator (the most important control)

For every dataset × null × estimator, the table gives the distribution of the group ρ(map, S-A) over K = 200 reps.
Also shown:
- the rejection rates of the spin (Váša, Hungarian) and BrainSMASH tests at α = 0.05; the MC-SE at K = 200 is about
  0.015 near 0.05;
- the rate at which any node survives FDR, and the mean number of FDR-surviving nodes;
- the observed real ρ, and its equal-tail position in the negative-control distribution (`p_observed_vs_nc`,
  minimum 0.00995).

Full CSV: `negative_control_summary.csv`. Per-rep rows: `exploration_results/negative_control_reps.csv`.

| dataset | null | estimator | rho_mean | rho_sd | reject_spin_vasa | reject_spin_hungarian | reject_smash | reject_spin_vasa_mcse | any_node_fdr_rate | n_sig_fdr_mean | rho_observed | p_observed_vs_nc |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| MICA | weightperm | raw_pearson_nonzero | -0.443 | 0.015 | 0.995 | 0.565 | 1.000 | 0.005 | 1.000 | 189.980 | -0.156 | 0.010 |
| MICA | weightperm | raw_spearman_nonzero | -0.434 | 0.016 | 0.890 | 0.150 | 1.000 | 0.022 | 1.000 | 181.240 | -0.053 | 0.010 |
| MICA | weightperm | partial_corr_distance | 0.363 | 0.038 | 0.995 | 0.995 | 1.000 | 0.005 | 0.975 | 14.975 | 0.449 | 0.050 |
| MICA | weightperm | gsfc_spline | 0.019 | 0.081 | 0.070 | 0.075 | 0.070 | 0.018 | 0.050 | 0.060 | 0.293 | 0.010 |
| MICA | weightperm | vr_r2 | -0.497 | 0.008 | 1.000 | 1.000 | 1.000 | 0.000 | 1.000 | 194.330 | -0.469 | 0.010 |
| MICA | weightperm | vr_dR2_spline | 0.067 | 0.090 | 0.010 | 0.005 | 0.005 | 0.007 | 0.075 | 0.125 | 0.381 | 0.010 |
| Domhof | weightperm | raw_pearson_nonzero | -0.693 | 0.013 | 1.000 | 1.000 | 1.000 | 0.000 | 1.000 | 166.905 | -0.476 | 0.010 |
| Domhof | weightperm | raw_spearman_nonzero | -0.704 | 0.015 | 1.000 | 1.000 | 1.000 | 0.000 | 1.000 | 136.850 | -0.421 | 0.010 |
| Domhof | weightperm | partial_corr_distance | 0.299 | 0.039 | 0.895 | 0.755 | 0.955 | 0.022 | 1.000 | 54.055 | 0.449 | 0.010 |
| Domhof | weightperm | gsfc_spline | 0.012 | 0.075 | 0.055 | 0.050 | 0.035 | 0.016 | 0.055 | 0.055 | 0.136 | 0.119 |
| Domhof | weightperm | vr_r2 | -0.758 | 0.017 | 1.000 | 1.000 | 1.000 | 0.000 | 1.000 | 187.495 | -0.605 | 0.010 |
| Domhof | weightperm | vr_dR2_spline | -0.181 | 0.087 | 0.225 | 0.145 | 0.205 | 0.030 | 0.480 | 2.635 | 0.492 | 0.010 |
| MICA | weightperm_strength | raw_pearson_nonzero | -0.330 | 0.015 | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 | 191.235 | -0.156 | 0.010 |
| MICA | weightperm_strength | raw_spearman_nonzero | -0.363 | 0.017 | 0.000 | 0.000 | 0.345 | 0.000 | 1.000 | 183.965 | -0.053 | 0.010 |
| MICA | weightperm_strength | partial_corr_distance | 0.437 | 0.028 | 1.000 | 1.000 | 1.000 | 0.000 | 1.000 | 43.770 | 0.449 | 0.706 |
| MICA | weightperm_strength | gsfc_spline | 0.069 | 0.054 | 0.000 | 0.000 | 0.000 | 0.000 | 0.915 | 6.640 | 0.293 | 0.010 |
| MICA | weightperm_strength | vr_r2 | -0.498 | 0.012 | 1.000 | 1.000 | 1.000 | 0.000 | 1.000 | 198.760 | -0.469 | 0.020 |
| MICA | weightperm_strength | vr_dR2_spline | 0.268 | 0.054 | 0.575 | 0.440 | 0.685 | 0.035 | 0.985 | 48.350 | 0.381 | 0.030 |
| Domhof | weightperm_strength | raw_pearson_nonzero | -0.599 | 0.014 | 1.000 | 1.000 | 1.000 | 0.000 | 1.000 | 174.700 | -0.476 | 0.010 |
| Domhof | weightperm_strength | raw_spearman_nonzero | -0.657 | 0.015 | 1.000 | 1.000 | 1.000 | 0.000 | 1.000 | 149.885 | -0.421 | 0.010 |
| Domhof | weightperm_strength | partial_corr_distance | 0.387 | 0.028 | 1.000 | 1.000 | 1.000 | 0.000 | 1.000 | 83.510 | 0.449 | 0.060 |
| Domhof | weightperm_strength | gsfc_spline | -0.077 | 0.047 | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 | 12.370 | 0.136 | 0.010 |
| Domhof | weightperm_strength | vr_r2 | -0.646 | 0.013 | 1.000 | 1.000 | 1.000 | 0.000 | 1.000 | 193.295 | -0.605 | 0.010 |
| Domhof | weightperm_strength | vr_dR2_spline | 0.328 | 0.053 | 0.935 | 0.890 | 0.970 | 0.017 | 1.000 | 54.650 | 0.492 | 0.010 |
| MICA | rewire_binary | raw_pearson_nonzero | -0.333 | 0.012 | 0.000 | 0.000 | 0.825 | 0.000 | 1.000 | 197.855 | -0.156 | 0.010 |
| MICA | rewire_binary | raw_spearman_nonzero | -0.295 | 0.016 | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 | 194.510 | -0.053 | 0.010 |
| MICA | rewire_binary | partial_corr_distance | 0.348 | 0.022 | 0.985 | 0.840 | 1.000 | 0.009 | 1.000 | 150.455 | 0.449 | 0.010 |
| MICA | rewire_binary | gsfc_spline | 0.118 | 0.032 | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 | 149.880 | 0.293 | 0.010 |
| MICA | rewire_binary | vr_r2 | -0.482 | 0.009 | 1.000 | 1.000 | 1.000 | 0.000 | 1.000 | 199.480 | -0.469 | 0.159 |
| MICA | rewire_binary | vr_dR2_spline | 0.421 | 0.038 | 1.000 | 0.990 | 1.000 | 0.000 | 1.000 | 166.075 | 0.381 | 0.269 |
| Domhof | rewire_binary | raw_pearson_nonzero | -0.718 | 0.012 | 1.000 | 1.000 | 1.000 | 0.000 | 1.000 | 180.295 | -0.476 | 0.010 |
| Domhof | rewire_binary | raw_spearman_nonzero | -0.748 | 0.011 | 1.000 | 1.000 | 1.000 | 0.000 | 1.000 | 160.445 | -0.421 | 0.010 |
| Domhof | rewire_binary | partial_corr_distance | 0.100 | 0.036 | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 | 145.740 | 0.449 | 0.010 |
| Domhof | rewire_binary | gsfc_spline | -0.105 | 0.045 | 0.000 | 0.000 | 0.005 | 0.000 | 1.000 | 42.765 | 0.136 | 0.010 |
| Domhof | rewire_binary | vr_r2 | -0.689 | 0.016 | 1.000 | 1.000 | 1.000 | 0.000 | 1.000 | 194.000 | -0.605 | 0.010 |
| Domhof | rewire_binary | vr_dR2_spline | 0.292 | 0.061 | 0.945 | 0.905 | 0.945 | 0.016 | 1.000 | 96.200 | 0.492 | 0.010 |
| MICA | mismatch | raw_pearson_nonzero | -0.180 | 0.023 | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 | 197.880 | -0.156 | 0.348 |
| MICA | mismatch | raw_spearman_nonzero | -0.093 | 0.028 | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 | 194.535 | -0.053 | 0.189 |
| MICA | mismatch | partial_corr_distance | 0.434 | 0.021 | 1.000 | 1.000 | 1.000 | 0.000 | 1.000 | 144.730 | 0.449 | 0.517 |
| MICA | mismatch | gsfc_spline | 0.225 | 0.036 | 0.010 | 0.005 | 0.145 | 0.007 | 1.000 | 160.555 | 0.293 | 0.040 |
| MICA | mismatch | vr_r2 | -0.483 | 0.010 | 1.000 | 1.000 | 1.000 | 0.000 | 1.000 | 199.390 | -0.469 | 0.139 |
| MICA | mismatch | vr_dR2_spline | 0.422 | 0.045 | 0.995 | 0.970 | 0.990 | 0.005 | 1.000 | 157.875 | 0.381 | 0.368 |
| Domhof | mismatch | raw_pearson_nonzero | -0.472 | 0.010 | 1.000 | 1.000 | 1.000 | 0.000 | 1.000 | 191.770 | -0.476 | 0.736 |
| Domhof | mismatch | raw_spearman_nonzero | -0.420 | 0.013 | 1.000 | 1.000 | 1.000 | 0.000 | 1.000 | 189.930 | -0.421 | 0.935 |
| Domhof | mismatch | partial_corr_distance | 0.446 | 0.014 | 1.000 | 1.000 | 1.000 | 0.000 | 1.000 | 166.370 | 0.449 | 0.806 |
| Domhof | mismatch | gsfc_spline | 0.120 | 0.019 | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 | 162.750 | 0.136 | 0.438 |
| Domhof | mismatch | vr_r2 | -0.617 | 0.010 | 1.000 | 1.000 | 1.000 | 0.000 | 1.000 | 194.340 | -0.605 | 0.229 |
| Domhof | mismatch | vr_dR2_spline | 0.482 | 0.029 | 1.000 | 1.000 | 1.000 | 0.000 | 1.000 | 135.370 | 0.492 | 0.736 |

![Negative control]({{artifact:d8cbacea-f806-4165-9456-24e38154fce6}})

*(a) ρ(group map, S-A) across K = 200 reps per null (violins) against the observed ρ (black bar). (b) Map-level
rejection rates; the grey band is 0.025–0.075.*

Reading:
1. **Weight-permutation null (primary negative control).**
   - gSFC is the only estimator whose ρ distribution is centred near 0: mean 0.019 (MICA) and 0.012 (Domhof).
   - Its map-level false-positive rates are 0.070 / 0.075 / 0.070 (Váša / Hungarian / SMASH) in MICA and
     0.055 / 0.050 / 0.035 in Domhof; MC-SE ≈ 0.016–0.018.
   - Its any-node-FDR rate is 0.050 / 0.055.
   - Raw Pearson and Spearman, partial r | D and VR R² reject in ≥ 95.5 % of reps under BrainSMASH and in
     89–100 % under Váša spin. Hungarian spin is lower for the raw estimators in MICA (0.565 and 0.150).
   - For the raw estimators, the null ρ is *more* negative than the observed one: −0.44 vs −0.16 in MICA,
     −0.69 vs −0.48 in Domhof. A raw "sensorimotor > association" gradient is therefore fully reproduced when SC
     carries only binned distance information plus the real binary graph.
   - VR ΔR² is calibrated in MICA (0.010 / 0.005 / 0.005) but not in Domhof (0.225 / 0.145 / 0.205).
2. **Strength-preserving weight null.**
   - gSFC map-level rejection is 0.000 in both datasets: the spatial tests are conservative here, below the
     0.025 lower edge of the certification band.
   - However, the null ρ is not centred at 0: mean 0.069 ± 0.054 (MICA) and −0.077 ± 0.047 (Domhof).
   - Node-level FDR finds ≥ 1 significant node in 91.5 % / 100 % of reps (mean 6.6 / 12.4 nodes).
   - So when node strength is kept, gSFC retains a small node-level, strength-linked component that the geometry
     spline does not remove. This is the S10 (spatially organised hubs) threat in the empirical setting.
   - The size of the centre offset, |mean ρ| + 1.96 · MC-SE = 0.077 / 0.083, is below the pre-specified 0.10
     margin.
3. **Binary rewiring** is degenerate (§3). Its outcome is reported for completeness but is not a type-I
   estimate.
4. **Mismatched subjects.**
   - gSFC ρ stays positive: 0.225 (MICA) and 0.120 (Domhof). FDR-significant nodes average 161 and 163.
   - With another subject's SC, gSFC remains strongly non-zero at most nodes. This control nulls only the
     *subject-specific* part of SC–FC covariation, not population-shared structure.
   - The observed gSFC ρ lies at p_observed_vs_nc = 0.040 (MICA) and 0.438 (Domhof) of this distribution.
   - For every estimator, the mismatched-pair ρ is close to the observed ρ.

**Relation to the pre-specified certification rule** (benchmark v1; unchanged). That rule is defined on
synthetic null cells and was not applied here. I report two concerns without altering it:
- (i) Applied literally to these negative controls, the [0.025, 0.075] band would fail gSFC in the
  strength-preserving cell for being *conservative* (0.000). The concern is that the lower bound penalises
  conservativeness of a target-surrogate spatial test whose null spread exceeds the across-rep spread of the map.
  The more informative quantity is the centre offset (|mean ρ| = 0.07–0.08).
- (ii) The mismatched-pair control shows that "significant gSFC at most nodes" is mostly population-shared. Any
  confirmatory claim about the gradient should be read against that control as well as against the weight null.

## 6. Deviations / choices not specified in the task (declared)

1. Held-out ΔR²: `center = subject` was added next to the specified uncentred version, because the latter gives
   negative R² driven by between-subject FC offsets. Both are in the outputs. Both `full` and `intercept`
   hemisphere designs are reported.
2. The bootstrap reports BCa and percentile intervals, not only percentile (§4).
3. Weight-null bins are 32 quantile bins computed *within* each hemisphere-pair stratum (64 classes; minimum class
   size over all exploration subjects 191 edges, Domhof 132; MICA minimum 208, HC026), rather than global quantiles then
   stratified.
4. BrainSMASH surrogates are generated once, on whole-brain Euclidean D with default BrainSMASH parameters, and
   shared by both datasets (same atlas, same target). Spins use the fsaverage5 sphere centroids in
   `configs/schaefer200_geometry.npz` (labels checked against the atlas).
5. Spatial nulls were not reduced for exploration: 10,000 spins (each method) and 10,000 SMASH.
   K = 200 reps per null (the task minimum).
6. The MICA eddy QC files (4 per subject, 10 exploration subjects) were downloaded from the OSF zip to answer the
   motion question. Each download was firewall-checked and sha256-logged.
7. The CBIG fsaverage5 Schaefer-200 annotation was downloaded (GitHub, CBIG v0.14.3) for surface plotting.
8. The exploration run was executed from the working tree on top of commit 493ba74. The new files were committed
   afterwards; see §8.

## 7. Timings and confirmatory cost estimate

Measured on this machine. It was shared with another heavy track, so timings are under load. 3 workers.

- Spatial-null generation (2 × 10,000 spins + 10,000 SMASH, SMASH split over 3 processes): 4 min 08 s wall for
  the first invocation, including setup. This is a one-off and is cached.
- Real-data step: 10 MICA subjects' maps take 2.0 s (0.20 s/subject; vr_* dominate at ≈ 0.3 s); 10 Domhof take
  1.7 s; group pipeline with B = 2000 takes 4.3 s per dataset.
- Negative control (4 nulls × 2 datasets × K = 200 = 1600 tasks): 25 min 08 s wall (1508 s).
- `subjp` rerun of weightperm alone: 8 min 09 s wall.

Estimate for confirmatory n = 40 MICA, n = 190 Domhof, K = 1000 per null (linear scaling of the measured
per-subject-rep worker time):

| step | dataset | exploration_worker_s | per_subject_rep_s | confirmatory_n | K | confirmatory_worker_h | confirmatory_wall_h_3workers |
|---|---|---|---|---|---|---|---|
| negative_control:weightperm | mica-mics | 369.474 | 0.185 | 40 | 1000 | 2.053 | 0.684 |
| negative_control:weightperm | domhof-ebrains | 335.732 | 0.168 | 190 | 1000 | 8.860 | 2.953 |
| negative_control:weightperm_strength | mica-mics | 507.681 | 0.254 | 40 | 1000 | 2.820 | 0.940 |
| negative_control:weightperm_strength | domhof-ebrains | 459.895 | 0.230 | 190 | 1000 | 12.136 | 4.045 |
| negative_control:rewire_binary | mica-mics | 695.856 | 0.348 | 40 | 1000 | 3.866 | 1.289 |
| negative_control:rewire_binary | domhof-ebrains | 694.144 | 0.347 | 190 | 1000 | 18.318 | 6.106 |
| negative_control:mismatch | mica-mics | 700.293 | 0.350 | 40 | 1000 | 3.891 | 1.297 |
| negative_control:mismatch | domhof-ebrains | 754.569 | 0.377 | 190 | 1000 | 19.912 | 6.637 |
| real_subject_maps | mica-mics | 1.971 | 0.197 | 40 | 1 | 0.002 | 0.001 |
| real_subject_maps | domhof-ebrains | 1.651 | 0.165 | 190 | 1 | 0.009 | 0.003 |

Total ≈ 72 worker-hours ≈ 24 h wall at 3 workers.

Recommendations (for the lead to decide before freezing):
- Drop `rewire_binary` (degenerate, ≈ 22 worker-h).
- Or run K = 1000 only for `weightperm` and `weightperm_strength` (≈ 26 worker-h) and K = 200 for `mismatch`.
- Or dispatch to remote compute.

Memory: the per-subject permutation p keeps the null maps of all estimators, (K, 6, n, 200) float32. For Domhof
n = 190 at K = 1000 this is ≈ 0.9 GB; restrict it to the primary estimator for confirmatory runs. The held-out ΔR²
holds ≈ 19,900 × 14 design rows per subject, ≈ 0.4–0.8 GB at n = 190 per worker.

## 8. Artifacts

- Code (repo tarball, includes configs, tests, docs, figure scripts): `scfc_repo_v0.3_empirical.tar.gz`.
- Results: `exploration_results/` (tidy CSVs, EXPLORATORY), `negative_control_summary.csv`.
- QC: `qc_report.md`, `qc/qc_*.csv`.
- Figures:
  - F1 draft: ![F1]({{artifact:77a61b35-c655-4e45-953d-d2e0da965654}})
  - PDF version: [F1_empirical_draft.pdf]({{artifact:cadde7c5-956a-4183-aa98-a8bcf8987227}})

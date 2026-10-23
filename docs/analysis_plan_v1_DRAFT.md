# Frozen analysis plan v1 — geometry-calibrated regional structure–function coupling

Status: DRAFT. It becomes frozen when the primary estimator is filled in from the benchmark-v1 certification, the file is committed,
and its SHA-256 is recorded (and, if the author deposits it, registered on OSF). Confirmatory data are unlocked only with
SCFC_CONFIRMATORY_UNLOCK set to the identifier of the frozen plan.

## 0. Disclosure of what was seen before freezing
1. Original repository demo outputs (v0.1). SC and FC there came from different people.
2. Geometry-only negative control on the v0.1 estimator: global r 0.50–0.55, edge-shuffle p ≈ 0.
3. Synthetic pilot benchmark (S1–S9; reduced replicates).
4. Benchmark v1 on synthetic data calibrated to the exploration subjects. Its certification outcome determines §4.
5. Exploration subjects (EXPLORATORY; not used for confirmatory inference). The split was fixed by hash rule before download.
   - MICA-MICs: HC001 HC002 HC006 HC007 HC012 HC024 HC026 HC036 HC038 HC047.
   - Domhof: 000 052 057 059 062 104 124 132 154 187.
   - Seen there: gSFC group ρ(map, S-A axis) = +0.293 (MICA; spin p 0.064, BrainSMASH p 0.026) and +0.136 (Domhof; p 0.57/0.33).
   - Raw Pearson ρ = −0.156 / −0.476.
   - Weight-permutation negative-control rates for gSFC: 0.035–0.075.
   - Raw regional estimators rejected the S-A test under BrainSMASH in ≥ 95.5% of weight-null replicates. Under spin tests the rates were lower
     (e.g. raw Pearson, Hungarian spin, MICA: 0.565).
6. Verification opened MICA HC001/HC002 and Domhof 000 (all in the exploration set).
7. Firewall incident: Domhof 001 files were present in the exploration bundle due to a packaging error. They were never loaded, were
   deleted unread, and 001 stays confirmatory (docs/decisions/2026-10-21_firewall_incident_domhof001.md).
8. Certification rule Amendment 1 was made before benchmark-v1 results were seen (docs/decisions/2026-10-21_certification_rule_amendment.md).
9. Design changes made after exploration, on design grounds (each makes the analysis stricter or removes an invalid component):
   - (a) binary degree+length rewiring dropped from confirmatory nulls (moves ≤ 8% of edges at the empirical density);
   - (b) the primary test is a conjunction that includes an SC weight-permutation null;
   - (c) the test is two-sided, with no directional hypothesis adopted from exploration.

## 1. Data
- Primary: MICA-MICs (Royer et al. 2022; OSF j532r; CC0). Confirmatory = 40 subjects (50 minus 10 exploration). Schaefer-200 (7-network order).
  SC = SIFT2 weights; FC = released Pearson r; geometry = Euclidean distance between MNI volumetric parcel centroids, plus hemisphere-pair indicator.
- Replication: Domhof et al. EBRAINS release (doi:10.25493/NVS8-XS5; v1.2 doi:10.25493/3PMM-FPW). Confirmatory = 190 subjects.
  Schaefer-200 17-network files are mapped to the canonical 7-network order (verified one-to-one). SC = raw streamline counts;
  FC = concatenated runs; same geometry definition.
- S-A axis: Sydnor et al. 2021, Schaefer-200 parcellation released by the authors (commit edaad95; sha256 571fefda…).

## 2. Exclusions (qc-rule-v1, fixed before exploration group results)
- Exclude if any of R1–R6 holds:
  - R1 integrity: the loader raises, SC/FC non-finite, or matrix size mismatch;
  - R2 (MICA) max|FC − corrcoef(ts)| > 1e-4;
  - R3 degenerate FC: a parcel with zero time-series variance or an all-zero FC row;
  - R4 (MICA) mean eddy relative motion > 1.0 mm;
  - R5 (MICA) eddy outlier-slice fraction > 0.10;
  - R6 (MICA) T < 0.8 × modal T.
- Flag for sensitivity only (F1–F4, robust z beyond ±3.5): SC density; total strength; Domhof between-day FC similarity; MICA DWI motion.
- No fMRI motion criterion is possible, because neither release contains fMRI confounds.
- Missing files mean exclusion; no imputation.

## 3. Estimands and estimators
- Raw regional SFC (literature-standard): per-node Pearson between log10 SC and FC over SC > 0 neighbours (raw_pearson_nonzero).
- PRIMARY ESTIMATOR: __FROM_CERTIFICATION__. Expected candidate: gSFC.
  - gSFC regresses log SC (zeros masked) and Fisher-z FC on a natural-spline basis of Euclidean distance (df = 5) with
    hemisphere-pair interaction, within subject, over the upper triangle.
  - It then takes the per-node Pearson correlation of the residual rows.
- Group map: mean of Fisher-z regional values across confirmatory subjects.

## 4. Primary endpoint and test (MICA-MICs)
- Endpoint: ρ_SA = Spearman correlation between the group primary-estimator map and the S-A axis value (200 parcels).
- Test (two-sided, α = 0.05). For (i)–(ii), p = (1 + #{|ρ*| ≥ |ρ_SA|}) / (N + 1) over the N surrogates. "Association present" requires ALL three:
  - (i) Váša spin test, 10,000 rotations;
  - (ii) BrainSMASH variogram-matched surrogates, 10,000;
  - (iii) SC weight-permutation null: K = 1,000 replicates in which each subject's SC weights are permuted within 32 distance-quantile
    bins × hemisphere-pair strata, keeping the binary graph. The whole group pipeline is re-run each time, and observed ρ_SA is
    compared with the null ρ_SA distribution; equal-tail p with minimum 2/(K+1).
  - (i)–(ii) test map correspondence beyond spatial autocorrelation. (iii) tests whether SC information beyond distance-binned
    weight structure is needed.
- Uncertainty: subject bootstrap BCa 95% CI of ρ_SA (10,000 resamples).
- Pre-exploration directional expectation, recorded for transparency: same sign as the raw gradient (negative). Exploration showed a positive
  value. The confirmatory test is two-sided and both signs are interpreted (§8).

## 5. Replication (Domhof)
- Same endpoint and conjunction test.
- Replication success: conjunction met in Domhof AND same sign as MICA.
- Partial replication (same sign, conjunction not met) is reported as such.

## 6. Secondary confirmatory analyses (Holm-corrected within dataset)
- H2, estimator calibration on real data. Under the weight-permutation null (K = 1,000):
  - the raw estimator's group-map S-A test (BrainSMASH) rejects at a rate > 0.075 (one-sided exact binomial vs 0.075);
  - the primary estimator's rejection rate is not significantly > 0.075.
- H3, incremental SC information beyond geometry. The held-out-subject global ΔR² (FC ~ spline(D) × hemi + log SC vs without SC;
  subject-centred; full interaction; leave-one-subject-out; mean over held-out subjects) is compared with its weight-permutation null.
  One-sided p = (1 + #{null ≥ obs}) / (K + 1). Supported if the Holm-adjusted p < 0.05.
- Reported without a hypothesis test, as secondary descriptives:
  - the primary endpoint under the strength-preserving weight null (stricter);
  - mismatched-subject pairing (SC of j with FC of i), which estimates the population-shared component;
  - the raw-vs-primary ρ_SA difference with a subject-bootstrap CI, computed from subject_maps.csv by scripts/figures/fill_results.py.

## 7. Exploratory (labelled as such)
- Other estimators: Spearman raw, partial r|D, VR R², VR ΔR² over spline D.
- Schaefer-100/400 (MICA only; Domhof has no 400).
- Geodesic-distance geometry (MICA, intrahemispheric only).
- Density thresholding.
- Node-level FDR maps and network summaries.
- QC-flag sensitivity analysis.
- Time-series truncation to a common T (MICA).
- Hungarian spin variant.
- Specification curve across estimator × null × atlas.

## 8. Interpretation rules
- Conjunction met in MICA and replicated: "the S-A-aligned pattern of SC–FC covariation is not explained by Euclidean geometry or by
  spatial autocorrelation of the map, and requires subject SC weight information beyond distance". This is an association. No causal language.
- Conjunction met in MICA only: "not replicated in an independent pipeline/dataset".
- Not met: "no evidence that the regional SFC gradient survives geometry calibration". This is not evidence of absence. Report CIs.
- Sign opposite to the raw gradient: report as a reversal relative to raw SFC. Raw-gradient claims are not interpreted as biological unless
  they survive (iii).
- H2 met: "conventional raw regional SFC is miscalibrated on real FC with null SC".

## 9. Computation
- Code: commit __COMMIT__ (scfc v0.2+), env lock locks/conda-linux-64.lock.txt; config configs/empirical_confirmatory.yaml (sha256 __CFG__).
- Seeds: master 20261021.
- Any deviation goes into a deviations table in the manuscript.

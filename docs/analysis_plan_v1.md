# Frozen analysis plan v1 — geometry-calibrated regional structure–function coupling

Status: FROZEN on commit (see git log; the SHA-256 of this file is recorded in the OSF registration).
Confirmatory data are unlocked only with SCFC_CONFIRMATORY_UNLOCK set to the OSF registration identifier (or, if none exists, to
'sha256:<hash of this file>').

## 0. Disclosure of what was seen before freezing
1. Original repository demo outputs (v0.1). SC and FC there came from different people.
2. Geometry-only negative control on the v0.1 estimator: global r 0.50–0.55, edge-shuffle p ≈ 0.
3. Synthetic pilot benchmark (S1–S9; reduced replicates).
4. Benchmark v1 on synthetic data calibrated to the exploration subjects (outcome in item 10).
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
   - (b) the gradient test (now descriptive D1) is a conjunction that includes an SC weight-permutation null;
   - (c) that test is two-sided, with no directional hypothesis adopted from exploration.
10. Benchmark-v1 certification outcome, seen before freezing. Under the original rule and under Amendment 1, NO (estimator, inference)
    pair was admissible in either calibration (certification_v1.csv sha256 20030ea1…; primary_selection.json sha256 a0552169…;
    benchmark_v1_report.md sha256 386e70c1…).
    - The failures are driven by the geometry-only S1 cells. There, gSFC parametric node type-I was 0.086–0.127, caused jointly by
      position-dependent SC strength and SC-independent structured FC.
    - A post-hoc, non-certifying sensitivity analysis excluding S1 found gSFC within all Amendment-1 bands. It is not used to certify anything.
    - A bug in benchmark max-T map FWER was fixed during the run; the affected rows were discarded.
    - Consequence (pre-specified contingency in the approved design): there is no certified primary estimator. The confirmatory
      endpoints were therefore re-specified (§4) BEFORE any confirmatory subject was opened. The former gradient test becomes a
      pre-specified descriptive analysis (§6).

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
- Raw regional SFC (literature-standard; the object of C1): per-node Pearson between log10 SC and FC over SC > 0 neighbours
  (raw_pearson_nonzero).
- gSFC (best-performing but NOT certified; used only in §6):
  - regress log SC (zeros masked) and Fisher-z FC on a natural-spline basis of Euclidean distance (df = 5) with hemisphere-pair
    interaction, within subject, over the upper triangle;
  - take the per-node Pearson correlation of the residual rows.
- Group maps: mean of Fisher-z regional values across confirmatory subjects.
- SC weight-permutation null: within each subject, SC weights are permuted among existing edges within 32 distance-quantile bins ×
  hemisphere-pair strata; the binary graph is kept.

## 4. Co-primary confirmatory endpoints (MICA-MICs; Holm across C1 and C2, α = 0.05)
- C1. Conventional regional SFC is miscalibrated on real FC.
  - K = 1,000 replicates. In each, every subject's SC is replaced by its weight-permutation null, the group raw-SFC map is recomputed,
    and its association with the S-A axis is tested with BrainSMASH (10,000 surrogates; p = (1 + #{|ρ*| ≥ |ρ|}) / (N + 1)).
  - k = number of replicates with p < 0.05.
  - Test: exact one-sided binomial, H0: rate ≤ 0.075 (the upper edge of the calibration band). C1 is supported if Holm-adjusted p < 0.05.
  - The rates under the Váša and Hungarian spin tests are reported alongside, without a test.
- C2. SC carries information about FC beyond geometry.
  - Held-out-subject global ΔR²: FC (Fisher z) ~ spline(D) × hemisphere-pair + log SC, versus the same model without log SC.
  - Subject-centred; full interaction; leave-one-subject-out; mean over held-out subjects.
  - It is compared with the same statistic under the weight-permutation null (the K replicates above).
  - One-sided p = (1 + #{null ≥ obs}) / (K + 1). C2 is supported if Holm-adjusted p < 0.05.
  - The magnitude (ΔR² and its ratio to the geometry-only R²) is reported with a subject-bootstrap CI.

## 5. Replication (Domhof)
- C1 and C2 are tested identically, with Holm across the two within Domhof.
- Replication of each endpoint = Holm-supported in Domhof (C2 also requires the same sign of ΔR² − null median).

## 6. Pre-specified descriptive analyses (no confirmatory claim)
- D1. The former gradient test, using gSFC (not certified; label every result as such).
  - ρ_SA between the group gSFC map and the S-A axis.
  - Spin (Váša, 10,000) p, BrainSMASH (10,000) p, weight-permutation p (equal-tail, K = 1,000), and the conjunction of the three.
  - BCa 95% CI (10,000 subject bootstrap).
  - The raw-vs-gSFC ρ_SA difference with a subject-bootstrap CI.
- D2. D1 under the strength-preserving weight null (K = 200).
- D3. Mismatched-subject pairing (SC of j with FC of i; K = 200), which estimates the population-shared component.
- D4. Node-level one-sample t + BH-FDR maps for raw SFC and gSFC.
- D5. The QC-flag sensitivity analysis (drop F1–F4-flagged subjects).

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
- C1 supported: "conventional regional SFC maps show S-A-aligned structure at an inflated false-positive rate even when SC carries no
  information beyond distance-binned weights". This is a calibration statement, not a biological one.
- C2 supported: "subject SC predicts held-out FC beyond a flexible Euclidean-geometry model". This is an association; no causal language.
  Report the magnitude.
- C2 not supported: "no evidence that SC adds predictive information about FC beyond geometry in this pipeline". This is not
  evidence of absence.
- D1 results are never described as confirmed. Because no estimator was certified, a gSFC–S-A association, even if it meets the
  conjunction, is described as "not shown to be free of geometric artefact".

## 9. Computation
- Code: the commit that adds this file; env lock locks/conda-linux-64.lock.txt; configs configs/empirical_confirmatory.yaml
  (weightperm, K = 1,000) and configs/empirical_confirmatory_secondary.yaml (weightperm_strength + mismatch, K = 200). Their SHA-256
  values are listed in the OSF registration.
- Workers: ≤ 6 (memory limit).
- Seeds: master 20261021.
- Any deviation goes into a deviations table in the manuscript.

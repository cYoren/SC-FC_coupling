> Status: historical, EXPLORATORY exploration-split QC report. Last verified: 2026-12-25 (classification only, analysis not rerun). Owner: `scripts/qc_empirical.py` for the qc-rule-v1 rule as coded. Numbers cover the exploration split only and come from the named qc tables.

# QC report — empirical SFC pipeline, exploration split (EXPLORATORY)

Scope: the 10 MICA-MICs and 10 Domhof (HCP) exploration subjects, Schaefer-200, canonical node order.
Produced by `scripts/qc_empirical.py configs/empirical_exploration.yaml qc/`. Tables: `qc/qc_metrics.csv`,
`qc/distance_decay.csv` and `qc/qc_exclusion.csv`; the rule is in `qc/qc_rule.json`. Figures were made by
`scripts/figures/make_qc_figures.py`.

**Order of work.** The exclusion rule below (qc-rule-v1) was written into `scripts/qc_empirical.py`, and the QC run
completed, before any group-level SFC result was computed. It uses data-quality quantities only. Thresholds were
not changed after the SFC results were seen.

## 1. Per-subject metrics

All numbers come from `qc/qc_metrics.csv`.

| dataset | subject | SC density | interhemi SC density | T | max\|FC−corr(ts)\| | DWI rel. motion (mm) | DWI outlier slices | FC day-1 vs day-2 r | mean FC |
|---|---|---|---|---|---|---|---|---|---|
| MICA | HC001 | 0.975 | 0.961 | 795 | 7.2e-06 | 0.182 | 0.0055 | — | 0.220 |
| MICA | HC002 | 0.984 | 0.975 | 795 | 8.0e-06 | 0.065 | 0.0062 | — | 0.394 |
| MICA | HC006 | 0.945 | 0.908 | 695 | 7.2e-06 | 0.088 | 0.0071 | — | 0.460 |
| MICA | HC007 | 0.949 | 0.915 | 695 | 7.6e-06 | 0.096 | 0.0021 | — | 0.554 |
| MICA | HC012 | 0.982 | 0.966 | 695 | 7.4e-06 | 0.102 | 0.0061 | — | 0.344 |
| MICA | HC024 | 0.960 | 0.928 | 695 | 7.0e-06 | 0.079 | 0.0053 | — | 0.371 |
| MICA | HC026 | **0.783** | **0.669** | 695 | 7.5e-06 | 0.108 | 0.0057 | — | 0.525 |
| MICA | HC036 | 0.978 | 0.966 | 695 | 7.3e-06 | 0.088 | 0.0014 | — | 0.458 |
| MICA | HC038 | 0.979 | 0.971 | 695 | 6.6e-06 | 0.080 | 0.0056 | — | 0.554 |
| MICA | HC047 | 0.974 | 0.955 | 695 | 7.3e-06 | 0.056 | 0.0074 | — | 0.394 |
| Domhof | 000 | 0.832 | 0.763 | — | — | — | — | 0.718 | 0.333 |
| Domhof | 052 | 0.868 | 0.814 | — | — | — | — | 0.827 | 0.166 |
| Domhof | 057 | 0.836 | 0.751 | — | — | — | — | 0.765 | 0.216 |
| Domhof | 059 | 0.810 | 0.719 | — | — | — | — | **0.456** | 0.188 |
| Domhof | 062 | 0.849 | 0.768 | — | — | — | — | 0.773 | 0.243 |
| Domhof | 104 | 0.774 | 0.634 | — | — | — | — | 0.694 | 0.275 |
| Domhof | 124 | 0.796 | 0.702 | — | — | — | — | 0.685 | 0.362 |
| Domhof | 132 | 0.765 | 0.612 | — | — | — | — | 0.747 | 0.195 |
| Domhof | 154 | 0.864 | 0.794 | — | — | — | — | 0.737 | 0.263 |
| Domhof | 187 | 0.807 | 0.699 | — | — | — | — | 0.703 | 0.329 |

Notes:
- **Density.** MICA SC is 0.945–0.984 dense (HC026 0.783). Domhof SC is 0.765–0.868 dense. The task brief gave
  "~96 %" for Domhof; at Schaefer-200 in these files it is lower, and the binary-rewiring diagnostics below depend on
  this.
- **FC vs time series (MICA).** For every subject, FC equals corrcoef(time series) to ≤ 8.0e-06, which is the
  rounding of the released 5-significant-digit text files. Domhof ships no time series. Its concatenated FC
  correlates with the mean of the four run FCs at r = 1.000 (rounded) for every subject.
- **T = 695 vs 795.** HC001 and HC002 have 795 volumes; the other 8 subjects have 695. The cause is still unknown;
  nothing in the released files explains it. FC from the first 695 volumes correlates with the released FC at
  r = 0.986 (HC001) and 0.979 (HC002), with max |ΔFC| of 0.131 and 0.192. Under the pre-specified sensitivity
  analysis (s2: truncate to the modal T), the exploration group gSFC–S-A ρ changes from 0.293 to 0.287
  (`exploration_results/group_sa_sensitivity.csv`).
- **HC026.** Its low density comes mostly from missing long-range and interhemispheric edges (figure below,
  panel a). Its edge density falls from 1.00 in the shortest bin to 0.47 in the longest bin, whereas the other MICA subjects
  stay ≥ 0.83 in every bin with ≥ 20 pairs. Its interhemispheric density is 0.669 (others ≥ 0.908). Its DWI motion
  (0.108 mm mean relative RMS) and outlier-slice fraction (0.0057) are typical of the group. The low density is
  therefore **not explained by the released DWI motion/outlier metrics**. It is a distance-dependent loss of edges,
  i.e. the S11 corruption pattern, and its cause cannot be determined from the derivatives.
- **Motion / quality metrics in the releases.**
  - MICA-MICs: the derivatives zip contains FSL eddy outputs per subject, including movement RMS, restricted
    movement RMS, outlier map and outlier report. These four files were downloaded for the 10 exploration subjects
    only, through the firewall-checked path; the provenance log is `data/provenance_qc_downloads.jsonl`. **No
    fMRI motion metrics** (framewise displacement, DVARS, confounds) are in the MICA-MICs zip; this was checked
    against the full central-directory listing (6302 entries).
  - Domhof EBRAINS v1.1: the zip contains only Counts, Lengths and five FC files per subject, plus
    processing notes. **No motion or QC metrics of any kind** are included. The only quality proxy available is
    run-to-run FC similarity.

![QC distance decay]({{artifact:f3b0a4be-a6a5-4eab-91e0-c4198bfc87a5}})

*SC edge density, mean log10 SC weight on existing edges, and mean FC per distance bin. There is one line per
subject; HC026 is highlighted in purple. Bins with < 20 pairs are omitted.*

![QC metrics]({{artifact:8612040e-8de9-4620-bab9-874e4c57e6f7}})

*Per-subject QC metrics. Open purple markers are subjects carrying any qc-rule-v1 sensitivity flag (they are not
exclusions). Dashed lines are exclusion thresholds.*

## 2. Recommended exclusion rule (qc-rule-v1; pre-specify before confirmatory unlock)

Computed within each dataset on the subjects analysed. Robust z = (x − median) / (1.4826 · MAD).

**Exclude** a subject if any of the following holds:
- R1: integrity failure — the loader raises, matrices are non-finite, or sizes mismatch.
- R2 (MICA): max |FC − corrcoef(ts)| > 1e-4, i.e. a file inconsistency.
- R3: degenerate FC — a zero-variance parcel time series, or an all-zero FC row.
- R4 (MICA): mean eddy restricted relative movement RMS > 1.0 mm.
- R5 (MICA): eddy outlier-slice fraction > 0.10.
- R6 (MICA): T < 0.8 × the dataset's modal T.

**Flag for sensitivity analysis only** (the primary analysis keeps flagged subjects; a second analysis drops them;
both are reported):
- F1: SC density robust z < −3.5.
- F2: log10 total SC strength robust z < −3.5.
- F3 (Domhof): between-day FC similarity robust z < −3.5.
- F4 (MICA): DWI mean relative motion robust z > 3.5.

**Not available:** an fMRI-motion criterion. Neither release ships framewise displacement or DVARS.

**Outcome on the exploration split:**
- No subject meets an exclusion criterion.
- Flags: HC026 (F1, density robust z = −15.1), HC001 (F4; absolute motion is only 0.182 mm, and the flag reflects
  the very tight MAD at n = 10), and Domhof 059 (F3, day similarity 0.456).
- Pre-specified sensitivity analysis s1 (drop flagged subjects): MICA gSFC ρ = 0.259 without HC001/HC026, against
  0.293 with all 10; Domhof gSFC ρ = 0.079 without 059, against 0.136.

**Rationale and caveats:**
- A density-based *exclusion* threshold was deliberately not adopted. With n = 10 the MAD is too tight for robust z
  to be meaningful: HC012's log-strength robust z is +4.7 although it is unremarkable on every other metric. More
  importantly, low density is the very quantity whose distance dependence the benchmark's S11 cell models, so
  excluding on it would condition on a variable on the causal path of the threat under study.
- If the lead prefers a hard density exclusion, it must be fixed now, before unlock, and applied blind to SFC
  outcomes. Recommended form: density < 0.85 in MICA, i.e. absolute, not data-adaptive.
- R4/R5 thresholds are conventional round numbers, chosen before inspecting the eddy values. Every exploration
  subject is far below them (max 0.182 mm; max 0.0074).

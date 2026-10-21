# Amendment 1 to the estimator-certification rule (made BEFORE any benchmark-v1 results were seen)

Timestamp (UTC): 2026-10-21T09:53:33Z
Trigger: the manuscript-scaffold review noted that the original rule (point-estimate type-I in [0.025, 0.075] in every null cell) rejects
an exactly calibrated map-level test with high probability. For a binary per-replicate rate at 200 replicates, P(inside) ≈ 0.93 per cell,
so P(all 34 cells) ≈ 0.08. It also noted that the density sweep (S6, ≤ 0.50) does not cover the empirical density (0.77–0.98) and that S8 was excluded.
Status at the time of amendment: benchmark v1 was running; no certification table or type-I summary had been reported to the lead.

## Amended rule (replaces configs/benchmark_v1.yaml certification block)
An estimator × inference pair is ADMISSIBLE for a calibration (MICA-like or Domhof-like) iff all of the following hold:
1. Node-level type-I: in every null cell, the point estimate (mean over replicates of the fraction of nodes rejected at α = .05) lies in [0.025, 0.075].
   Node-level rates average 200 nodes per replicate, so their MC SE is small and the fixed band is appropriate.
2. Map-level type-I is not liberal. In every null cell, an exact one-sided binomial test of H0: rate ≤ 0.075 is NOT rejected
   at level 0.05 / (number of null cells) (Bonferroni across cells). Pooled over all null cells, the map-level rate lies in [0.025, 0.075].
   Conservative cells (rate < 0.025) do not make an estimator inadmissible, but they are reported.
3. No spurious S-A association. In every g = 0 cell, the S-A association test under the estimator's map-level spatial null obeys (2).
   In addition, the mean Spearman ρ(map, S-A axis) across replicates has |ρ| ≤ 0.05.
4. Null cells MUST include: S1, S2, S3, S5, S6, S7, S8 (mismatched subjects), S10, S11, and S9 map-level. They must also include
   calibrated-density cells that reproduce the empirical SC density (0.77–0.98) for each dataset calibration.
   The S6 grid is extended to {0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95}.

Selection among admissible estimators is unchanged: the simplest admissible estimator with the highest node-level power at the
empirically calibrated effect size, under the calibration matching the dataset. If no estimator is admissible, the paper reports this.

The ORIGINAL rule's outcome will also be reported in the supplement for transparency.

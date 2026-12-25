> Status: historical record, complete for the pre-publication rewrite. Last verified: 2026-12-25 (classification only, analysis not rerun). Owner: this file (pre-publication to published hash mapping). New commits are not added here; this maps only the one history rewrite.

# Commit map (pre-publication → published hashes)

Before publication, the history was rewritten with `git filter-repo` to (i) remove `configs/schaefer200_sa_axis.csv`
(values from Sydnor et al. 2021, distributed upstream without a licence; regenerate with `make sa-axis`), (ii) replace
absolute paths of the author's machine in `configs/v1/*.json` and one exploratory figure manifest with `<repo>/…`, and
(iii) normalise the author identity of commits made by automated assistants to the author.
No other file content changed. In particular `docs/analysis_plan_v1.md` (SHA-256 `5567e3d4258b78b62fd952e1cbdf54b58bd329fb277bf27abdea89b49f6d0cd6`),
`configs/empirical_confirmatory.yaml` (`4db49d79…`) and `configs/empirical_confirmatory_secondary.yaml` (`6115bcde…`) are
byte-identical to the files registered on OSF (https://osf.io/a5xjc/, doi:10.17605/OSF.IO/A5XJC).
The published frozen-plan commit carries the tag `frozen-plan-v1`.

| pre-publication | published | date | subject | note |
|---|---|---|---|---|
| `6482d64` | `6482d64` | 2026-03-28 | Initial release: SC-FC Coupling Atlas v0.1.0 |  |
| `91e15f7` | `0d1172e` | 2026-10-20 | v0.2 refactor: data layer (loaders, firewall split, atlas, geometry, provenance), methods  |  |
| `493ba74` | `234ad4b` | 2026-10-21 | Add S-A axis fetch script (Sydnor 2021, Schaefer-200, mapped 17->7) |  |
| `9a966eb` | `3ffec87` | 2026-10-21 | Empirical layer: length-binned weight nulls, group inference, run_empirical.py (exploratio |  |
| `3a44ef1` | `8b6ff48` | 2026-10-21 | NC figure caption computed from diagnostics; report link update |  |
| `2963750` | `b599db7` | 2026-10-21 | Certification rule amendment 1 (pre-results) | Amendment 1 |
| `7edf578` | `646ae87` | 2026-10-21 | Merge branch 'v03' into v0.2-refactor |  |
| `30e7ebb` | `0228ffc` | 2026-10-21 | Log firewall incident (Domhof 001, deleted unread) |  |
| `6d73b13` | `f98b415` | 2026-10-21 | Analysis plan v1 draft; primary-decision script (conjunction, H2, H3, Holm) with tests |  |
| `b16c2be` | `4e1f952` | 2026-10-21 | Confirmatory config (rewire_binary dropped, 10 workers; primary estimator placeholder) |  |
| `d537298` | `8a15909` | 2026-10-21 | Release preparation for v1.0.0: README, CITATION.cff, .zenodo.json, Makefile/reproduce.sh, |  |
| `c34d5b3` | `bd567a8` | 2026-10-21 | Track scfc/data package data (was ignored by unanchored 'data/' rule); stop tracking the S |  |
| `4d13bae` | `40807d6` | 2026-10-23 | Manuscript (results-ready, placeholders only) and figure/macro pipeline |  |
| `79a8e0a` | `4d13b92` | 2026-10-23 | Apply qc-rule-v1 exclusions in run_empirical (required for CONFIRMATORY); record in manife |  |
| `971462f` | `280b947` | 2026-10-23 | Plan draft aligned with code; affiliation unconfirmed placeholder |  |
| `bb3f0fe` | `23b9a57` | 2026-10-23 | Benchmark v1: calibration, weight-permutation null, Amendment-1 certification, max-T fix,  |  |
| `c7dfa2f` | `d38a0b6` | 2026-10-23 | FREEZE analysis plan v1 (post-certification contingency: C1/C2 co-primary; gSFC gradient d | FROZEN analysis plan v1 (cited in the OSF registration and the preprint) |
| `f320210` | `ea90576` | 2026-10-23 | Manuscript v1 (WIP): calibration framing around frozen plan v1; benchmark_macros.py (all b |  |
| `e31901a` | `6615e91` | 2026-10-23 | Manuscript v1 (WIP): changes/TODO file; remove assembly scaffolding |  |
| `7cde7dc` | `d17b63e` | 2026-10-23 | Pre-results fixes (before confirmatory outputs exist): plan §5 C2 sign rule in decide_prim | C2 sign rule (deviation DEV2) |
| `49a4d13` | `f4d36db` | 2026-10-23 | deviations.csv: DEV1 (C2 bootstrap operationalisation), DEV2 (C2 sign rule) — recorded bef |  |
| `e83824d` | `905ad51` | 2026-10-23 | OSF registration doi:10.17605/OSF.IO/A5XJC (osf.io/a5xjc) and unlock timeline in Methods;  |  |
| `ef4cc7e` | `c2f9b69` | 2026-10-23 | reproduce.sh: pin OpenBLAS/MKL/numba to 1 thread per worker (execution environment only) |  |
| `23b7ec1` | `d27e24f` | 2026-10-23 | CONFIRMATORY results (unlock osf.io/a5xjc): group-level outputs, decision.csv, input sha25 |  |
| `4dfdbf4` | `48e851f` | 2026-10-23 | Release metadata (CITATION.cff, .zenodo.json, README, REPRODUCE) for plan v1 outcome; repr |  |

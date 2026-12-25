# Agent instructions

`scfc` is the code for a preregistered preprint (see root `README.md`).
The docs index is `docs/README.md`: it owns doc status, ownership and
precedence (code and frozen records > current runbook > decision record >
historical report). A doc with no status header, date or index row is
unverified: check it against code before citing it.

## Frozen and exempt, never edit in a docs cleanup

- `docs/analysis_plan_v1.md` is byte-frozen: its SHA-256 is recorded in the
  OSF preregistration. Never edit, header, move or reformat it. A changed
  plan is a new versioned file with a new registration, never an edit.
- `configs/empirical_confirmatory.yaml` and
  `configs/empirical_confirmatory_secondary.yaml` are likewise registered
  byte-identical on OSF. Same rule.
- Decision records in `docs/decisions/` and
  `docs/certification_amendment_1.md` are dated records of what was decided
  before results were seen. Never rewrite them; supersede with a new dated
  decision. The amendment exists in two identical copies because both paths
  are cited (root README and `scfc/benchmark.py` cite
  `docs/certification_amendment_1.md`; the frozen plan and manuscript cite
  the `docs/decisions/` copy). Neither copy is edited, so they cannot drift;
  do not delete either while citations point at it.
- Evidence and upstream files keep their own licences and wording:
  `evidence/`, `tests/fixtures/*/DATA_NOTICE.md`, and the benchmark record
  `results/benchmark_v1/benchmark_v1_report.md` get no status headers and
  are never rewritten to match later conclusions.
- Generated output is never hand-edited: `manuscript/*_macros.tex`,
  `manuscript/results_keys.csv`, `manuscript/tables/`,
  `manuscript/figures/`, `confirmatory_results*/`, and the regenerated
  S-A axis table. Fix the generator or its inputs and regenerate; stamp new
  generated files with their generator.
- `legacy/` is v0.1, kept for the record, not imported, outputs invalid.

## Docs write rules

- One canonical owner per fact. Current commands and runtimes:
  `docs/REPRODUCE.md`. External inputs, versions, checksums and the split
  rule: `docs/DATA_PROVENANCE.md`. Hash mapping for the history rewrite:
  `docs/COMMIT_MAP.md`. Confirmatory claims: the frozen plan plus
  `confirmatory_results*/`, reported in the preprint, never restated as
  findings in a report. Other docs point at the owner and never copy its
  numbers.
- A new doc needs, in the same PR: an index row in `docs/README.md`, a
  `Status:` header, an owner line, and a supersedes or expiry line. No new
  top-level doc when an existing canonical doc owns the topic.
- Snapshots (run report, QC report, track report, audit, handoff) are born
  historical with a date and the split and version they cover. Never label
  one `Status: current`, and never point README or the index at one as
  current status. Exploration numbers are labelled EXPLORATORY and are
  never cited as evidence for or against the preregistered hypothesis.
- Entry points (root README, this file) point at `docs/README.md` and the
  current owners, never at a dated report.
- Fix or flag a wrong doc in the PR that found it. If a claim cannot be
  verified without rerunning an analysis or downloading gated data, label
  it unverified instead of repeating it.
- No secrets, no subject-level data, and no gated dataset content in docs.
  Do not set `SCFC_CONFIRMATORY_UNLOCK` for docs work, tests or exploration.

# Docs index

Status: current. Last verified: 2026-12-25 (classification only, analyses
not rerun). Owner: this index owns doc status and precedence for the repo.

Precedence: code and frozen records > current runbook > decision record >
historical report. A doc with no status header, date or row here is
unverified. Write rules live in `../AGENTS.md`.

## Current, v1.0.0

| doc | owns |
|---|---|
| `../README.md` | project entry point, status, firewall, data access, citation |
| `REPRODUCE.md` | every make target, inputs, outputs, measured runtimes |
| `DATA_PROVENANCE.md` | every external input, version, checksum, split rule |
| `../manuscript/README.md` | preprint source layout and mechanical filling |
| `../manuscript/figures/README.md` | confirmatory figure provenance |

## Frozen and decision records, never edited

| doc | note |
|---|---|
| `analysis_plan_v1.md` | frozen preregistered plan, SHA-256 recorded on OSF, byte-identical |
| `certification_amendment_1.md` | Amendment 1, 2026-10-21, pre-results; identical copy of the decisions record below, both paths cited, neither edited |
| `decisions/2026-10-21_certification_rule_amendment.md` | canonical dated copy of Amendment 1 |
| `decisions/2026-10-21_firewall_incident_domhof001.md` | firewall incident decision, subject 001 deleted unread, remains confirmatory |
| `COMMIT_MAP.md` | historical record mapping pre-publication to published hashes, complete for the one rewrite |

## Historical reports, dated evidence, not current status

| doc | covers |
|---|---|
| `README_data.md` | v0.2 DATA-track report; layout sections still cited, verify against code |
| `README_methods.md` | v0.2 METHODS-track summary, superseded by code and REPRODUCE |
| `methods_layer_report.md` | v0.2 methods validation; its benchmark-not-run statement is superseded |
| `exploration_report.md` | EXPLORATORY exploration-split pipeline report, not findings |
| `qc_report.md` | EXPLORATORY exploration-split QC, rule qc-rule-v1 |
| `../results/benchmark_v1/benchmark_v1_report.md` | benchmark v1 certification record, synthetic data, no pair admissible |
| `../legacy/README.md` | v0.1 modules kept for the record, outputs invalid |

## Evidence and upstream, own licences, no headers

| doc | note |
|---|---|
| `../evidence/cbig/README_project_to_individual.md` | upstream CBIG instructions, redistributed as node-order evidence |
| `../evidence/domhof_s200_Modifications.md` | Domhof release processing notes, CC BY 4.0 |
| `../tests/fixtures/domhof/DATA_NOTICE.md` | fixture licence and HCP terms notice |

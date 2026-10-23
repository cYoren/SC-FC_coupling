#!/usr/bin/env bash
# Reproduction driver for scfc v1.0.0. Every Makefile target calls this script; see docs/REPRODUCE.md.
#   ./reproduce.sh <target>      targets: env test fetch-exploration sa-axis exploration benchmark-smoke
#                                benchmark-v1 fetch-confirmatory confirmatory decide figures manuscript
#                                release-check all-exploratory
# Variables: ENV_NAME (default scfc), PYTHON (default python), WORKERS (benchmark override),
#            ACCEPT_HCP_TERMS=yes (required for Domhof downloads), SCFC_CONFIRMATORY_UNLOCK (confirmatory only;
#            never set it for any other target).
set -euo pipefail
cd "$(dirname "$0")"

ENV_NAME="${ENV_NAME:-scfc}"
PY="${PYTHON:-python}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
# OpenBLAS ignores OMP_NUM_THREADS in the locked env (8 threads per worker observed); with 6 process workers this
# oversubscribed 12 cores ~4x and slowed the confirmatory negative control ~10x. Pin every pool to 1 thread.
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}" NUMBA_NUM_THREADS="${NUMBA_NUM_THREADS:-1}"
export NUMBA_CACHE_DIR="${NUMBA_CACHE_DIR:-/tmp/numba_cache}"
EXPL_CFG=configs/empirical_exploration.yaml
CONF_CFG=configs/empirical_confirmatory.yaml
SA_CSV=configs/schaefer200_sa_axis.csv

die() { echo "reproduce.sh: $*" >&2; exit 2; }
unlock_set() { [[ -n "${SCFC_CONFIRMATORY_UNLOCK:-}" && -n "${SCFC_CONFIRMATORY_UNLOCK//[[:space:]]/}" ]]; }
require_locked() { if unlock_set; then die "SCFC_CONFIRMATORY_UNLOCK is set; unset it for '$1' (only confirmatory targets may carry it)."; fi; }
require_unlocked() { unlock_set || die "'$1' needs SCFC_CONFIRMATORY_UNLOCK=<frozen-plan identifier> (set only after the plan is frozen)."; }
require_hcp() { [[ "${ACCEPT_HCP_TERMS:-}" == "yes" ]] || die "Domhof data fall under the HCP WU-Minn Open Access Data Use Terms. Accept them, then rerun with ACCEPT_HCP_TERMS=yes."; }
require_sa() {
  [[ -f "$SA_CSV" ]] || die "$SA_CSV missing: run './reproduce.sh sa-axis' first."
  "$PY" - "$1" "$SA_CSV" <<'PYEOF'
import hashlib, sys, yaml
cfg = yaml.safe_load(open(sys.argv[1])); want = cfg["sa_axis"]["sha256"]
got = hashlib.sha256(open(sys.argv[2], "rb").read()).hexdigest()
sys.exit(0 if got == want else f"S-A axis sha256 {got} != config {want}")
PYEOF
}
primary_of() { "$PY" -c "import yaml,sys; print(yaml.safe_load(open(sys.argv[1]))['primary_estimator'])" "$1"; }

t_env() {
  command -v conda >/dev/null || die "conda not found (install Miniforge)."
  if conda env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then die "conda env '$ENV_NAME' exists; remove it or set ENV_NAME."; fi
  conda create --name "$ENV_NAME" --file locks/conda-linux-64.lock.txt --yes
  conda run -n "$ENV_NAME" pip install --no-deps -r locks/requirements-pip.txt
  conda run -n "$ENV_NAME" pip install --no-deps -e .
  echo "done: conda activate $ENV_NAME"
}
t_test() { require_locked test; "$PY" -m pytest -q; }
t_fetch_exploration() { require_locked fetch-exploration; require_hcp; "$PY" scripts/fetch_confirmatory.py --exploration --accept-hcp-terms; }
t_sa_axis() {
  "$PY" scripts/fetch_sa_axis.py                       # -> data/derived/schaefer200_sa_axis.csv (source sha256 checked)
  cp data/derived/schaefer200_sa_axis.csv "$SA_CSV"
  require_sa "$EXPL_CFG" && require_sa "$CONF_CFG" && echo "S-A axis regenerated; sha256 matches both configs."
}
t_exploration() {
  require_locked exploration; require_sa "$EXPL_CFG"
  "$PY" scripts/qc_empirical.py "$EXPL_CFG" exploration_results/qc
  "$PY" scripts/run_empirical.py "$EXPL_CFG"
  "$PY" scripts/sensitivity_empirical.py "$EXPL_CFG" exploration_results/qc/qc_exclusion.csv
  "$PY" scripts/decide_primary.py exploration_results --primary "$(primary_of "$EXPL_CFG")"
  echo "EXPLORATORY outputs in exploration_results/ (pipeline checks, not findings)."
}
t_benchmark_smoke() { require_locked benchmark-smoke; "$PY" -m scfc.benchmark configs/smoke.yaml ${WORKERS:+--workers "$WORKERS"}; }
t_benchmark_v1() { require_locked benchmark-v1; "$PY" -m scfc.benchmark configs/benchmark_v1.yaml ${WORKERS:+--workers "$WORKERS"}; }
t_fetch_confirmatory() { require_unlocked fetch-confirmatory; require_hcp; "$PY" scripts/fetch_confirmatory.py --accept-hcp-terms; }
t_confirmatory() {
  require_unlocked confirmatory; require_sa "$CONF_CFG"
  grep -q "__SET_AFTER_BENCHMARK_V1_CERTIFICATION__" "$CONF_CFG" && die "$CONF_CFG still has the primary-estimator placeholder."
  # qc-rule-v1 exclusions (plan §2) must reach the confirmatory run. run_empirical.py does not read
  # qc_exclusion.csv yet; refuse rather than silently analyse excluded subjects (docs/REPRODUCE.md, open item).
  grep -q "qc_exclusion" scripts/run_empirical.py || die "scripts/run_empirical.py does not apply qc-rule-v1 exclusions yet; wire them in before the confirmatory run."
  "$PY" scripts/qc_empirical.py "$CONF_CFG" confirmatory_results/qc
  "$PY" scripts/run_empirical.py "$CONF_CFG"
  "$PY" scripts/sensitivity_empirical.py "$CONF_CFG" confirmatory_results/qc/qc_exclusion.csv
  "$PY" scripts/run_empirical.py configs/empirical_confirmatory_secondary.yaml   # D2/D3 nulls (K = 200)
}
t_decide() { require_unlocked decide; "$PY" scripts/decide_primary.py confirmatory_results --primary "$(primary_of "$CONF_CFG")"; }
t_figures() {
  # every benchmark number/table, every confirmatory figure, table and number, from the output files
  "$PY" scripts/figures/benchmark_macros.py --bench results/benchmark_v1 --manuscript manuscript --configs configs/v1 \
      --synthetic results/synthetic_g0
  "$PY" scripts/figures/make_all.py --results confirmatory_results --results-secondary confirmatory_results_secondary \
      --qc confirmatory_results/qc --synthetic-g0 results/synthetic_g0/synthetic_g0_maps_mica.npz --manuscript manuscript
  "$PY" scripts/figures/fill_results.py --results confirmatory_results --results-secondary confirmatory_results_secondary \
      --qc confirmatory_results/qc --primary "$(primary_of "$CONF_CFG")" --out manuscript/results_macros.tex \
      --check-tex manuscript/main.tex --keys-csv manuscript/results_keys.csv
  "$PY" scripts/figures/make_tables.py --results confirmatory_results --qc confirmatory_results/qc \
      --primary "$(primary_of "$CONF_CFG")" --manuscript manuscript
}
t_manuscript() {
  [[ -f manuscript/main.tex ]] || die "manuscript/main.tex not present in this checkout."
  command -v tectonic >/dev/null || die "tectonic not found (conda install -c conda-forge tectonic)."
  (cd manuscript && tectonic main.tex)
}
t_release_check() {
  "$PY" -c "import json; json.load(open('.zenodo.json')); print('.zenodo.json: valid JSON')"
  if command -v cffconvert >/dev/null; then cffconvert --validate -i CITATION.cff; else echo "cffconvert not installed: pip install cffconvert"; fi
  echo "TODO markers left:"; grep -n "TODO" CITATION.cff .zenodo.json README.md || true
  if grep -q "TODO" .zenodo.json; then die ".zenodo.json still contains TODO identifiers: fill or delete them before tagging (Zenodo rejects invalid DOIs)."; fi
  if git ls-files --error-unmatch "$SA_CSV" >/dev/null 2>&1; then die "$SA_CSV is tracked by git; the S-A axis must not be redistributed (release_checklist.md step 1)."; fi
  echo "release-check passed"
}
t_all_exploratory() { t_test; t_benchmark_smoke; t_fetch_exploration; t_sa_axis; t_exploration; }

target="${1:-}"; [[ -n "$target" ]] || { sed -n 2,8p "$0"; exit 1; }
fn="t_${target//-/_}"
declare -F "$fn" >/dev/null || die "unknown target '$target'"
"$fn"

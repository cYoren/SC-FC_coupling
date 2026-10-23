#!/usr/bin/env python
"""Fill every \\RESULT{} key of manuscript/main.tex from results files, mechanically.

Writes a LaTeX file of ``\\setresult{<key>}{<value>}`` lines and (optionally) the key map results_keys.csv.
Fails loudly (exit 2) when any key used in main.tex is not in the key specification, or when any specified key
of a requested section cannot be computed from the supplied files.

Key grammar:  <source file>:<selector>:<quantity>   e.g.  decision.csv:mica-mics:rho_SA
``primary`` inside a selector is resolved to the primary estimator (``--primary`` or decision.csv), ``raw`` to
raw_pearson_nonzero.  The key text itself never changes, so main.tex does not depend on which estimator was certified.

Firewall: the output file name must start with ``EXPLORATORY_`` if and only if the results carry the label
EXPLORATORY.  main.tex inputs only ``results_macros.tex`` (never an EXPLORATORY_* file).

Usage (confirmatory, after decide_primary.py):
  python scripts/figures/fill_results.py --results confirmatory_results --qc qc_confirmatory \\
      --benchmark benchmark_v1_out --benchmark-config configs/benchmark_v1.yaml \\
      --out manuscript/results_macros.tex --check-tex manuscript/main.tex
Key map only:
  python scripts/figures/fill_results.py --keys-only --keys-csv manuscript/results_keys.csv
"""
from __future__ import annotations

import argparse
import hashlib
import math
import re
import sys
import zlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

DATASETS = ["mica-mics", "domhof-ebrains"]
RAW = "raw_pearson_nonzero"
MASTER_SEED = 20261021          # analysis plan §9
N_BOOT_DIFF = 10000             # plan §4 (same resample count as the primary CI)
ALPHA = 0.05
SECTIONS = ("empirical",)   # benchmark numbers: scripts/figures/benchmark_macros.py -> benchmark_macros.tex


class MissingKey(RuntimeError):
    pass


# ============================================================================== formatting
def _num(x, nd=3):
    x = float(x)
    if not math.isfinite(x):
        raise MissingKey(f"non-finite value {x}")
    s = f"{abs(x):.{nd}f}"
    return ("\\ensuremath{-}" if x < 0 and float(s) != 0 else "") + s


def fmt(value, kind):
    if kind == "int":
        return str(int(round(float(value))))
    if kind.startswith("f"):                       # f2, f3, f4
        return _num(value, int(kind[1:]))
    if kind == "pct1":
        return _num(100 * float(value), 1) + "\\%"
    if kind == "p":                                # p-value: 3 significant digits, scientific below 1e-3
        v = float(value)
        if not math.isfinite(v):
            raise MissingKey("non-finite p")
        if v >= 1e-3:
            return f"{v:.3g}" if v < 0.995 else f"{v:.3f}"
        m, e = f"{v:.2e}".split("e")
        return f"\\ensuremath{{{m}\\times10^{{{int(e)}}}}}"
    if kind == "prel":                             # p with its relation sign; exact binomial tails can underflow to 0
        v = float(value)
        if not math.isfinite(v):
            raise MissingKey("non-finite p")
        return "\\ensuremath{<10^{-300}}" if v < 1e-300 else "\\ensuremath{=}\\," + fmt(v, "p")
    if kind == "sci":
        m, e = f"{float(value):.2e}".split("e")
        return f"\\ensuremath{{{m}\\times10^{{{int(e)}}}}}"
    if kind == "met":
        return "met" if _bool(value) else "not met"
    if kind == "supported":
        return "supported" if _bool(value) else "not supported"
    if kind == "yesno":
        return "yes" if _bool(value) else "no"
    if kind == "text":
        return tex_escape(str(value))
    if kind == "tt":
        return "\\texttt{" + tex_escape(str(value)) + "}"
    raise ValueError(kind)


def _bool(v):
    if isinstance(v, str):
        if v.strip().lower() in ("true", "1"):
            return True
        if v.strip().lower() in ("false", "0"):
            return False
        raise MissingKey(f"not a boolean: {v!r}")
    return bool(v)


def tex_escape(s):
    return (s.replace("\\", "\\textbackslash{}").replace("_", "\\_").replace("%", "\\%").replace("&", "\\&")
            .replace("#", "\\#").replace("$", "\\$"))


# ============================================================================== key specification
@dataclass
class Key:
    name: str
    section: str
    source: str          # file name inside the results/qc/benchmark directory
    derivation: str      # human-readable column / computation
    kind: str            # formatter
    description: str


def build_spec(g_levels=None):
    K = []

    def add(*a):
        K.append(Key(*a))

    for ds in DATASETS:
        # ---- decision.csv (scripts/decide_primary.py) — primary endpoint, H2, H3
        dcols = [
            ("primary_estimator", "tt", "primary estimator used by decide_primary.py"),
            ("n_subjects", "int", "subjects entering the group map after qc-rule-v1 exclusions"),
            ("rho_SA", "f3", "primary endpoint: Spearman rho(group primary-estimator map, S-A axis)"),
            ("boot_bca_lo", "f3", "subject-bootstrap BCa 95% CI lower bound of rho_SA"),
            ("boot_bca_hi", "f3", "subject-bootstrap BCa 95% CI upper bound of rho_SA"),
            ("p_spin_vasa", "p", "conjunction (i): spin test p (Vasa assignment)"),
            ("p_smash", "p", "conjunction (ii): BrainSMASH p"),
            ("p_weightperm", "p", "conjunction (iii): SC weight-permutation null p (equal-tail)"),
            ("K_null", "int", "number of weight-permutation null replicates"),
            ("conjunction_met", "met", "all three conjunction tests p < 0.05"),
            ("raw_rho_SA", "f3", "raw regional SFC (raw_pearson_nonzero) rho with the S-A axis"),
            ("h2_raw_reject_rate", "f3", "H2: BrainSMASH rejection rate of the raw estimator under the weight null"),
            ("h2_p_raw_gt_band", "prel", "H2: exact one-sided binomial p, raw rate > 0.075"),
            ("h2_p_raw_holm", "prel", "H2: Holm-adjusted p (family {H2, H3} within dataset)"),
            ("h2_primary_reject_rate", "f3", "H2: BrainSMASH rejection rate of the primary estimator under the weight null"),
            ("h2_p_primary_gt_band", "prel", "H2: exact one-sided binomial p, primary rate > 0.075"),
            ("h2_supported", "supported", "H2 decision"),
            ("h3_obs_dr2", "f4", "H3: mean held-out-subject Delta R^2 (subject-centred, full interaction)"),
            ("h3_null_q95", "f4", "H3: 95th percentile of the weight-null Delta R^2 distribution"),
            ("h3_p", "p", "H3: upper-tail permutation p"),
            ("h3_p_holm", "p", "H3: Holm-adjusted p"),
            ("h3_supported", "supported", "H3 decision"),
            # frozen plan v1 names (decide_primary.py): C1 = raw-SFC miscalibration (h2_raw_* columns),
            # C2 = held-out SC information beyond geometry (h3_* columns), D1 = gSFC conjunction (descriptive)
            ("C1_supported", "supported", "C1 decision: Holm-adjusted binomial p < 0.05 (plan v1 §4)"),
            ("C2_supported", "supported", "C2 decision: Holm-adjusted permutation p < 0.05 (plan v1 §4)"),
            ("D1_conjunction_met", "met", "D1 (descriptive, gSFC not certified): spin, BrainSMASH and weight-null p all < 0.05"),
        ]
        for c, kind, desc in dcols:
            add(f"decision.csv:{ds}:{c}", "empirical", "decision.csv", f"row dataset=={ds}; column {c}", kind,
                f"{ds}: {desc}")
        # ---- group_sa.csv (run_empirical.py) — raw estimator and descriptive extras
        for est in ("raw", "primary"):
            for c, kind, desc in [("rho", "f3", "Spearman rho with S-A axis"),
                                  ("boot_bca_lo", "f3", "BCa 95% CI lower"), ("boot_bca_hi", "f3", "BCa 95% CI upper"),
                                  ("p_spin_vasa", "p", "spin p (Vasa)"), ("p_spin_hungarian", "p", "spin p (Hungarian; exploratory variant)"),
                                  ("p_smash", "p", "BrainSMASH p"), ("n_nodes", "int", "valid nodes in group map"),
                                  ("n_sig_fdr", "int", "nodes with FDR q < 0.05 (one-sample t across subjects; D4)"),
                                  ("n_pos_sig_fdr", "int", "positive nodes with FDR q < 0.05 (D4)")]:
                add(f"group_sa.csv:{ds}:{est}:{c}", "empirical", "group_sa.csv",
                    f"row dataset=={ds}, estimator=={est}; column {c}", kind, f"{ds}, {est} estimator: {desc}")
        # ---- negative_control_reps.csv — rejection rates with Clopper-Pearson CIs, null rho distributions
        for null in ("weightperm", "weightperm_strength", "mismatch"):
            for est in ("raw", "primary"):
                base = f"negative_control_reps.csv:{ds}:{null}:{est}"
                for q, kind, desc in [
                        ("K", "int", "replicates"),
                        ("reject_smash", "f3", "fraction of replicates with BrainSMASH p < 0.05"),
                        ("reject_smash_cp_lo", "f3", "Clopper-Pearson 95% CI lower"),
                        ("reject_smash_cp_hi", "f3", "Clopper-Pearson 95% CI upper"),
                        ("reject_spin", "f3", "fraction with spin (Vasa) p < 0.05"),
                        ("reject_spin_hungarian", "f3", "fraction with spin (Hungarian) p < 0.05"),
                        ("rho_mean", "f3", "mean null rho(map, S-A)"), ("rho_sd", "f3", "SD of null rho"),
                        ("rho_q025", "f3", "2.5% quantile of null rho"), ("rho_q975", "f3", "97.5% quantile of null rho"),
                        ("p_obs_equal_tail", "p", "observed rho vs this null, equal-tail p (descriptive unless weightperm/primary)")]:
                    add(f"{base}:{q}", "empirical", "negative_control_reps.csv",
                        f"rows dataset=={ds}, null=={null}, estimator=={est}; {q}", kind,
                        f"{ds}, {null} null, {est} estimator: {desc}")
        add(f"negative_control_reps.csv:{ds}:weightperm:any:dr2_null_median", "empirical", "negative_control_reps.csv",
            f"rows dataset=={ds}, null==weightperm, one row per rep; median of heldout_dr2_subject_mean", "f4",
            f"{ds}: median of the weight-null held-out Delta R^2 (C2 null)")
        add(f"negative_control_reps.csv:{ds}:weightperm:any:dr2_obs_minus_null_median", "empirical",
            "negative_control_reps.csv", "decision.csv h3_obs_dr2 minus the weight-null median", "f4",
            f"{ds}: observed Delta R^2 minus null median (sign used by the C2 replication rule, plan v1 §5)")
        # ---- C2 magnitude (plan v1 §4): Delta R^2, geometry-only R^2, their ratio; subject bootstrap over held-out subjects
        for q, kind, desc in [("r2_geo_mean", "f4", "mean held-out R^2 of the geometry-only model"),
                              ("ratio", "f3", "mean Delta R^2 / mean geometry-only R^2"),
                              ("dr2_boot_lo", "f4", "Delta R^2 subject-bootstrap 95% CI lower"),
                              ("dr2_boot_hi", "f4", "Delta R^2 subject-bootstrap 95% CI upper"),
                              ("ratio_boot_lo", "f3", "ratio subject-bootstrap 95% CI lower"),
                              ("ratio_boot_hi", "f3", "ratio subject-bootstrap 95% CI upper")]:
            add(f"heldout_dr2.csv:{ds}:subject-full:{q}", "empirical", "heldout_dr2.csv",
                f"rows dataset=={ds}, center==subject, interaction_requested==full; {q} (percentile bootstrap over "
                f"held-out subjects, {N_BOOT_DIFF} resamples, seed [{MASTER_SEED}, crc32('{ds}'), crc32('boot_c2')])", kind,
                f"{ds}: C2 magnitude, {desc}")
        # ---- D5: QC-flag sensitivity (scripts/sensitivity_empirical.py, analysis s1_drop_flagged)
        for est in ("raw", "primary"):
            for q, kind, desc in [("rho", "f3", "rho with S-A axis"), ("p_spin_vasa", "p", "spin p"),
                                  ("p_smash", "p", "BrainSMASH p"), ("n_subjects", "int", "subjects retained")]:
                add(f"group_sa_sensitivity.csv:{ds}:{est}:{q}", "empirical", "group_sa_sensitivity.csv",
                    f"rows dataset=={ds}, analysis==s1_drop_flagged, estimator=={est}; {q}", kind,
                    f"{ds}, D5 flagged subjects dropped, {est}: {desc}")
        # ---- null_sc_diagnostics.csv — what the SC nulls changed
        for q, kind, desc in [("weightperm:frac_weight_changed_mean", "pct1", "mean fraction of edge weights changed"),
                              ("weightperm:frac_weight_changed_min", "pct1", "minimum fraction of edge weights changed"),
                              ("weightperm:frac_binary_moved_max", "pct1", "maximum fraction of binary edges moved (must be 0)"),
                              ("weightperm_strength:strength_rel_err_median", "sci", "median relative node-strength error after annealing"),
                              ("weightperm_strength:strength_rel_err_max", "sci", "maximum relative node-strength error"),
                              ("weightperm:strength_corr_median", "f3", "median correlation of null vs observed node strength (plain weight permutation)")]:
            add(f"null_sc_diagnostics.csv:{ds}:{q}", "empirical", "null_sc_diagnostics.csv", q, kind, f"{ds}: {desc}")
        # ---- heldout_dr2.csv — descriptive held-out Delta R^2
        for cen in ("subject", "none"):
            for q, kind, desc in [("mean", "f4", "mean"), ("min", "f4", "minimum over held-out subjects"),
                                  ("max", "f4", "maximum"), ("n_positive", "int", "subjects with Delta R^2 > 0"),
                                  ("n", "int", "held-out subjects")]:
                add(f"heldout_dr2.csv:{ds}:{cen}-full:{q}", "empirical", "heldout_dr2.csv",
                    f"rows dataset=={ds}, center=={cen}, interaction_requested==full; delta_r2 {q}", kind,
                    f"{ds}: held-out Delta R^2 ({cen}-centred, full interaction) {desc}")
        # ---- subject_maps.csv — secondary descriptive: primary minus raw rho with paired subject bootstrap
        for q, kind, desc in [("diff", "f3", "rho_SA(primary) - rho_SA(raw)"),
                              ("diff_bca_lo", "f3", "paired subject-bootstrap BCa 95% CI lower"),
                              ("diff_bca_hi", "f3", "paired subject-bootstrap BCa 95% CI upper")]:
            add(f"subject_maps.csv:{ds}:rho_primary_minus_raw:{q}", "empirical", "subject_maps.csv",
                f"Fisher-z group maps of primary and raw estimators over the same bootstrap resample of subjects "
                f"({N_BOOT_DIFF} resamples, seed [{MASTER_SEED}, crc32('{ds}'), crc32('boot_diff')]); {q}", kind,
                f"{ds}: {desc}")
        # ---- qc_exclusion.csv (scripts/qc_empirical.py)
        for q, kind, desc in [("n_total", "int", "subjects assessed"), ("n_excluded", "int", "subjects excluded (R1-R6)"),
                              ("n_flagged", "int", "subjects with any sensitivity flag (F1-F4)")]:
            add(f"qc_exclusion.csv:{ds}:{q}", "empirical", "qc_exclusion.csv", f"rows dataset=={ds}; {q}", kind,
                f"{ds}: {desc}")
        for q, kind, desc in [("sc_density_min", "f3", "minimum SC density (upper triangle) among analysed subjects"),
                              ("sc_density_max", "f3", "maximum SC density among analysed subjects"),
                              ] + ([("T_min", "int", "minimum number of fMRI volumes"),
                                    ("T_max", "int", "maximum number of fMRI volumes")] if ds == "mica-mics" else []):
            add(f"qc_metrics.csv:{ds}:{q}", "empirical", "qc_metrics.csv",
                f"rows dataset=={ds} and not excluded in qc_exclusion.csv; {q}", kind, f"{ds}: {desc}")
    add("decision.csv:all:replication_success", "empirical", "decision.csv",
        "column replication_success (identical in both rows)", "met", "legacy gradient replication rule (D1 context only)")
    for c in ("C1_replicated", "C2_replicated"):
        add(f"decision.csv:all:{c}", "empirical", "decision.csv", f"column {c} (identical in both rows)", "yesno",
            f"{c[:2]} replication in Domhof (plan v1 §5)")
    return K



# ============================================================================== computation helpers
def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def clopper_pearson(k, n, a=0.05):
    from scipy.stats import beta
    lo = 0.0 if k == 0 else beta.ppf(a / 2, k, n - k + 1)
    hi = 1.0 if k == n else beta.ppf(1 - a / 2, k + 1, n - k)
    return float(lo), float(hi)


def equal_tail_p(null, obs):
    null = np.asarray(null, float)
    K = null.size
    lo = (1 + np.sum(null <= obs)) / (K + 1)
    hi = (1 + np.sum(null >= obs)) / (K + 1)
    return float(min(1.0, 2 * min(lo, hi)))


def seed_for(master, *parts):
    return np.random.default_rng([int(master)] + [zlib.crc32(str(p).encode()) for p in parts])


def boot_diff(sm, ds, primary, sa):
    """Paired subject bootstrap of rho(primary map) - rho(raw map); Fisher-z group means (plan §3)."""
    from scipy import stats
    out = {}
    d = sm[sm.dataset == ds]
    mats = {}
    for est in (primary, RAW):
        w = d[d.estimator == est].pivot(index="subject", columns="node", values="value").sort_index()
        mats[est] = np.arctanh(np.clip(w.to_numpy(float), -0.999999, 0.999999))
    if list(mats[primary].shape) != list(mats[RAW].shape):
        raise MissingKey("subject_maps: primary and raw maps differ in shape")
    sa = np.asarray(sa, float)

    def rho(Z, ix):
        g = np.nanmean(Z[ix], 0)
        v = np.isfinite(g)
        return stats.spearmanr(g[v], sa[v])[0]

    def stat(ix):
        ix = np.asarray(ix, dtype=np.int64)
        return rho(mats[primary], ix) - rho(mats[RAW], ix)

    n = mats[RAW].shape[0]
    full = np.arange(n)
    res = stats.bootstrap((np.arange(n, dtype=float),), stat, n_resamples=N_BOOT_DIFF, vectorized=False,
                          method="BCa", rng=seed_for(MASTER_SEED, ds, "boot_diff"))
    out["diff"] = stat(full)
    out["diff_bca_lo"] = float(res.confidence_interval.low)
    out["diff_bca_hi"] = float(res.confidence_interval.high)
    return out


class Sources:
    def __init__(self, results, qc=None, bench=None, cert_amended="certification_amended.csv", secondary=None):
        self.dirs = {"results": Path(results) if results else None, "qc": Path(qc) if qc else None,
                     "bench": Path(bench) if bench else None, "secondary": Path(secondary) if secondary else None}
        self.cert_amended = cert_amended
        self.cache, self.used = {}, {}

    def path(self, fname):
        where = {"qc_exclusion.csv": "qc", "qc_metrics.csv": "qc", "summary.csv": "bench", "certification.csv": "bench",
                 "certification_amended.csv": "bench", "secondary:negative_control_reps.csv": "secondary",
                 "secondary:null_sc_diagnostics.csv": "secondary"}.get(fname, "results")
        if fname.startswith("secondary:"):
            fname = fname.split(":", 1)[1]
        d = self.dirs[where]
        if d is None:
            raise MissingKey(f"no {where} directory supplied for {fname}")
        if fname == "certification_amended.csv":
            fname = self.cert_amended
        p = d / fname
        if not p.exists():
            raise MissingKey(f"file not found: {p}")
        return p

    def df(self, fname):
        if fname not in self.cache:
            p = self.path(fname)
            self.cache[fname] = pd.read_csv(p, low_memory=False)
            self.used[fname] = (str(p), _sha(p))
        return self.cache[fname]


def resolve_est(sel, primary):
    return {"raw": RAW, "primary": primary}.get(sel, sel)


def compute(key: Key, S: Sources, primary: str, cfg: dict):
    parts = key.name.split(":")
    f = parts[0]
    if f == "decision.csv":
        d = S.df(f)
        if parts[1] == "all":
            v = d[parts[2]].unique()
            if len(v) != 1:
                raise MissingKey("replication_success differs between rows")
            return v[0]
        r = d[d.dataset == parts[1]]
        if len(r) != 1:
            raise MissingKey(f"decision.csv has {len(r)} rows for {parts[1]}")
        return r[parts[2]].iloc[0]
    if f == "group_sa.csv":
        d = S.df(f)
        r = d[(d.dataset == parts[1]) & (d.estimator == resolve_est(parts[2], primary))]
        if len(r) != 1:
            raise MissingKey(f"group_sa.csv: {len(r)} rows for {parts[1]}/{parts[2]}")
        return r[parts[3]].iloc[0]
    if f == "negative_control_reps.csv":
        ds, null, est, q = parts[1], parts[2], resolve_est(parts[3], primary), parts[4]
        # D2/D3 nulls (K = 200) come from the secondary run (configs/empirical_confirmatory_secondary.yaml)
        d = S.df("secondary:negative_control_reps.csv" if null in ("weightperm_strength", "mismatch") else f)
        if q in ("dr2_null_median", "dr2_obs_minus_null_median"):
            r = d[(d.dataset == ds) & (d.null == null)].drop_duplicates("rep").heldout_dr2_subject_mean.astype(float)
            if len(r) == 0:
                raise MissingKey(f"negative_control_reps.csv: no held-out rows for {ds}/{null}")
            if q == "dr2_null_median":
                return r.median()
            dec = S.df("decision.csv")
            return float(dec[dec.dataset == ds].h3_obs_dr2.iloc[0]) - r.median()
        r = d[(d.dataset == ds) & (d.null == null) & (d.estimator == est)]
        if len(r) == 0:
            raise MissingKey(f"negative_control_reps.csv: no rows for {ds}/{null}/{est}")
        K = len(r)
        if q == "K":
            return K
        if q.startswith("reject_smash"):
            k = int((r.p_smash < ALPHA).sum())
            if q == "reject_smash":
                return k / K
            lo, hi = clopper_pearson(k, K)
            return lo if q.endswith("lo") else hi
        if q == "reject_spin":
            return float((r.p_spin_vasa < ALPHA).mean())
        if q == "reject_spin_hungarian":
            return float((r.p_spin_hungarian < ALPHA).mean())
        if q == "rho_mean":
            return r.rho.mean()
        if q == "rho_sd":
            return r.rho.std(ddof=1)
        if q == "rho_q025":
            return r.rho.quantile(0.025)
        if q == "rho_q975":
            return r.rho.quantile(0.975)
        if q == "p_obs_equal_tail":
            g = S.df("group_sa.csv")
            o = g[(g.dataset == ds) & (g.estimator == est)]
            if len(o) != 1:
                raise MissingKey("observed rho missing in group_sa.csv")
            return equal_tail_p(r.rho, float(o.rho.iloc[0]))
    if f == "null_sc_diagnostics.csv":
        ds, null, q = parts[1], *parts[2:4]
        # D2/D3 nulls (K = 200) come from the secondary run, like negative_control_reps.csv above
        d = S.df("secondary:null_sc_diagnostics.csv" if null in ("weightperm_strength", "mismatch") else f)
        r = d[(d.dataset == ds) & (d.null == null)]
        if len(r) == 0:
            raise MissingKey(f"null_sc_diagnostics.csv: no rows for {ds}/{null}")
        col, stat = q.rsplit("_", 1)
        if col not in r:
            raise MissingKey(f"column {col} missing")
        x = r[col].astype(float)
        return {"mean": x.mean(), "min": x.min(), "max": x.max(), "median": x.median()}[stat]
    if f == "heldout_dr2.csv":
        d = S.df(f)
        ds, (cen, inter), q = parts[1], parts[2].split("-"), parts[3]
        rr = d[(d.dataset == ds) & (d.center == cen) & (d.interaction_requested == inter)]
        r = rr.delta_r2.astype(float)
        if len(r) == 0:
            raise MissingKey(f"heldout_dr2.csv: no rows for {ds}/{cen}/{inter}")
        if q in ("r2_geo_mean", "ratio", "dr2_boot_lo", "dr2_boot_hi", "ratio_boot_lo", "ratio_boot_hi"):
            ck = ("boot_c2", ds, cen, inter)
            if ck not in S.cache:
                dr2, r2g = r.to_numpy(), rr.r2_geo.astype(float).to_numpy()
                g = seed_for(MASTER_SEED, ds, "boot_c2")
                ix = g.integers(0, len(dr2), size=(N_BOOT_DIFF, len(dr2)))
                bd, bg = dr2[ix].mean(1), r2g[ix].mean(1)
                S.cache[ck] = dict(r2_geo_mean=r2g.mean(), ratio=dr2.mean() / r2g.mean(),
                                   dr2_boot_lo=np.quantile(bd, 0.025), dr2_boot_hi=np.quantile(bd, 0.975),
                                   ratio_boot_lo=np.quantile(bd / bg, 0.025), ratio_boot_hi=np.quantile(bd / bg, 0.975))
            return S.cache[ck][q]
        return {"mean": r.mean(), "min": r.min(), "max": r.max(), "n_positive": int((r > 0).sum()), "n": len(r)}[q]
    if f == "group_sa_sensitivity.csv":
        d = S.df(f)
        r = d[(d.dataset == parts[1]) & (d.analysis == "s1_drop_flagged") & (d.estimator == resolve_est(parts[2], primary))]
        if len(r) != 1:
            raise MissingKey(f"group_sa_sensitivity.csv: {len(r)} rows for {parts[1]}/{parts[2]}")
        return r[parts[3]].iloc[0]
    if f == "subject_maps.csv":
        ck = ("boot_diff", parts[1])
        if ck not in S.cache:
            sm = S.df(f)
            gn = S.df("group_nodes.csv")
            sa = gn[(gn.dataset == parts[1]) & (gn.estimator == RAW)].sort_values("node").sa_axis.to_numpy()
            S.cache[ck] = boot_diff(sm, parts[1], primary, sa)
        return S.cache[ck][parts[3]]
    if f == "qc_metrics.csv":
        d = S.df(f)
        ex = S.df("qc_exclusion.csv")
        keep = set(ex[(ex.dataset == parts[1]) & ~ex.exclude.map(_bool)].subject.astype(str))
        r = d[(d.dataset == parts[1]) & d.subject.astype(str).isin(keep)]
        if len(r) == 0:
            raise MissingKey(f"qc_metrics.csv: no rows for {parts[1]}")
        col, stat = parts[2].rsplit("_", 1)
        if col not in r or r[col].isna().all():
            raise MissingKey(f"qc_metrics.csv: column {col} missing or empty for {parts[1]}")
        return getattr(r[col].astype(float), stat)()
    if f == "qc_exclusion.csv":
        d = S.df(f)
        r = d[d.dataset == parts[1]]
        if len(r) == 0:
            raise MissingKey(f"qc_exclusion.csv: no rows for {parts[1]}")
        q = parts[2]
        if q == "n_total":
            return len(r)
        if q == "n_excluded":
            return int(r.exclude.map(_bool).sum())
        if q == "n_flagged":
            return int(r.sensitivity_flags.fillna("").astype(str).str.len().gt(0).sum())
    if f == "summary.csv":
        s = S.df(f)
        if parts[1] == "all":
            nr = s[s.metric == "node_reject"]
            q = parts[2]
            if q == "n_reps_min":
                return nr.n_reps.min()
            if q == "n_reps_max":
                return nr.n_reps.max()
            if q == "n_cells":
                return s.cell.nunique()
            if q == "n_null_cells":
                return s[(s.g == 0) & (s.scenario != "S8")].cell.nunique()
        est, inf = parts[1].split("|")
        est = resolve_est(est, primary)
        metric, which = parts[2], parts[3]
        r = s[(s.estimator == est) & (s.inference == inf) & (s.metric == metric)]
        if which.startswith("null_"):
            r = r[(r.g == 0) & (r.scenario != "S8")]
            if len(r) == 0:
                raise MissingKey(f"summary.csv: no null-cell rows for {est}/{inf}/{metric}")
            return {"null_min": r["mean"].min(), "null_max": r["mean"].max(),
                    "null_absmax": r["mean"].abs().max()}[which]
        _, gen, lvl = which.split("-")
        gv = cfg.get("g_levels", {}).get(lvl)
        if gv is None:
            raise MissingKey("g_levels not available (pass --benchmark-config)")
        r = r[r.cell == f"S4_{gen}_g{float(gv):.2f}"]
        if len(r) != 1:
            raise MissingKey(f"summary.csv: {len(r)} rows for S4_{gen}_g{float(gv):.2f}")
        return r["mean"].iloc[0]
    if f in ("certification.csv", "certification_amended.csv"):
        c = S.df(f)
        if "admissible" not in c:
            raise MissingKey(f"{f}: no 'admissible' column")
        adm = c[c.admissible.map(_bool)]
        q = parts[2]
        if q == "n_admissible":
            return len(adm)
        if q == "n_pairs":
            return len(c)
        if q == "admissible_list":
            cols = [x for x in ("estimator", "inference", "calibration") if x in c]
            lst = sorted("|".join(str(r[x]) for x in cols) for _, r in adm.iterrows())
            return "; ".join(lst) if lst else "none"
    raise MissingKey(f"no rule for key {key.name}")


# ============================================================================== outcomes (conditional text)
def outcome_lines(dec, gsa, primary):
    """\\setoutcome{<name>}{<value>} for the conditional text blocks (\\IFOUTCOME) in main.tex."""
    tag = {"mica-mics": "mica", "domhof-ebrains": "hcp"}
    out = []
    for _, r in dec.iterrows():
        t = tag[r.dataset]
        out.append(f"\\setoutcome{{H2-{t}}}{{{'supported' if _bool(r.h2_supported) else 'not-supported'}}}")
        out.append(f"\\setoutcome{{H3-{t}}}{{{'supported' if _bool(r.h3_supported) else 'not-supported'}}}")
        out.append(f"\\setoutcome{{conj-{t}}}{{{'met' if _bool(r.conjunction_met) else 'not-met'}}}")
        out.append(f"\\setoutcome{{sign-{t}}}{{{'positive' if r.rho_SA > 0 else ('negative' if r.rho_SA < 0 else 'zero')}}}")
        same = np.sign(r.rho_SA) == np.sign(r.raw_rho_SA)
        out.append(f"\\setoutcome{{reversal-{t}}}{{{'no' if same else 'yes'}}}")
        for c in ("C1", "C2"):
            out.append(f"\\setoutcome{{{c}-{t}}}{{{'supported' if _bool(r[f'{c}_supported']) else 'not-supported'}}}")
        out.append(f"\\setoutcome{{D1-{t}}}{{{'met' if _bool(r.D1_conjunction_met) else 'not-met'}}}")
    m = dec.set_index("dataset")
    if {"mica-mics", "domhof-ebrains"} <= set(m.index):
        same = np.sign(m.loc["domhof-ebrains", "rho_SA"]) == np.sign(m.loc["mica-mics", "rho_SA"])
        partial = bool(same and not _bool(m.loc["domhof-ebrains", "conjunction_met"]))
        out.append(f"\\setoutcome{{partial-replication}}{{{'yes' if partial else 'no'}}}")
    for c in ("C1", "C2"):
        if f"{c}_replicated" in dec:
            out.append(f"\\setoutcome{{{c}-replicated}}{{{'yes' if _bool(dec[f'{c}_replicated'].iloc[0]) else 'no'}}}")
    if "replication_success" in dec:
        out.append(f"\\setoutcome{{replication}}{{{'met' if _bool(dec.replication_success.iloc[0]) else 'not-met'}}}")
    return out


# ============================================================================== main
def keys_in_tex(path):
    txt = Path(path).read_text()
    txt = "\n".join(re.sub(r"(?<!\\)%.*", "", line) for line in txt.splitlines())   # drop comments, keep \%
    return sorted(set(re.findall(r"\\RESULT\{([^{}]+)\}", txt)))


def write_keys_csv(spec, path, used=None):
    used = set(used or [])
    pd.DataFrame([dict(macro=f"\\RESULT{{{k.name}}}", key=k.name, used_in_main_tex=k.name in used,
                       section=k.section, source_file=k.source,
                       column_or_derivation=k.derivation, format=k.kind, description=k.description)
                  for k in spec]).to_csv(path, index=False)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", help="run_empirical.py output dir (decision.csv, group_sa.csv, ...)")
    ap.add_argument("--qc", help="qc_empirical.py output dir (qc_exclusion.csv)")
    ap.add_argument("--results-secondary", help="secondary run dir (weightperm_strength + mismatch, K = 200; D2/D3)")
    ap.add_argument("--benchmark", help="scfc.benchmark output dir (summary.csv, certification*.csv)")
    ap.add_argument("--benchmark-config", help="benchmark YAML (for g_levels); <benchmark>/config_resolved.json wins")
    ap.add_argument("--cert-amended", default="certification_amended.csv",
                    help="file name of the Amendment-1 certification table inside --benchmark")
    ap.add_argument("--primary", default="auto", help="primary estimator; 'auto' = decision.csv primary_estimator")
    ap.add_argument("--sections", default="empirical")
    ap.add_argument("--out", help="output .tex (must start with EXPLORATORY_ iff results are EXPLORATORY)")
    ap.add_argument("--check-tex", help="main.tex: every \\RESULT key used there must be in the specification")
    ap.add_argument("--keys-csv", help="write the key map (macro -> source file/column -> description)")
    ap.add_argument("--keys-only", action="store_true")
    a = ap.parse_args(argv)

    cfg = {}
    resolved = Path(a.benchmark) / "config_resolved.json" if a.benchmark else None
    if resolved is not None and resolved.exists():          # the configuration the benchmark actually ran with
        import json
        cfg = json.loads(resolved.read_text())
    elif a.benchmark_config:
        import yaml
        cfg = yaml.safe_load(open(a.benchmark_config)) or {}
    spec = build_spec(cfg.get("g_levels"))
    names = {k.name for k in spec}
    if a.keys_csv:
        write_keys_csv(spec, a.keys_csv, keys_in_tex(a.check_tex) if a.check_tex else None)
        print(f"key map: {len(spec)} keys -> {a.keys_csv}")
    if a.check_tex:
        used = keys_in_tex(a.check_tex)
        unknown = [k for k in used if k not in names]
        if unknown:
            print("ERROR: keys used in main.tex but not specified:\n  " + "\n  ".join(unknown), file=sys.stderr)
            return 2
        print(f"main.tex uses {len(used)} keys; all specified ({len(names) - len(used)} specified keys unused)")
    if a.keys_only:
        return 0

    sections = [s for s in a.sections.split(",") if s]
    S = Sources(a.results, a.qc, a.benchmark, a.cert_amended, a.results_secondary)
    label = None
    if "empirical" in sections:
        dec = S.df("decision.csv")
        labels = set(dec.label)
        for fname in ("group_sa.csv", "negative_control_reps.csv", "heldout_dr2.csv"):
            labels |= set(S.df(fname).label)
        if a.results_secondary:
            labels |= set(S.df("secondary:negative_control_reps.csv").label)
        if len(labels) != 1:
            print(f"ERROR: mixed labels in results: {labels}", file=sys.stderr)
            return 2
        label = labels.pop()
        primary = a.primary if a.primary != "auto" else dec.primary_estimator.iloc[0]
        if dec.primary_estimator.nunique() != 1 or primary != dec.primary_estimator.iloc[0]:
            print("ERROR: --primary disagrees with decision.csv", file=sys.stderr)
            return 2
    else:
        primary = a.primary
        if primary == "auto":
            print("ERROR: --primary required without the empirical section", file=sys.stderr)
            return 2
    out = Path(a.out)
    expl_name = out.name.startswith("EXPLORATORY_")
    if label is not None and (label == "EXPLORATORY") != expl_name:
        print(f"ERROR: firewall: results label {label} but output name {out.name}", file=sys.stderr)
        return 2

    vals, missing = {}, []
    for k in spec:
        if k.section not in sections:
            continue
        try:
            v = compute(k, S, primary, cfg)
            vals[k.name] = fmt(v, k.kind)
        except (MissingKey, KeyError, ValueError, IndexError, AttributeError, TypeError) as e:
            missing.append(f"{k.name}: {type(e).__name__}: {e}")
    if missing:
        print(f"ERROR: {len(missing)} key(s) could not be computed:\n  " + "\n  ".join(missing), file=sys.stderr)
        return 2
    lines = [f"% GENERATED by scripts/figures/fill_results.py — do not edit by hand.",
             f"% label: {label or 'n/a (benchmark only)'}; primary estimator: {primary}; sections: {','.join(sections)}",
             "% sources (sha256):"]
    lines += [f"%   {p}  {h}" for _, (p, h) in sorted(S.used.items())]
    if label == "EXPLORATORY":
        lines.insert(0, "% EXPLORATORY — NOT RESULTS. Never \\input this file from main.tex.")
    lines.append("\\resultsfiletrue")
    if "empirical" in sections:
        lines += outcome_lines(S.df("decision.csv"), S.df("group_sa.csv"), primary)
    lines += [f"\\setresult{{{k}}}{{{v}}}" for k, v in vals.items()]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n")
    print(f"wrote {len(vals)} keys -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

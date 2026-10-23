"""Apply the frozen analysis plan (docs/analysis_plan_v1.md §4–§6) to run_empirical.py outputs.

Inputs (one results directory per run): group_sa.csv, negative_control_reps.csv, heldout_dr2.csv.
Output: decision.csv (one row per dataset) and decision.json, carrying the label (EXPLORATORY/CONFIRMATORY) through unchanged.
"""
import argparse, json, pathlib
import numpy as np, pandas as pd
from scipy.stats import binom

def equal_tail_p(null, obs):
    null = np.asarray(null, float); K = null.size
    lo = (1 + np.sum(null <= obs)) / (K + 1); hi = (1 + np.sum(null >= obs)) / (K + 1)
    return float(min(1.0, 2 * min(lo, hi)))

def upper_p(null, obs):
    null = np.asarray(null, float); return float((1 + np.sum(null >= obs)) / (len(null) + 1))

def binom_upper(k, n, p0):
    """P(X >= k | n, p0): exact one-sided test that the rate exceeds p0."""
    return float(binom.sf(k - 1, n, p0))

def holm(ps):
    ps = np.asarray(ps, float); order = np.argsort(ps); m = len(ps); adj = np.empty(m); run = 0.0
    for r, i in enumerate(order):
        run = max(run, (m - r) * ps[i]); adj[i] = min(1.0, run)
    return adj

def decide(res_dir, primary, raw="raw_pearson_nonzero", alpha=0.05, band_hi=0.075, null="weightperm"):
    res_dir = pathlib.Path(res_dir)
    g = pd.read_csv(res_dir / "group_sa.csv"); nc = pd.read_csv(res_dir / "negative_control_reps.csv")
    ho = pd.read_csv(res_dir / "heldout_dr2.csv")
    out = []
    for ds, gd in g.groupby("dataset"):
        row = gd[gd.estimator == primary].iloc[0]
        ncp = nc[(nc.dataset == ds) & (nc.null == null) & (nc.estimator == primary)]
        ncr = nc[(nc.dataset == ds) & (nc.null == null) & (nc.estimator == raw)]
        p_w = equal_tail_p(ncp.rho, row.rho)
        conj = bool(row.p_spin_vasa < alpha and row.p_smash < alpha and p_w < alpha)
        # H2: raw estimator miscalibrated (rate > band_hi) and primary not significantly > band_hi
        k_raw, n_raw = int((ncr.p_smash < alpha).sum()), len(ncr)
        k_pri, n_pri = int((ncp.p_smash < alpha).sum()), len(ncp)
        p_h2_raw = binom_upper(k_raw, n_raw, band_hi); p_h2_pri = binom_upper(k_pri, n_pri, band_hi)
        # H3: held-out-subject delta R2 (subject-centred, full) vs weight-null distribution
        obs_dr2 = ho[(ho.dataset == ds) & (ho.center == "subject") & (ho.interaction_requested == "full")].delta_r2.mean()
        null_dr2 = nc[(nc.dataset == ds) & (nc.null == null)].drop_duplicates("rep").heldout_dr2_subject_mean
        p_h3 = upper_p(null_dr2, obs_dr2)
        adj = holm([p_h2_raw, p_h3])
        out.append(dict(label=row.label, dataset=ds, primary_estimator=primary, n_subjects=int(row.n_subjects),
                        rho_SA=row.rho, boot_bca_lo=row.boot_bca_lo, boot_bca_hi=row.boot_bca_hi,
                        p_spin_vasa=row.p_spin_vasa, p_smash=row.p_smash, p_weightperm=p_w, K_null=len(ncp),
                        conjunction_met=conj,
                        raw_rho_SA=float(gd[gd.estimator == raw].rho.iloc[0]),
                        h2_raw_reject_rate=k_raw / max(n_raw, 1), h2_p_raw_gt_band=p_h2_raw, h2_p_raw_holm=adj[0],
                        h2_primary_reject_rate=k_pri / max(n_pri, 1), h2_p_primary_gt_band=p_h2_pri,
                        h2_supported=bool(adj[0] < alpha and p_h2_pri >= alpha),
                        h3_obs_dr2=float(obs_dr2), h3_null_median=float(np.median(null_dr2)),
                        h3_obs_minus_null_median=float(obs_dr2 - np.median(null_dr2)), h3_null_q95=float(np.quantile(null_dr2, 0.95)), h3_p=p_h3, h3_p_holm=adj[1],
                        h3_supported=bool(adj[1] < alpha),
                        # plan v1 (frozen) names: C1 = raw-estimator miscalibration, C2 = SC beyond geometry; D1 = gSFC conjunction (descriptive)
                        C1_supported=bool(adj[0] < alpha), C2_supported=bool(adj[1] < alpha),
                        D1_conjunction_met=conj, D1_estimator_certified=False))
    df = pd.DataFrame(out)
    if {"mica-mics", "domhof-ebrains"} <= set(df.dataset):
        m = df.set_index("dataset")
        rep = bool(m.loc["domhof-ebrains", "conjunction_met"] and np.sign(m.loc["domhof-ebrains", "rho_SA"]) == np.sign(m.loc["mica-mics", "rho_SA"]))
        df["replication_success"] = rep   # legacy (former gradient rule); D1 is descriptive under plan v1
        df["C1_replicated"] = bool(m.loc["domhof-ebrains", "C1_supported"])
        # plan v1 §5: C2 replication also requires the same sign of (ΔR² − null median) in both datasets
        same_sign = bool(np.sign(m.loc["domhof-ebrains", "h3_obs_minus_null_median"]) == np.sign(m.loc["mica-mics", "h3_obs_minus_null_median"]))
        df["C2_same_sign_vs_null_median"] = same_sign
        df["C2_replicated"] = bool(m.loc["domhof-ebrains", "C2_supported"] and same_sign)
    return df

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("results_dir"); ap.add_argument("--primary", required=True)
    ap.add_argument("--out", default=None); a = ap.parse_args()
    df = decide(a.results_dir, a.primary)
    out = pathlib.Path(a.out or a.results_dir); df.to_csv(out / "decision.csv", index=False)
    json.dump(df.to_dict(orient="records"), open(out / "decision.json", "w"), indent=1, default=float)
    print(df.T.to_string())

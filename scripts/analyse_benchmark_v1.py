"""Collect tiered benchmark-v1 shards, de-duplicate, summarise (MC-SE), certify (pre-specified rule as coded in
scfc.benchmark.certify) and add a coverage-qualified verdict + the pre-declared primary-estimator selection.

Usage: python scripts/analyse_benchmark_v1.py bench_v1 v1_results
"""
import glob, json, os, sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scfc import benchmark as B  # noqa: E402

TIER_ORDER = ["A", "V", "B", "VP", "C"]
KEY = ["cell", "estimator", "inference", "rep", "metric"]
PERM = ["edge_shuffle", "wperm", "wperm_str", "rewire"]
EST_ORDER = ["raw_pearson_nonzero", "raw_spearman_nonzero", "partial_corr_distance", "gsfc_spline", "dR2_cv",
             "vr_r2", "vr_dR2_spline"]
INF_ORDER = ["parametric", "edge_shuffle", "wperm", "wperm_str", "rewire", "sign_rule"]


def collect_calibration(root, cal):
    parts = []
    for t in TIER_ORDER:
        d = os.path.join(root, cal, t)
        if os.path.isdir(d):
            df = B.collect(d)
            if len(df):
                df["tier"] = t
                parts.append(df)
    df = pd.concat(parts, ignore_index=True)
    # v1 max-T fix: permutation map_fwer_any rows are valid only in replicates run with maxT_version 2
    fixed = df[(df.metric == "maxT_version") & (df.value >= 2)][["tier", "cell", "rep"]].drop_duplicates()
    fixed["_fixed"] = True
    df = df.merge(fixed, on=["tier", "cell", "rep"], how="left")
    bad = (df.metric == "map_fwer_any") & df.inference.isin(PERM) & (df["_fixed"] != True)
    print(f"{cal}: dropped {int(bad.sum())} pre-fix permutation map_fwer_any rows")
    df = df[~bad].drop(columns="_fixed")
    df["tier_rank"] = df["tier"].map({t: i for i, t in enumerate(TIER_ORDER)})
    df = df.sort_values("tier_rank").drop_duplicates(KEY, keep="first").drop(columns="tier_rank")
    df.insert(0, "calibration", cal)
    return df


def _verdict(c, reps_col="min_reps"):
    return np.where(c["admissible"] & c["full_coverage"] & (c[reps_col] >= 100), "ADMISSIBLE",
                    np.where(~c["admissible"], "INADMISSIBLE (failed >=1 evaluated null cell)",
                             "NOT CERTIFIABLE (passed evaluated cells; incomplete coverage or <100 reps)"))


def certify_cal(df, cal, cfg):
    """Original rule exactly as coded (B.certify) on the ORIGINAL null-cell set (registry v0.2: S6 grid
    0.05-0.50, S8 excluded), and Amendment 1 (B.certify_amended) on the amended null-cell set."""
    summ = B.summarise(df.drop(columns=["calibration", "tier"]))
    cfg_orig = {k: v for k, v in cfg.items() if k != "s6_densities"}
    cells_orig = B.build_cells(cfg_orig)
    cert = B.certify(summ, cells_orig, cfg_orig)
    null_ids = sorted(c.id for c in cells_orig if c.is_null)
    s = summ[summ.cell.isin(null_ids) & (summ.metric == "node_reject")]
    cov = s.groupby(["estimator", "inference"]).agg(n_cells_evaluated=("cell", "nunique"),
                                                   min_reps=("n_reps", "min"), max_reps=("n_reps", "max")).reset_index()
    cert = cert.merge(cov, on=["estimator", "inference"], how="left")
    cert["n_null_cells_total"] = len(null_ids)
    cert["full_coverage"] = cert["n_cells_evaluated"] == len(null_ids)
    cert["verdict"] = _verdict(cert)
    cert.insert(0, "rule", "original_v0.2_as_coded")
    cert.insert(0, "calibration", cal)
    cells_am = B.build_cells(cfg)
    am = B.certify_amended(summ, cells_am, cfg)
    am_ids = sorted(c.id for c in B.amended_null_cells(cells_am, cfg["certification"].get("amended")))
    s2 = summ[summ.cell.isin(am_ids) & (summ.metric == "node_reject")]
    cov2 = s2.groupby(["estimator", "inference"]).agg(min_reps=("n_reps", "min"), max_reps=("n_reps", "max")).reset_index()
    am = am.merge(cov2, on=["estimator", "inference"], how="left")
    am["verdict"] = _verdict(am)
    am.insert(0, "rule", "amendment_1")
    am.insert(0, "calibration", cal)
    summ.insert(0, "calibration", cal)
    return summ, pd.concat([am, cert], ignore_index=True)


def power_table(summ, g_cal_label="g0.95"):
    p = summ[(summ.scenario == "S4") & (summ.metric == "node_reject") & summ.cell.str.endswith(g_cal_label)]
    return p.groupby(["calibration", "estimator", "inference"]).agg(
        power=("mean", "mean"), power_se=("mc_se", lambda x: float(np.sqrt(np.sum(np.square(x)))) / len(x)),
        n_cells=("cell", "nunique")).reset_index()


def select_primary(cert, pw):
    """Pre-declared operationalisation (recorded before results were read): among ADMISSIBLE pairs, maximum
    power at g_cal (mean over G1, G2); ties = within 1.96·sqrt(se1²+se2²) of the maximum; among ties the simplest
    by EST_ORDER then INF_ORDER."""
    out = {}
    for (cal, rule), c in cert.groupby(["calibration", "rule"]):
        cal = f"{cal}|{rule}"
        adm = c[c.verdict == "ADMISSIBLE"][["estimator", "inference"]]
        if adm.empty:
            out[cal] = {"primary": None, "reason": "no admissible (estimator, inference) pair"}
            continue
        m = adm.merge(pw[pw.calibration == cal.split("|")[0]], on=["estimator", "inference"], how="left")
        if m["power"].isna().all():
            out[cal] = {"primary": None, "reason": "admissible pairs lack power cells", "admissible": m.to_dict("records")}
            continue
        best = m.loc[m["power"].idxmax()]
        tie = m[(best["power"] - m["power"]) <= 1.96 * np.sqrt(best["power_se"] ** 2 + m["power_se"] ** 2)].copy()
        tie["er"] = tie.estimator.map(EST_ORDER.index)
        tie["ir"] = tie.inference.map(INF_ORDER.index)
        ch = tie.sort_values(["er", "ir"]).iloc[0]
        out[cal] = {"primary": [ch.estimator, ch.inference], "power": float(ch.power), "power_se": float(ch.power_se),
                    "max_power_pair": [best.estimator, best.inference], "max_power": float(best.power),
                    "ties": tie[["estimator", "inference", "power", "power_se"]].to_dict("records"),
                    "admissible": m[["estimator", "inference", "power", "power_se"]].to_dict("records")}
    return out


def main(root="bench_v1", out="v1_results"):
    os.makedirs(out, exist_ok=True)
    tidy, summs, certs = [], [], []
    for cal in ("mica", "domhof"):
        cfg = json.load(open(f"configs/v1/{cal}_A.json"))
        df = collect_calibration(root, cal)
        s, c = certify_cal(df, cal, cfg)
        tidy.append(df); summs.append(s); certs.append(c)
    tidy = pd.concat(tidy, ignore_index=True)
    summ = pd.concat(summs, ignore_index=True)
    cert = pd.concat(certs, ignore_index=True)
    tidy.to_csv(os.path.join(out, "benchmark_v1_results.csv.gz"), index=False)
    try:
        tidy.to_parquet(os.path.join(out, "benchmark_v1_results.parquet"), index=False)
    except Exception as e:  # pyarrow may be absent
        print("parquet skipped:", e)
    summ.to_csv(os.path.join(out, "benchmark_v1_summary.csv"), index=False)
    cert.to_csv(os.path.join(out, "certification_v1.csv"), index=False)
    pw = power_table(summ)
    pw.to_csv(os.path.join(out, "power_at_gcal.csv"), index=False)
    sel = select_primary(cert, pw)
    json.dump(sel, open(os.path.join(out, "primary_selection.json"), "w"), indent=1, default=str)
    print(cert[["calibration", "rule", "estimator", "inference", "admissible", "verdict", "n_cells_evaluated",
                "min_reps", "node_type1_min", "node_type1_max", "n_failures"]].to_string())
    print(json.dumps(sel, indent=1, default=str)[:3000])


if __name__ == "__main__":
    main(*sys.argv[1:])

#!/usr/bin/env python
"""Data-quality metrics for the empirical SFC pipeline (no SFC estimates are computed here).

    python scripts/qc_empirical.py configs/empirical_exploration.yaml qc_out/

Writes qc_metrics.csv (one row per subject), distance_decay.csv (binned log10 SC and FC vs distance per subject),
and applies the pre-specified exclusion rule (EXCLUSION_RULE below; written before any group SFC result was
computed in the exploration run) -> qc_exclusion.csv.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import run_empirical as RE  # noqa: E402

EXCLUSION_RULE = {
    "version": "qc-rule-v1 (2026-10-21, written before group SFC results of the exploration run)",
    "scope": "data quality only; thresholds fixed in advance; computed within dataset on the subjects analysed",
    "exclude_if": [
        "R1 integrity: the loader raises, or SC/FC non-finite, or matrix size mismatch",
        "R2 MICA FC-timeseries consistency: max|FC - corrcoef(timeseries)| > 1e-4 (file inconsistency)",
        "R3 degenerate FC: any cortical parcel with zero time-series variance (MICA) or an all-zero FC row",
        "R4 DWI motion (MICA, eddy restricted movement RMS relative to previous volume): mean > 1.0 mm",
        "R5 DWI outliers (MICA, eddy outlier map): fraction of outlier slices > 0.10",
        "R6 short acquisition: T < 0.8 x the dataset's modal T (MICA)",
    ],
    "flag_for_sensitivity_only": [
        "F1 SC density robust z < -3.5 (median/1.4826*MAD within dataset)",
        "F2 total SC strength (log10 sum) robust z < -3.5",
        "F3 Domhof between-day FC similarity (r(REST1, REST2), mean of LR and RL) robust z < -3.5",
        "F4 MICA DWI mean relative motion robust z > 3.5",
    ],
    "sensitivity": "primary analysis keeps flagged subjects; a sensitivity analysis drops them; both reported",
    "not_available": "fMRI motion (framewise displacement, DVARS) is not in either release (MICA-MICs derivatives "
                     "zip and Domhof EBRAINS v1.1 ship no fMRI confounds) -> no fMRI-motion criterion",
}


def robust_z(x):
    x = np.asarray(x, float)
    med = np.nanmedian(x)
    mad = 1.4826 * np.nanmedian(np.abs(x - med))
    return (x - med) / mad if mad > 0 else np.zeros_like(x)


def edge_stats(sc, fc, D, hp):
    N = sc.shape[0]
    iu = np.triu_indices(N, 1)
    s, f, d, h = sc[iu], fc[iu], D[iu], hp[iu]
    e = s > 0
    z = np.arctanh(np.clip(f, -0.9999999, 0.9999999))
    return dict(
        n_edges=int(e.sum()), sc_density=float(e.mean()), sc_log10_total=float(np.log10(s.sum())),
        sc_frac_interhemi_edges=float(h[e].mean()), sc_interhemi_density=float(e[h == 1].mean()),
        r_logsc_D=float(np.corrcoef(np.log10(s[e]), d[e])[0, 1]), r_fcz_D=float(np.corrcoef(z, d)[0, 1]),
        fc_mean=float(f.mean()), fc_frac_negative=float((f < 0).mean()),
        r_fcz_logsc=float(np.corrcoef(z[e], np.log10(s[e]))[0, 1]),
        mean_D_edges=float(d[e].mean()), mean_D_nonedges=float(d[~e].mean()) if (~e).any() else np.nan)


def decay_rows(ds, sub, sc, fc, D, bins):
    N = sc.shape[0]
    iu = np.triu_indices(N, 1)
    s, f, d = sc[iu], fc[iu], D[iu]
    b = np.digitize(d, bins) - 1
    rows = []
    for k in range(len(bins) - 1):
        m = b == k
        e = m & (s > 0)
        rows.append(dict(dataset=ds, subject=sub, bin=k, d_lo=bins[k], d_hi=bins[k + 1], d_mid=d[m].mean() if m.any()
                         else np.nan, n_pairs=int(m.sum()), density=float(e.sum() / max(m.sum(), 1)),
                         log10_sc_mean=float(np.log10(s[e]).mean()) if e.any() else np.nan,
                         fc_mean=float(f[m].mean()) if m.any() else np.nan))
    return rows


def main(cfg_path, out):
    cfg = RE.load_config(cfg_path)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    from scfc.io import mica, ebrains
    a, D, hp = RE.geometry(cfg)
    bins = np.linspace(0, np.ceil(D.max()) + 1, 26)
    rows, dec = [], []
    for ds, dcfg in cfg["datasets"].items():
        root = Path(dcfg.get("root"))
        for sub in RE.resolve_subjects(ds, dcfg["subjects"]):
            r = dict(label=cfg["label"], dataset=ds, subject=sub, integrity_ok=True, integrity_error="")
            try:
                c = RE.load_subject(ds, sub, dcfg, cfg["atlas"])
            except Exception as exc:                                   # R1
                r.update(integrity_ok=False, integrity_error=repr(exc))
                rows.append(r)
                continue
            r.update(edge_stats(c.sc, c.fc, D, hp))
            r["fc_zero_rows"] = int(np.sum(np.all(c.fc - np.eye(c.n) == 0, 1)))
            dec += decay_rows(ds, sub, c.sc, c.fc, D, bins)
            if ds == "mica-mics":
                ts = mica.load_mica_timeseries(sub, cfg["atlas"], root=root)
                r["T"] = int(ts.shape[0])
                r["ts_min_sd"] = float(ts.std(0).min())
                r["fc_vs_corrcoef_maxabs"] = float(np.abs(np.corrcoef(ts.T) - c.fc).max())
                if ts.shape[0] > 695:
                    f695 = np.corrcoef(ts[:695].T)
                    iu = np.triu_indices(c.n, 1)
                    r["r_fc_full_vs_first695"] = float(np.corrcoef(f695[iu], c.fc[iu])[0, 1])
                    r["maxabs_fc_full_vs_first695"] = float(np.abs(f695 - c.fc).max())
                ed = root / f"sub-{sub}" / "ses-01" / "dwi" / "eddy"
                p = ed / "dwi_post_eddy.eddy_restricted_movement_rms"
                if p.exists():
                    m = np.loadtxt(p)
                    r["dwi_n_volumes"] = int(m.shape[0])
                    r["dwi_restricted_rms_rel_prev_mean"] = float(m[1:, 1].mean())
                    r["dwi_restricted_rms_rel_first_max"] = float(m[:, 0].max())
                p2 = ed / "dwi_post_eddy.eddy_outlier_map"
                if p2.exists():
                    om = np.loadtxt(p2, skiprows=1)
                    r["dwi_outlier_slice_frac"] = float(om.mean())
                    r["dwi_volumes_with_outlier"] = int((om.sum(1) > 0).sum())
                p3 = ed / "dwi_post_eddy.eddy_movement_rms"
                if p3.exists():
                    m3 = np.loadtxt(p3)
                    r["dwi_rms_rel_prev_mean"] = float(m3[1:, 1].mean())
            else:
                iu = np.triu_indices(c.n, 1)
                runs = {}
                for run in ("REST1-LR", "REST1-RL", "REST2-LR", "REST2-RL"):
                    runs[run] = ebrains.load_domhof(sub, cfg["atlas"], root=root, fc_run=run).fc[iu]
                r["fc_day_similarity"] = float(np.mean([np.corrcoef(runs["REST1-LR"], runs["REST2-LR"])[0, 1],
                                                        np.corrcoef(runs["REST1-RL"], runs["REST2-RL"])[0, 1]]))
                rr = [np.corrcoef(runs[x], runs[y])[0, 1] for i, x in enumerate(runs) for y in list(runs)[i + 1:]]
                r["fc_run_similarity_mean"] = float(np.mean(rr))
                r["fc_run_similarity_min"] = float(np.min(rr))
                r["r_concat_vs_runmean"] = float(np.corrcoef(c.fc[iu], np.mean(list(runs.values()), 0))[0, 1])
            rows.append(r)
    q = pd.DataFrame(rows)
    q.to_csv(out / "qc_metrics.csv", index=False)
    pd.DataFrame(dec).to_csv(out / "distance_decay.csv", index=False)
    # ---- apply rule
    ex = []
    for ds, d in q.groupby("dataset", sort=False):
        d = d.copy()
        z_den, z_str = robust_z(d["sc_density"]), robust_z(d["sc_log10_total"])
        modal_T = d["T"].mode().iloc[0] if "T" in d and d["T"].notna().any() else np.nan
        for i, (_, r) in enumerate(d.iterrows()):
            reasons, flags = [], []
            if not r["integrity_ok"]:
                reasons.append("R1")
            if ds == "mica-mics":
                if r.get("fc_vs_corrcoef_maxabs", 0) > 1e-4:
                    reasons.append("R2")
                if r.get("ts_min_sd", 1) == 0 or r.get("fc_zero_rows", 0) > 0:
                    reasons.append("R3")
                if r.get("dwi_restricted_rms_rel_prev_mean", 0) > 1.0:
                    reasons.append("R4")
                if r.get("dwi_outlier_slice_frac", 0) > 0.10:
                    reasons.append("R5")
                if r.get("T", modal_T) < 0.8 * modal_T:
                    reasons.append("R6")
                if robust_z(d["dwi_restricted_rms_rel_prev_mean"])[i] > 3.5:
                    flags.append("F4")
            else:
                if r.get("fc_zero_rows", 0) > 0:
                    reasons.append("R3")
                if robust_z(d["fc_day_similarity"])[i] < -3.5:
                    flags.append("F3")
            if z_den[i] < -3.5:
                flags.append("F1")
            if z_str[i] < -3.5:
                flags.append("F2")
            ex.append(dict(label=cfg["label"], dataset=ds, subject=r["subject"], exclude=bool(reasons),
                           exclusion_reasons=";".join(reasons), sensitivity_flags=";".join(flags),
                           robust_z_sc_density=z_den[i], robust_z_sc_log10_total=z_str[i]))
    pd.DataFrame(ex).to_csv(out / "qc_exclusion.csv", index=False)
    (out / "qc_rule.json").write_text(__import__("json").dumps(EXCLUSION_RULE, indent=1))
    print(pd.DataFrame(ex).to_string())


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])

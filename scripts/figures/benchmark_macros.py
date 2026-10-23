#!/usr/bin/env python
"""Every benchmark-v1 number cited in manuscript/main.tex, computed from the benchmark output files.

Writes
  manuscript/benchmark_macros.tex   ``\\setbench{<key>}{<value>}`` lines, \\input by main.tex (\\BENCH{<key>});
  manuscript/tables/B_*.tex          benchmark tables (main-text certification table and supplementary tables).

Inputs (benchmark v1 outputs, SYNTHETIC; sha256 prefixes of the first three are recorded in the frozen plan §0.10):
  certification_v1.csv, primary_selection.json, benchmark_v1_report.md, benchmark_v1_summary.csv,
  calibration_params.json, plus the resolved run configs configs/v1/{mica,domhof}_{A,V,VP}.json.
The post-hoc S1-excluded analysis is recomputed here with scfc.benchmark.certify_amended on the summary; the
Amendment-1 certification is recomputed the same way and checked against certification_v1.csv (exit 2 on mismatch).
Two quantities exist only in the report and are parsed from it by fixed patterns (exit 2 if a pattern fails):
the S1 ingredient-removal check (report §6) and the max-T defect numbers (report §9 item 8, item 2).

  python scripts/figures/benchmark_macros.py --bench <dir with the files above> --manuscript manuscript
No number in this script is typed by hand except the rule constants read from the run configuration.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from scfc import benchmark as B  # noqa: E402

CALS = ("mica", "domhof")
CALNAME = {"mica": "MICA-like", "domhof": "HCP-like"}
EST = {"raw_pearson_nonzero": "raw Pearson", "raw_spearman_nonzero": "raw Spearman",
       "partial_corr_distance": r"partial $r\,|\,D$", "gsfc_spline": "gSFC", "dR2_cv": r"CV $\Delta R^2$",
       "vr_r2": r"VR $R^2$", "vr_dR2_spline": r"VR $\Delta R^2$ (spline)"}
INF = {"parametric": "parametric", "edge_shuffle": "FC edge shuffle", "wperm": "SC weight perm.",
       "wperm_str": "SC weight perm. (strength)", "rewire": "binary rewiring", "sign_rule": "sign rule"}
EST_ORDER = list(EST)
INF_ORDER = list(INF)
FILES = ("certification_v1.csv", "primary_selection.json", "benchmark_v1_report.md", "benchmark_v1_summary.csv",
         "calibration_params.json")


class Fail(RuntimeError):
    pass


# ----------------------------------------------------------------------------------------------- formatting
def num(x, nd=3):
    x = float(x)
    if not math.isfinite(x):
        return "--"
    s = f"{abs(x):.{nd}f}"
    return (r"\ensuremath{-}" if x < 0 and float(s) != 0 else "") + s


def rng_(a, b, nd=3):
    a, b = float(a), float(b)
    return num(a, nd) if num(a, nd) == num(b, nd) else f"{num(a, nd)}--{num(b, nd)}"


def intf(x):
    return f"{int(round(float(x))):,}".replace(",", "{,}")


def tt(s):
    return r"\texttt{" + str(s).replace("_", r"\_") + "}"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def pair_label(e, i):
    return f"{EST.get(e, e)} $\\cdot$ {INF.get(i, i)}"


def sort_pairs(df):
    df = df.copy()
    df["_e"] = df.estimator.map(lambda e: EST_ORDER.index(e) if e in EST_ORDER else 99)
    df["_i"] = df.inference.map(lambda i: INF_ORDER.index(i) if i in INF_ORDER else 99)
    return df.sort_values(["_e", "_i"]).drop(columns=["_e", "_i"])


def tabular(header, rows, colspec, note=None):
    out = [r"\begin{tabular}{" + colspec + "}", r"\toprule", " & ".join(header) + r" \\", r"\midrule"]
    for r in rows:
        out.append(r"\midrule" if r == "MID" else " & ".join(r) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}"]
    if note:
        out.append(r"\par\smallskip\parbox{\linewidth}{\footnotesize " + note + "}")
    return "\n".join(out) + "\n"


def longtable(header, rows, colspec, caption, label):
    h = " & ".join(header) + r" \\"
    out = [r"\begin{longtable}{" + colspec + "}", r"\caption{" + caption + r"}\label{" + label + r"}\\",
           r"\toprule", h, r"\midrule", r"\endfirsthead", r"\toprule", h, r"\midrule", r"\endhead",
           r"\bottomrule", r"\endlastfoot"]
    out += [" & ".join(r) + r" \\" for r in rows]
    out.append(r"\end{longtable}")
    return "\n".join(out) + "\n"


# ----------------------------------------------------------------------------------------------- report parsing
def parse_mechanism(report):
    m = re.search(r"\| S1-like G1[^\n]*\n\|[-| ]+\n((?:\|[^\n]*\n)+)", report)
    if not m:
        raise Fail("report §6 ingredient-removal table not found")
    rows = []
    for line in m.group(1).strip().splitlines():
        c = [x.strip() for x in line.strip("|").split("|")]
        rows.append(dict(label=c[0], node=float(c[1]), se=float(c[2]), fwer=float(c[3])))
    labels = [r["label"] for r in rows]
    want = ["S1 as run", "kappa=0", "net_gamma=0", "kappa=0 & net=0", "S2-like"]
    if len(rows) != 5 or not all(l.startswith(w) for l, w in zip(labels, want)):
        raise Fail(f"unexpected ingredient-removal rows: {labels}")
    n = re.search(r"G1, MICA calibration, (\d+) replicates, gSFC parametric", report)
    if not n:
        raise Fail("replicate count of the ingredient-removal check not found")
    return rows, int(n.group(1))


def parse_maxT(report):
    m = re.search(r"gave FWER ([0-9.]+) under exact exchangeability.*?standardisation \(([0-9.]+)[–-]([0-9.]+)\)",
                  report, re.S)
    d = re.search(r"map_fwer_any rows \(([\d  ]+)\) were discarded", report)
    if not (m and d):
        raise Fail("max-T defect numbers not found in report §9")
    return float(m.group(1)), float(m.group(2)), float(m.group(3)), int(re.sub(r"\D", "", d.group(1)))


# ----------------------------------------------------------------------------------------------- main computation
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", required=True)
    ap.add_argument("--manuscript", default=str(REPO / "manuscript"))
    ap.add_argument("--configs", default=str(REPO / "configs" / "v1"))
    ap.add_argument("--synthetic", default=str(REPO / "results" / "synthetic_g0"),
                    help="dir with synthetic_g0_maps_{mica,domhof}.npz (make_synthetic_g0_maps.py)")
    a = ap.parse_args(argv)
    bd, ms, cd = Path(a.bench), Path(a.manuscript), Path(a.configs)
    (ms / "tables").mkdir(parents=True, exist_ok=True)
    for f in FILES:
        if not (bd / f).exists():
            raise Fail(f"missing {bd / f}")
    S = pd.read_csv(bd / "benchmark_v1_summary.csv", low_memory=False)
    C = pd.read_csv(bd / "certification_v1.csv")
    sel = json.load(open(bd / "primary_selection.json"))
    cal = json.load(open(bd / "calibration_params.json"))
    report = (bd / "benchmark_v1_report.md").read_text()
    cfgs = {c: json.load(open(cd / f"{c}_A.json")) for c in CALS}
    cfgV = json.load(open(cd / "mica_V.json"))
    cfgVP = json.load(open(cd / "mica_VP.json"))
    M = {}

    def put(k, v):
        if k in M:
            raise Fail(f"duplicate key {k}")
        M[k] = v

    # ---- provenance
    for f in FILES:
        put(f"sha:{f}", sha(bd / f)[:8])

    # ---- certification outcome (as stored) and recomputation check
    am = C[C.rule == "amendment_1"]
    og = C[C.rule == "original_v0.2_as_coded"]
    if len(am) == 0 or len(og) == 0:
        raise Fail("certification_v1.csv lacks a rule")
    for c in CALS:
        cfg = cfgs[c]
        cells = B.build_cells(cfg)
        s = S[S.calibration == c].drop(columns="calibration")
        re_am = B.certify_amended(s, cells, cfg)
        ref = am[am.calibration == c]
        mm = re_am.merge(ref, on=["estimator", "inference"], suffixes=("", "_ref"))
        if len(mm) != len(ref) or not (mm.n_failures == mm.n_failures_ref).all() \
                or not (mm.admissible == mm.admissible_ref.astype(bool)).all():
            raise Fail(f"Amendment-1 recomputation does not reproduce certification_v1.csv ({c})")
    put("cert:npairs", intf(am[am.calibration == "mica"].shape[0]))
    if am.groupby("calibration").size().nunique() != 1:
        raise Fail("pair count differs between calibrations")
    put("cert:nest", intf(am.estimator.nunique()))
    put("cert:ninf", intf(am.inference.nunique()))
    put("cert:nnull:amended", intf(am.n_null_cells.iloc[0]))
    put("cert:nnull:original", intf(og.n_null_cells_total.dropna().iloc[0]))
    put("cert:nfullcov", intf(am[(am.calibration == "mica") & am.full_coverage.astype(bool)].shape[0]))
    nadm_total = 0
    for rule, df in (("amended", am), ("original", og)):
        for c in CALS:
            n = int(df[df.calibration == c].admissible.astype(bool).sum())
            nadm_total += n
            put(f"cert:nadm:{rule}:{c}", intf(n))
    put("cert:nadm:total", intf(nadm_total))
    prim = [v.get("primary") for v in sel.values()]
    put("cert:primary", "none" if all(p is None for p in prim) else "see primary_selection.json")
    put("cert:nselections", intf(len(sel)))
    put("cert:band:lo", num(cfgs["mica"]["certification"]["amended"]["lo"]))
    put("cert:band:hi", num(cfgs["mica"]["certification"]["amended"]["hi"]))
    put("cert:rhomax", num(cfgs["mica"]["certification"]["amended"]["rho_max"], 2))
    put("cert:alphafamily", num(cfgs["mica"]["certification"]["amended"]["alpha_family"], 2))
    put("cert:samargin", num(cfgs["mica"]["certification"]["sa_margin"], 2))

    # ---- per-pair facts used in the text
    def crow(rule_df, c, e, i):
        r = rule_df[(rule_df.calibration == c) & (rule_df.estimator == e) & (rule_df.inference == i)]
        if len(r) != 1:
            raise Fail(f"certification row missing {c}/{e}/{i}")
        return r.iloc[0]

    for c in CALS:
        for e, i in [("raw_pearson_nonzero", "parametric"), ("raw_pearson_nonzero", "edge_shuffle"),
                     ("raw_spearman_nonzero", "parametric"), ("raw_pearson_nonzero", "wperm"),
                     ("partial_corr_distance", "parametric"), ("partial_corr_distance", "wperm"),
                     ("gsfc_spline", "parametric"), ("gsfc_spline", "edge_shuffle"), ("gsfc_spline", "wperm"),
                     ("vr_dR2_spline", "wperm"), ("vr_r2", "parametric"), ("dR2_cv", "sign_rule")]:
            r = crow(am, c, e, i)
            k = f"{e}|{i}:{c}"
            put(f"node:range:{k}", rng_(r.node_type1_min, r.node_type1_max))
            put(f"nfail:amended:{k}", intf(r.n_failures))
            put(f"nfail:original:{k}", intf(crow(og, c, e, i).n_failures))
            put(f"fwer:pooled:{k}", num(r.fwer_pooled))
        for e in ("raw_pearson_nonzero", "gsfc_spline", "partial_corr_distance"):
            r = crow(am, c, e, "parametric")
            put(f"sa:spin:{e}:{c}", num(r.sa_spin_pooled))
            put(f"sa:smash:{e}:{c}", num(r.sa_smash_pooled))
            put(f"sa:maxrho:{e}:{c}", num(r.max_abs_rho))

    # ---- cell-level values from the summary
    def cell(c, cid, e, i, metric="node_reject"):
        r = S[(S.calibration == c) & (S.cell == cid) & (S.estimator == e) & (S.inference == i) & (S.metric == metric)]
        if len(r) != 1:
            raise Fail(f"summary row missing {c}/{cid}/{e}/{i}/{metric}")
        return r.iloc[0]

    S1 = ["S1_G1_geometry_only", "S1_G2_geometry_only"]
    S2 = ["S2_G1_g0.00", "S2_G2_g0.00"]
    allv = {}
    for c in CALS:
        for e, i in [("raw_pearson_nonzero", "parametric"), ("gsfc_spline", "parametric"),
                     ("gsfc_spline", "edge_shuffle"), ("gsfc_spline", "wperm"), ("raw_pearson_nonzero", "wperm"),
                     ("partial_corr_distance", "parametric")]:
            for tag, ids in (("S1", S1), ("S2", S2)):
                v = [cell(c, x, e, i).loc["mean"] for x in ids]
                allv.setdefault((tag, e, i), []).extend(v)
                put(f"cell:{tag}:{e}|{i}:{c}", rng_(min(v), max(v)))
        fw = [cell(c, x, "gsfc_spline", "parametric", "map_fwer_any").loc["mean"] for x in S1]
        allv.setdefault(("S1fwer",), []).extend(fw)
        put(f"cell:S1fwer:gsfc_spline|parametric:{c}", rng_(min(fw), max(fw)))
        fw2 = [cell(c, x, "gsfc_spline", "parametric", "map_fwer_any").loc["mean"] for x in S2]
        allv.setdefault(("S2fwer",), []).extend(fw2)
        # S-A test of raw maps in the full-generator null cells (S2)
        for inf in ("naive", "spin", "smash"):
            v = [cell(c, x, "raw_pearson_nonzero", inf, "map_sa_reject").loc["mean"] for x in S2]
            put(f"cell:S2sa:{inf}:raw_pearson_nonzero:{c}", rng_(min(v), max(v)))
        # mean estimate at g = 0 (bias) for raw and gSFC
        for e in ("raw_pearson_nonzero", "gsfc_spline"):
            v = [cell(c, x, e, "none", "mean_est").loc["mean"] if len(S[(S.calibration == c) & (S.cell == x) &
                 (S.estimator == e) & (S.inference == "none") & (S.metric == "mean_est")]) else
                 cell(c, x, e, "parametric", "mean_est").loc["mean"] for x in S2]
            put(f"cell:S2meanest:{e}:{c}", rng_(min(v), max(v)))
    for key, v in allv.items():
        put("cellall:" + ":".join(key[:1]) + (":" + "|".join(key[1:]) if len(key) > 1 else ""), rng_(min(v), max(v)))
    # gSFC: how many Amendment-1 failures lie outside S1 (pooled criteria counted separately)
    for c in CALS:
        for i in ("parametric", "edge_shuffle", "wperm"):
            r = crow(am, c, "gsfc_spline", i)
            fl = [x.strip() for x in str(r.failures).split(";") if x.strip() and x.strip() != "nan"]
            if len(fl) != int(r.n_failures):
                raise Fail("failure list truncated; cannot classify")
            nonS1 = [x for x in fl if "S1_" not in x and "pooled" not in x]
            put(f"gsfc:nonS1fail:{i}:{c}", intf(len(nonS1)))
            put(f"gsfc:pooledfail:{i}:{c}", intf(sum("pooled" in x for x in fl)))
    nonS1_all = sum(int(M[f"gsfc:nonS1fail:{i}:{c}"]) for c in CALS for i in ("parametric", "edge_shuffle", "wperm"))
    put("gsfc:nonS1fail:all", intf(nonS1_all))

    # ---- strength-preserving weight null and rewiring (S1/S2 cells; all estimators)
    for i in ("wperm_str", "rewire", "wperm"):
        r = S[(S.metric == "node_reject") & (S.inference == i) & S.cell.isin(S1 + S2) &
              S.estimator.isin(["raw_pearson_nonzero", "raw_spearman_nonzero", "partial_corr_distance", "gsfc_spline",
                                "vr_dR2_spline"])]
        put(f"s12:{i}:range", rng_(r["mean"].min(), r["mean"].max()))
        put(f"s12:{i}:nreps", intf(r.n_reps.min()) if r.n_reps.min() == r.n_reps.max() else
            f"{intf(r.n_reps.min())}--{intf(r.n_reps.max())}")
    r = S[(S.metric == "node_reject") & (S.inference == "wperm") & S.cell.isin(S2) &
          S.estimator.isin(["raw_pearson_nonzero", "partial_corr_distance", "gsfc_spline"])]
    put("s2:wperm:cheap3:range", rng_(r["mean"].min(), r["mean"].max()))

    r = S[(S.metric == "node_reject") & (S.inference == "wperm_str") & S.cell.isin(S1) &
          S.estimator.isin(["raw_pearson_nonzero", "partial_corr_distance", "gsfc_spline"])]
    put("s1:wperm_str:cheap3:range", rng_(r["mean"].min(), r["mean"].max()))
    g05 = S[(S.metric == "mean_est") & S.cell.str.match(r"S[567]_G[12]_.*_g0\.50$")]
    put("reps:g05", intf(g05.n_reps.min()) if g05.n_reps.nunique() == 1 else
        f"{intf(g05.n_reps.min())}--{intf(g05.n_reps.max())}")
    g00 = S[(S.metric == "mean_est") & S.cell.str.match(r"S[567]_G[12]_.*_g0\.00$")]
    put("reps:g00", intf(g00.n_reps.min()) if g00.n_reps.nunique() == 1 else
        f"{intf(g00.n_reps.min())}--{intf(g00.n_reps.max())}")
    nn_all = S[(S.metric == "node_reject") & (S.estimator == "partial_corr_distance") & (S.inference == "parametric")]
    for c in CALS:
        ids = {x.id for x in B.amended_null_cells(B.build_cells(cfgs[c]), cfgs[c]["certification"]["amended"])}
        v = nn_all[(nn_all.calibration == c) & nn_all.cell.isin(ids)]["mean"]
        put(f"partial:nabove:{c}", intf((v > cfgs[c]["certification"]["amended"]["hi"]).sum()))
    # ---- synthetic g = 0 maps (F1 panel; regenerated with the calibrated generators and benchmark seeds)
    sd = Path(a.synthetic)
    for c in CALS:
        z = np.load(sd / f"synthetic_g0_maps_{c}.npz", allow_pickle=True)
        cells = np.array([str(x) for x in z["cell"]])
        put(f"synth:reps:{c}", intf(z["reps"]))
        for scen in ("S2", "S1"):
            m = np.array([x.startswith(scen + "_") for x in cells])
            raw = np.nanmean(z["raw"][m], 0)
            put(f"synth:rawmin:{scen}:{c}", num(np.nanmin(raw)))
            put(f"synth:ncells:{scen}:{c}", intf(len(set(cells[m]))))
        put(f"synth:sha:{c}", sha(sd / f"synthetic_g0_maps_{c}.npz")[:8])

    # ---- mechanism check (report §6)
    mech, mech_reps = parse_mechanism(report)
    put("mech:reps", intf(mech_reps))
    for tag, r in zip(("asrun", "kappa0", "net0", "both0", "s2like"), mech):
        put(f"mech:{tag}:node", num(r["node"]))
        put(f"mech:{tag}:se", num(r["se"]))
        put(f"mech:{tag}:fwer", num(r["fwer"], 2))
    kap = cfgs["mica"]["base_params"]["G1"]
    for k in ("w_str_norm",):
        if k in kap:
            put("mech:kappa", num(kap[k], 2))
            break
    put("mech:netgamma", num(kap["net_gamma"], 2))
    put("mech:netk", intf(kap["net_k"]))
    put("mech:netell", intf(kap["net_ell"]))

    # ---- post-hoc S1-excluded analysis (recomputed; NON-CERTIFYING)
    ph_rows = []
    for c in CALS:
        cfg = cfgs[c]
        cells = B.build_cells(cfg)
        null_ids = {x.id for x in B.amended_null_cells(cells, cfg["certification"].get("amended"))}
        s1 = {x for x in null_ids if x.startswith("S1_")}
        cells2 = [x for x in cells if x.id not in s1]
        s = S[S.calibration == c].drop(columns="calibration")
        ph = B.certify_amended(s, cells2, cfg)
        n2 = len({x.id for x in B.amended_null_cells(cells2, cfg["certification"].get("amended"))})
        put(f"posthoc:nnull:{c}", intf(n2))
        put(f"posthoc:nS1:{c}", intf(len(s1)))
        fc = am[(am.calibration == c) & am.full_coverage.astype(bool)][["estimator", "inference"]]
        ph = ph.merge(fc, on=["estimator", "inference"])
        ph["calibration"] = c
        ph_rows.append(ph)
        g = ph[ph.estimator == "gsfc_spline"]
        put(f"posthoc:gsfc:nadm:{c}", intf(g.admissible.sum()))
        put(f"posthoc:gsfc:ninf:{c}", intf(len(g)))
        put(f"posthoc:gsfc:node:{c}", rng_(g.node_type1_min.min(), g.node_type1_max.max()))
        put(f"posthoc:gsfc:fwer:{c}", rng_(g.fwer_pooled.min(), g.fwer_pooled.max()))
        put(f"posthoc:gsfc:spin:{c}", num(g.sa_spin_pooled.iloc[0]))
        put(f"posthoc:gsfc:smash:{c}", num(g.sa_smash_pooled.iloc[0]))
        put(f"posthoc:gsfc:maxrho:{c}", num(g.max_abs_rho.iloc[0]))
        put(f"posthoc:nadm:{c}", intf(ph.admissible.sum()))
        put(f"posthoc:admlist:{c}", "; ".join(pair_label(e, i) for e, i in
                                               sort_pairs(ph[ph.admissible])[["estimator", "inference"]].values))
    PH = pd.concat(ph_rows, ignore_index=True)

    # ---- power at g_cal (S4, g = 0.95 cap; mean over G1, G2) — same definition as analyse_benchmark_v1.power_table
    gcal_lab = f"g{cfgs['mica']['g_levels']['calibrated']:.2f}"
    pw = S[(S.scenario == "S4") & (S.metric == "node_reject") & S.cell.str.endswith(gcal_lab)]
    PW = pw.groupby(["calibration", "estimator", "inference"]).agg(
        power=("mean", "mean"), se=("mc_se", lambda x: float(np.sqrt(np.sum(np.square(x)))) / len(x)),
        n_cells=("cell", "nunique"), n_reps=("n_reps", "min")).reset_index()
    if not (PW.n_cells == 2).all():
        raise Fail("power cells incomplete")
    put("power:nreps", intf(PW.n_reps.min()))
    for _, r in PW.iterrows():
        put(f"power:{r.estimator}|{r.inference}:{r.calibration}", num(r.power))
    put("gcal:value", num(cfgs["mica"]["g_levels"]["calibrated"], 2))
    for lvl in ("weak", "moderate", "strong"):
        put(f"g:{lvl}", num(cfgs["mica"]["g_levels"][lvl], 2))

    # ---- generator ceiling (calibration_params.json g_cal) and calibration facts
    ach = []
    for c in CALS:
        d = cal["datasets"][c]
        for g in ("G1", "G2"):
            gc = d["g_cal"][g]
            put(f"gcal:{c}:{g}:achieved", num(gc["achieved"]))
            put(f"gcal:{c}:{g}:g", num(gc["g_cal"], 2))
            ach.append(gc["achieved"])
        put(f"gcal:{c}:target", num(d["g_cal"]["G1"]["target"]))
        if d["g_cal"]["G1"]["target"] != d["g_cal"]["G2"]["target"]:
            raise Fail("targets differ between generators")
        put(f"gcal:{c}:ratio", rng_(min(d["g_cal"][g]["achieved"] for g in ("G1", "G2")) / d["g_cal"]["G1"]["target"],
                                    max(d["g_cal"][g]["achieved"] for g in ("G1", "G2")) / d["g_cal"]["G1"]["target"], 2))
        t = d["targets_empirical_mean"]
        put(f"calib:{c}:density", num(t["density"]))
        put(f"calib:{c}:meanraw", num(t["mean_raw"]))
        for g in ("G1", "G2"):
            put(f"calib:{c}:{g}:meanraw", num(d["simulated_g0_mean"][g]["mean_raw"]))
            put(f"calib:{c}:{g}:meangsfc", num(d["simulated_g0_mean"][g]["mean_gsfc"]))
            put(f"calib:{c}:{g}:T", intf(d["generator_params"][g]["T"]))
        put(f"calib:{c}:Teff", intf(d["noise"]["implied_T_eff"]))
        put(f"calib:{c}:degsa", num(t["deg_sa"], 2))
        put(f"calib:{c}:nodeeffsa", num(d["weight_model_diagnostics"]["node_effect_sa_spearman"], 2))
    put("gcal:achieved:range", rng_(min(ach), max(ach)))
    put("calib:nsubj", intf(len(cal["exploration_subjects"]["mica"])))

    # ---- inference settings
    inf_cfg = cfgs["mica"]["inference"]
    put("inf:Pshuffle", intf(inf_cfg["edge_shuffle"]["n_perm"]))
    put("inf:Pwperm", intf(inf_cfg["wperm"]["n_null"]))
    put("inf:nbins", intf(inf_cfg["wperm"]["n_bins"]))
    put("inf:nspin", intf(inf_cfg["spatial"]["n_spin"]))
    put("inf:nsmash", intf(inf_cfg["spatial"]["n_smash"]))
    P = int(inf_cfg["wperm"]["n_null"])
    put("inf:exactlevel", num(math.floor(0.05 * (P + 1) / 2) * 2 / (P + 1), 2))   # equal-tail permutation p
    rv = cfgV["inference"].get("rewire") or {}
    put("inf:Prewire", intf(rv.get("n_null", rv.get("n_perm", float("nan")))) if rv else "--")
    put("reps:VP", intf(cfgVP["reps"]))
    put("reps:V", intf(cfgV["reps"]))

    # ---- replicate counts
    am_ids = {x.id for x in B.amended_null_cells(B.build_cells(cfgs["mica"]), cfgs["mica"]["certification"]["amended"])}
    nn = S[(S.metric == "node_reject") & S.cell.isin(am_ids)]
    main_pairs = nn[nn.estimator.isin(["raw_pearson_nonzero", "gsfc_spline", "partial_corr_distance",
                                       "raw_spearman_nonzero"]) & nn.inference.isin(["parametric", "edge_shuffle", "wperm"])]
    put("reps:mainnull", intf(main_pairs.n_reps.min()) if main_pairs.n_reps.nunique() == 1 else
        f"{intf(main_pairs.n_reps.min())}--{intf(main_pairs.n_reps.max())}")
    vrw = nn[nn.estimator.isin(["vr_r2", "vr_dR2_spline"]) & (nn.inference == "wperm")]
    put("reps:vrwperm", intf(vrw.n_reps.max()))
    fwp = S[(S.metric == "map_fwer_any") & (S.inference == "wperm") & (S.estimator == "gsfc_spline") & S.cell.isin(S2)]
    put("reps:permfwer", intf(fwp.n_reps.max()))
    restricted = am[(am.calibration == "mica") & ~am.full_coverage.astype(bool)]
    put("cov:restricted:ncells", intf(restricted.n_cells_evaluated.max()))
    put("cov:restricted:npairs", intf(len(restricted)))

    # ---- max-T defect (report)
    fb, fa_lo, fa_hi, ndisc = parse_maxT(report)
    put("maxT:before", num(fb))
    put("maxT:after", rng_(fa_lo, fa_hi))
    put("maxT:discarded", intf(ndisc))

    # ================================================================ tables
    T = ms / "tables"
    # main-text certification table: full-coverage pairs, both rules, both calibrations
    rows = []
    fcov = sort_pairs(am[(am.calibration == "mica") & am.full_coverage.astype(bool)])
    for _, p in fcov.iterrows():
        e, i = p.estimator, p.inference
        row = [pair_label(e, i)]
        for c in CALS:
            ra, ro = crow(am, c, e, i), crow(og, c, e, i)
            row += [rng_(ra.node_type1_min, ra.node_type1_max), intf(ra.n_failures), intf(ro.n_failures)]
        row.append("no" if not any(bool(crow(df, c, e, i).admissible) for df in (am, og) for c in CALS) else "yes")
        rows.append(row)
    hdr = ["{}(estimator, inference)", r"\multicolumn{3}{c}{MICA-like}", r"\multicolumn{3}{c}{HCP-like}", ""]
    sub = ["", "type-I range", "A1 fail.", "orig. fail.", "type-I range", "A1 fail.", "orig. fail.", "admissible"]
    txt = [r"\begin{tabular}{@{}lrrrrrrc@{}}", r"\toprule", " & ".join(hdr) + r" \\",
           r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}", " & ".join(sub) + r" \\", r"\midrule"]
    txt += [" & ".join(r) + r" \\" for r in rows] + [r"\bottomrule", r"\end{tabular}"]
    (T / "B_cert_main.tex").write_text("% GENERATED by scripts/figures/benchmark_macros.py (SYNTHETIC benchmark)\n" +
                                       "\n".join(txt) + "\n")

    # supplementary full certification tables (both rules)
    def cert_table(df, rule, label, caption):
        if rule == "amended":
            hdr = ["{}(estimator, inference)", "cells", "reps", "node type-I", "FWER", "spin", "SMASH",
                   r"$\max|\bar\rho|$", "fail.", "adm."]
        else:
            hdr = ["{}(estimator, inference)", "cells", "reps", "node type-I", r"S-A bound", "fail.", "adm."]
        rows = []
        for c in CALS:
            rows.append([r"\multicolumn{%d}{@{}l}{\textit{%s calibration}}" % (len(hdr), CALNAME[c])])
            for _, r in sort_pairs(df[df.calibration == c]).iterrows():
                base = [pair_label(r.estimator, r.inference), intf(r.n_cells_evaluated), intf(r.min_reps),
                        rng_(r.node_type1_min, r.node_type1_max)]
                if rule == "amended":
                    base += [num(r.fwer_pooled), num(r.sa_spin_pooled), num(r.sa_smash_pooled), num(r.max_abs_rho)]
                else:
                    base += [num(r.sa_bound)]
                rows.append(base + [intf(r.n_failures), "yes" if bool(r.admissible) else "no"])
        return longtable(hdr, rows, "@{}l" + "r" * (len(hdr) - 2) + "c@{}", caption, label)

    (T / "B_cert_amended.tex").write_text(cert_table(am, "amended", "tab:s-cert-amended",
        r"Benchmark-v1 certification under Amendment 1, all (estimator, inference) pairs and both calibrations "
        r"(\texttt{certification\_v1.csv}). Cells: null cells in which node-level type-I was evaluated (of "
        + M["cert:nnull:amended"] + r"); pairs with fewer cells have restricted coverage. FWER pooled: map-level "
        r"family-wise rejection pooled over null cells (BH-any for parametric $p$, corrected max-$T$ for permutation nulls; "
        r"`--' = not evaluated). Spin, SMASH: rejection rate of the map-to-S-A test of $g=0$ maps (spin or BrainSMASH null) pooled over null cells. "
        r"$\max|\bar\rho|$: largest absolute mean $\rho(\text{map},\text{S-A})$ in a null cell. SYNTHETIC."))
    (T / "B_cert_original.tex").write_text(cert_table(og, "original", "tab:s-cert-orig",
        r"Benchmark-v1 certification under the original (pre-amendment) rule as coded, all pairs and both calibrations "
        r"(" + M["cert:nnull:original"] + r" null cells: S6 grid 0.05--0.50, S8 excluded). S-A bound: the largest "
        r"$|\bar\rho|+1.96\,\mathrm{SE}_\mathrm{MC}$ over null cells (limit " + M["cert:samargin"] + r"). SYNTHETIC."))

    # per-scenario node type-I tables (Amendment-1 null cells), selected pairs
    sel_pairs = [("raw_pearson_nonzero", "parametric"), ("raw_pearson_nonzero", "wperm"),
                 ("partial_corr_distance", "parametric"), ("partial_corr_distance", "wperm"),
                 ("gsfc_spline", "parametric"), ("gsfc_spline", "edge_shuffle"), ("gsfc_spline", "wperm"),
                 ("vr_dR2_spline", "wperm")]
    short = {("raw_pearson_nonzero", "parametric"): r"raw\,P", ("raw_pearson_nonzero", "wperm"): r"raw\,W",
             ("partial_corr_distance", "parametric"): r"part.\,P", ("partial_corr_distance", "wperm"): r"part.\,W",
             ("gsfc_spline", "parametric"): r"gSFC\,P", ("gsfc_spline", "edge_shuffle"): r"gSFC\,E",
             ("gsfc_spline", "wperm"): r"gSFC\,W", ("vr_dR2_spline", "wperm"): r"VR$\Delta$\,W"}
    for c in CALS:
        null_ids = sorted({x.id for x in B.amended_null_cells(B.build_cells(cfgs[c]),
                                                              cfgs[c]["certification"]["amended"])},
                          key=lambda s: (int(re.match(r"S(\d+)", s).group(1)), s))
        rows = []
        for cid in null_ids:
            row = [tt(cid)]
            for e, i in sel_pairs:
                r = S[(S.calibration == c) & (S.cell == cid) & (S.estimator == e) & (S.inference == i) &
                      (S.metric == "node_reject")]
                if len(r) == 0:
                    row.append("--")
                    continue
                v = float(r["mean"].iloc[0])
                lo, hi = cfgs[c]["certification"]["amended"]["lo"], cfgs[c]["certification"]["amended"]["hi"]
                s_ = num(v)
                row.append(r"\textbf{" + s_ + "}" if (v < lo or v > hi) else s_)
            rows.append(row)
        (T / f"B_typeI_{c}.tex").write_text(longtable(
            ["null cell"] + [short[p] for p in sel_pairs], rows, "@{}l" + "r" * len(sel_pairs) + "@{}",
            f"Node-level type-I error (mean fraction of nodes rejected at $\\alpha=0.05$) in every Amendment-1 null cell, "
            f"{CALNAME[c]} calibration. Bold: outside [{M['cert:band:lo']}, {M['cert:band:hi']}]. Columns: raw Pearson, "
            r"partial $r\,|\,D$, gSFC and VR $\Delta R^2$ (spline) under parametric (P), FC edge-shuffle (E) or SC "
            r"weight-permutation (W) inference. SYNTHETIC.", f"tab:s-typeI-{c}"))

    # calibration fit table (exploration targets vs simulated at g = 0)
    stats_ = [("density", "SC density"), ("interhemi_frac", "interhemispheric edge fraction"),
              ("mean_edge_length", "mean edge length (mm)"), ("corr_lw_D", r"$r(\log w, D)$"),
              ("lw_sd", r"SD $\log w$"), ("logdeg_sd", "SD log degree"), ("logstr_sd", "SD log strength"),
              ("deg_sa", r"$\rho$(degree, S-A)"), ("str_sa", r"$\rho$(strength, S-A)"), ("corr_fc_D", r"$r(\mathrm{FC}, D)$"),
              ("mean_fc", "mean FC"), ("fc_resid_var", "FC structured residual var."), ("mean_raw", "mean raw SFC"),
              ("mean_gsfc", "mean gSFC")]
    rows = []
    for k, lab in stats_:
        row = [lab]
        for c in CALS:
            d = cal["datasets"][c]
            row += [num(d["targets_empirical_mean"][k]), num(d["simulated_g0_mean"]["G1"][k]),
                    num(d["simulated_g0_mean"]["G2"][k])]
        rows.append(row)
    txt = [r"\begin{tabular}{@{}lrrrrrr@{}}", r"\toprule",
           r" & \multicolumn{3}{c}{MICA-like} & \multicolumn{3}{c}{HCP-like} \\",
           r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
           r"statistic & exploration & G1 & G2 & exploration & G1 & G2 \\", r"\midrule"]
    txt += [" & ".join(r) + r" \\" for r in rows] + [r"\bottomrule", r"\end{tabular}"]
    (T / "B_calibration_fit.tex").write_text("% GENERATED by benchmark_macros.py from calibration_params.json\n" +
                                             "\n".join(txt) + "\n")
    # generator parameters table
    gkeys = [("G1", "lam", r"$\lambda$ (mm)"), ("G1", "lam_w", r"$\lambda_w$ (mm)"), ("G1", "sigma_w", r"$\sigma_w$"),
             ("G1", "sigma_deg", r"$\sigma_\mathrm{deg}$"), ("G1", "interhemi_logit", r"$\kappa$"),
             ("G1", "alpha", r"$\alpha$"), ("G1", "sigma_k", r"$\sigma_k$ (mm)"), ("G1", "net_gamma", r"$\gamma_\mathrm{net}$"),
             ("G1", "T", "$T$"), ("G2", "eta", r"$\eta$"), ("G2", "gamma", r"$\gamma$"), ("G2", "T", "$T$")]
    rows = []
    for g, k, lab in gkeys:
        row = [g, lab]
        for c in CALS:
            v = cal["datasets"][c]["generator_params"][g].get(k)
            row.append("--" if v is None else (intf(v) if k == "T" else num(v)))
        rows.append(row)
    (T / "B_generator_params.tex").write_text(tabular(["generator", "parameter", "MICA-like", "HCP-like"], rows,
                                                      "@{}llrr@{}"))
    # post-hoc table
    rows = []
    for c in CALS:
        for _, r in sort_pairs(PH[(PH.calibration == c) & (PH.n_failures <= 3)]).iterrows():
            rows.append([CALNAME[c], pair_label(r.estimator, r.inference), rng_(r.node_type1_min, r.node_type1_max),
                         num(r.fwer_pooled), num(r.sa_spin_pooled), num(r.sa_smash_pooled), num(r.max_abs_rho),
                         intf(r.n_failures), "yes" if r.admissible else "no"])
    (T / "B_posthoc_noS1.tex").write_text(tabular(
        ["calibration", "(estimator, inference)", "node type-I", "FWER", "S-A spin", "S-A SMASH", r"max $|\bar\rho|$",
         "failures", "within bands"], rows, "@{}llrrrrrrc@{}"))
    # power table
    rows = []
    for e, i in [("raw_pearson_nonzero", "parametric"), ("raw_pearson_nonzero", "wperm"),
                 ("raw_spearman_nonzero", "wperm"), ("partial_corr_distance", "parametric"),
                 ("partial_corr_distance", "wperm"), ("gsfc_spline", "parametric"), ("gsfc_spline", "edge_shuffle"),
                 ("gsfc_spline", "wperm"), ("vr_dR2_spline", "parametric"), ("vr_dR2_spline", "wperm"),
                 ("dR2_cv", "sign_rule")]:
        row = [pair_label(e, i)]
        for c in CALS:
            r = PW[(PW.calibration == c) & (PW.estimator == e) & (PW.inference == i)].iloc[0]
            row.append(f"{num(r.power)} ({num(r.se)})")
        rows.append(row)
    (T / "B_power_gcal.tex").write_text(tabular(["{}(estimator, inference)", "MICA-like", "HCP-like"], rows, "@{}lrr@{}"))
    # mechanism table
    rows = [[lab, num(r["node"]), num(r["se"]), num(r["fwer"], 2)] for lab, r in zip(
        ["S1 as run (strength normalisation on, SC-independent FC component on)", "strength normalisation off ($\\kappa=0$)",
         "SC-independent FC component off ($\\gamma_\\mathrm{net}=0$)", "both off",
         "S2-like SC noise, static FC kernel"], mech)]
    (T / "B_mechanism.tex").write_text(tabular(["S1-like variant (G1, MICA-like)", "node type-I", "MC-SE",
                                                "map FWER (BH-any)"], rows, "@{}p{0.52\\linewidth}rrr@{}"))

    # deviations / incidents table (benchmark and design history), every number computed above
    dev = [
        ("Benchmark replicates", f"null cells: {M['reps:mainnull']} replicates for raw Pearson/Spearman, partial "
         f"$r\\,|\\,D$ and gSFC under parametric, edge-shuffle and weight-permutation inference; {M['reps:vrwperm']} for "
         f"VR estimators under weight permutation; S4 power cells {M['power:nreps']}", "compute budget", "declared"),
        ("Restricted coverage", f"{M['cov:restricted:npairs']} pairs per calibration (binary rewiring, strength-preserving "
         f"weight permutation, VR edge shuffle, CV $\\Delta R^2$ weight permutation) evaluated in {M['cov:restricted:ncells']} "
         f"null cells (S1/S2) with {M['s12:rewire:nreps']} replicates; S4 $g={M['g:moderate']}$ power at {M['reps:VP']} replicates",
         "compute budget", "these pairs cannot be certified; all failed in the cells evaluated"),
        ("Map-level FWER for permutation nulls", f"from {M['reps:permfwer']} replicates; {M['maxT:discarded']} pre-fix "
         "rows discarded; VR estimators under weight permutation have no valid map-level FWER", "max-$T$ defect (next row)",
         "VR verdicts rest on node-level failures"),
        ("max-$T$ defect", f"null-only standardisation gave FWER {M['maxT:before']} under exact exchangeability; "
         f"observed-inclusive standardisation gives {M['maxT:after']} (regression test added)", "bug found during the run",
         "affected rows discarded before any certification was computed"),
        ("Calibrated effect size", f"$g_\\mathrm{{cal}}$ capped at {M['gcal:value']}: simulated mean gSFC "
         f"{M['gcal:achieved:range']} vs exploration {M['gcal:mica:target']} (MICA) and {M['gcal:domhof:target']} (HCP)",
         "generators cannot reach the empirical value", "power is reported at the cap"),
        ("Whole-matrix (global) estimators", "parametric $p$ in every cell; permutation only in S1/S2; not certified",
         "compute budget", "no global estimator is used"),
        ("S7 node-count cells", "S-A axis transferred to $N=100/400$ by nearest Schaefer-200 centroid; sphere coordinates "
         "approximated from fsaverage5 centroids", "no released S-A values at these resolutions", "approximation"),
        ("Permutation level", f"equal-tailed $p$ with $P={M['inf:Pwperm']}$ has exact level {M['inf:exactlevel']}",
         "finite $P$", "slightly conservative node-level permutation tests"),
        ("Firewall incident", "Schaefer-200 files of Domhof subject 001 (confirmatory) were present in the exploration "
         "bundle; never loaded, deleted unread; subject stays confirmatory", "packaging error", "none on data access"),
        ("Certification Amendment 1", "per-cell point-estimate band replaced by an exact binomial liberality test plus a "
         "pooled band; S6 grid extended; S8 added", "original rule fails exactly calibrated tests often",
         "made before any benchmark-v1 result was seen; both rules reported"),
        ("Plan re-specification", f"no admissible pair under either rule ({M['cert:nadm:total']} of "
         f"{intf(4 * int(M['cert:npairs']))} pair--calibration--rule combinations) $\\Rightarrow$ no primary estimator; "
         "confirmatory endpoints re-specified as C1/C2; the gradient test became descriptive D1",
         "pre-specified contingency", "made before any confirmatory subject was opened (plan \\S0.10)"),
    ]
    rows = [[a_, b_, c_, d_] for a_, b_, c_, d_ in dev]
    (T / "B_deviations_history.tex").write_text(
        r"\begin{tabular}{@{}p{0.17\linewidth}p{0.43\linewidth}p{0.17\linewidth}p{0.17\linewidth}@{}}" + "\n\\toprule\n"
        "item & what & reason & consequence \\\\\n\\midrule\n" +
        "\n".join(" & ".join(r) + r" \\" for r in rows) + "\n\\bottomrule\n\\end{tabular}\n")

    # ---- frozen-plan provenance (git + file hashes; plan v1 §9)
    import subprocess
    from datetime import datetime, timezone

    def git(*args):
        return subprocess.run(["git", "-C", str(REPO), *args], capture_output=True, text=True, check=True).stdout.strip()
    plan = "docs/analysis_plan_v1.md"
    c_add = git("log", "--diff-filter=A", "--format=%H", "--", plan).splitlines()[-1]
    if git("diff", c_add, "HEAD", "--", plan):
        raise Fail("analysis plan changed after the freeze commit")
    t = datetime.fromisoformat(git("log", "-1", "--format=%cI", c_add)).astimezone(timezone.utc)
    put("plan:commit", tt(c_add[:7]))
    put("plan:freezeutc", t.strftime("%Y-%m-%d %H:%M:%S UTC"))
    put("plan:sha256", tt(sha(REPO / plan)))
    put("plan:sha256short", tt(sha(REPO / plan)[:12]))
    for k, f in (("config", "configs/empirical_confirmatory.yaml"), ("configsec", "configs/empirical_confirmatory_secondary.yaml")):
        put(f"plan:{k}sha", tt(sha(REPO / f)[:12]))

    # ---- write macros
    lines = ["% GENERATED by scripts/figures/benchmark_macros.py — do not edit by hand. SYNTHETIC benchmark v1.",
             "% sources (sha256):"] + [f"%   {f}  {sha(bd / f)}" for f in FILES] + \
            [f"%   configs/v1/{c}_A.json  {sha(cd / f'{c}_A.json')}" for c in CALS]
    for k, v in M.items():
        if "{" in k or "}" in k:
            raise Fail(f"bad key {k}")
        lines.append(f"\\setbench{{{k}}}{{{v}}}")
    (ms / "benchmark_macros.tex").write_text("\n".join(lines) + "\n")
    print(f"wrote {len(M)} benchmark keys -> {ms / 'benchmark_macros.tex'}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Fail as e:
        print("ERROR:", e, file=sys.stderr)
        sys.exit(2)

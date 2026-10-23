#!/usr/bin/env python
"""Benchmark-v1 figures rendered from the benchmark output files (SYNTHETIC).

  F1_synthetic_g0      node-wise mean of raw SFC and gSFC in calibrated null cells (input: make_synthetic_g0_maps.py npz)
  F2S_maplevel_heatmap map-level type-I (FWER; S-A spin; S-A BrainSMASH) in every Amendment-1 null cell
  F4_bias_mechanics    node-mean estimate and its correlation with degree versus density, node count, hub spread
F2 (node-level heatmap + power) is the benchmark-track render and is copied unchanged (--f2).

  python scripts/figures/make_benchmark_figures.py --bench results/benchmark_v1 \
      --synthetic mica=<npz> domhof=<npz> --f2 <F2.pdf> --out manuscript/figures
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style  # noqa: E402

style.os_env_threads(1)
import matplotlib as mpl  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import BoundaryNorm, ListedColormap  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from scfc import benchmark as B  # noqa: E402

CALS = ("mica", "domhof")
CALNAME = {"mica": "MICA-like calibration", "domhof": "HCP-like calibration"}
# benchmark-figure estimator colours (Dark2), identical to the copied F2 render so colours thread across F2/F4
BCOL = {"raw_pearson_nonzero": "#d95f02", "partial_corr_distance": "#7570b3", "gsfc_spline": "#1b9e77",
        "vr_dR2_spline": "#e7298a", "vr_r2": "#e6ab02", "raw_spearman_nonzero": "#fc8d62", "dR2_cv": "#66a61e"}
BNAME = {"raw_pearson_nonzero": "raw Pearson", "raw_spearman_nonzero": "raw Spearman",
         "partial_corr_distance": "partial r | D", "gsfc_spline": "gSFC (spline)", "dR2_cv": "CV ΔR²",
         "vr_r2": "VR R²", "vr_dR2_spline": "VR ΔR² (spline)"}
INAME = {"parametric": "param.", "edge_shuffle": "edge shuffle", "wperm": "weight perm.",
         "wperm_str": "weight perm. (strength)", "rewire": "rewire", "sign_rule": "sign rule"}
EST_ORDER = list(BNAME)
INF_ORDER = list(INAME)
BOUNDS = [0, 0.01, 0.025, 0.075, 0.15, 0.3, 0.6, 1.0]
CMAP = ListedColormap(["#2166ac", "#92c5de", "#f2f2f2", "#fddbc7", "#f4a582", "#d6604d", "#67001f"])
NORM = BoundaryNorm(BOUNDS, CMAP.N)


def null_cells(cfg):
    ids = [c.id for c in B.amended_null_cells(B.build_cells(cfg), cfg["certification"]["amended"])]
    return sorted(ids, key=lambda s: (int(re.match(r"S(\d+)", s).group(1)), s))


def overlaps(fig):
    """§9.1 geometric check: overlapping visible text boxes, or text outside the figure."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    fb = fig.bbox
    T = [(t, t.get_window_extent(r)) for t in fig.findobj(mpl.text.Text) if t.get_visible() and t.get_text().strip()]
    bad = [(a.get_text(), b.get_text()) for i, (a, ba) in enumerate(T) for b, bb in T[i + 1:] if ba.overlaps(bb)]
    out = [t.get_text() for t, b in T if b.x0 < fb.x0 - 1 or b.y0 < fb.y0 - 1 or b.x1 > fb.x1 + 1 or b.y1 > fb.y1 + 1]
    return bad, out


def save(fig, out, stem):
    bad, outside = overlaps(fig)
    fig.savefig(out / f"{stem}.pdf")
    fig.savefig(out / f"{stem}.png", dpi=300)
    plt.close(fig)
    print(f"{stem}: {len(bad)} text overlaps, {len(outside)} texts outside figure", bad[:5], outside[:5])
    return len(bad) + len(outside)


# ============================================================================ F1 synthetic panel
def f1_synthetic(npz, S, out):
    style.apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.7), sharey=True, gridspec_kw=dict(wspace=0.06))
    checks = []
    for ax, c in zip(axes, CALS):
        z = np.load(npz[c], allow_pickle=True)
        cells = np.array(z["cell"])
        groups = [("S2", "full generator, g = 0"), ("S1", "geometry only")]
        xt, xl = [], []
        x0 = 0
        for scen, lab in groups:
            m = np.array([s.startswith(scen + "_") for s in cells])
            for j, (key, est, name) in enumerate([("raw", "raw_pearson_nonzero", "raw SFC"),
                                                   ("primary", str(z["primary_name"]), "gSFC")]):
                v = np.nanmean(z[key][m], 0)
                x = x0 + j
                jit = (np.random.default_rng(0).random(v.size) - 0.5) * 0.5
                col = style.EST_COL["raw" if key == "raw" else "primary"]
                ax.scatter(x + jit, v, s=3, color=col, alpha=0.6, lw=0, zorder=2)
                ax.plot([x - 0.3, x + 0.3], [np.nanmedian(v)] * 2, color="k", lw=1.2, zorder=3)
                xt.append(x)
                xl.append(name)
                # check against the benchmark summary (node-mean estimate; summary covers all benchmark replicates)
                ids = sorted(set(cells[m]))
                ref = S[(S.calibration == c) & S.cell.isin(ids) & (S.estimator == est) & (S.metric == "mean_est")]
                checks.append((c, scen, name, float(np.nanmean(z[key][m])), float(ref["mean"].mean()),
                               float(np.sqrt((ref.mc_se ** 2).sum()) / len(ref)), int(m.sum())))
            ax.text(x0 + 0.5, 1.0, lab, transform=ax.get_xaxis_transform(), ha="center", va="bottom",
                    fontsize=style.SIZES[1])
            x0 += 2.6
        ax.axhline(0, color="0.4", lw=0.6, zorder=1)
        ax.axvline(1.8, color="0.8", lw=0.6)
        ax.set_xticks(xt)
        ax.set_xticklabels(xl)
        ax.set_xlim(-0.6, x0 - 1.0)
        ax.set_title(CALNAME[c], pad=14)
        ax.margins(y=0.06)
    axes[0].set_ylabel("regional estimate (r)\nnode mean over replicates")
    style.panel_letter(axes[0], "a")
    style.panel_letter(axes[1], "b", dx=-0.07)
    n = save(fig, out, "F1_synthetic_g0")
    chk = pd.DataFrame(checks, columns=["calibration", "scenario", "estimator", "npz_mean", "summary_mean",
                                        "summary_se", "n_maps"])
    chk.to_csv(out / "F1_synthetic_g0_check.csv", index=False)
    print(chk.round(4).to_string())
    return n


# ============================================================================ F2S
def f2s(S, C, cfgs, out):
    style.apply_style()
    am = C[C.rule == "amendment_1"]
    fc = am[(am.calibration == "mica") & am.full_coverage.astype(bool)][["estimator", "inference"]].copy()
    fc["_e"] = fc.estimator.map(EST_ORDER.index)
    fc["_i"] = fc.inference.map(INF_ORDER.index)
    pairs = [tuple(x) for x in fc.sort_values(["_e", "_i"])[["estimator", "inference"]].values]
    ests = [e for e in EST_ORDER if e in set(am.estimator)]
    fig = plt.figure(figsize=(7.2, 8.6))
    gs = fig.add_gridspec(3, 3, height_ratios=[len(pairs), len(ests), len(ests)], width_ratios=[1, 1, 0.035],
                          hspace=0.22, wspace=0.05, left=0.2, right=0.92, top=0.96, bottom=0.07)
    rows = [("map_fwer_any", None, "node-map FWER"),
            ("map_sa_reject", "spin", "S-A test, spin null"),
            ("map_sa_reject", "smash", "S-A test, BrainSMASH null")]
    have = S[(S.metric == "map_fwer_any")].groupby(["estimator", "inference"]).size()
    pairs = [p for p in pairs if p in have.index]      # pairs with a valid map-level FWER
    for ri, (metric, inf, title) in enumerate(rows):
        for ci, c in enumerate(CALS):
            ax = fig.add_subplot(gs[ri, ci])
            cells = null_cells(cfgs[c])
            ylab = [f"{BNAME[e]} · {INAME[i]}" for e, i in pairs] if inf is None else [BNAME[e] for e in ests]
            M = np.full((len(ylab), len(cells)), np.nan)
            s = S[(S.calibration == c) & (S.metric == metric) & S.cell.isin(cells)]
            for yi in range(len(ylab)):
                e, i = pairs[yi] if inf is None else (ests[yi], inf)
                r = s[(s.estimator == e) & (s.inference == i)].set_index("cell")["mean"]
                M[yi] = r.reindex(cells).to_numpy()
            ax.imshow(np.ma.masked_invalid(M), cmap=CMAP, norm=NORM, aspect="auto", interpolation="nearest")
            for yy, xx in zip(*np.where(np.isnan(M))):
                ax.text(xx, yy, "×", ha="center", va="center", fontsize=4, color="0.45")
            scen = [re.match(r"(S\d+)", x).group(1) for x in cells]
            bounds = [k for k in range(1, len(scen)) if scen[k] != scen[k - 1]]
            for b in bounds:
                ax.axvline(b - 0.5, color="k", lw=0.5)
            starts = [0] + bounds
            ends = bounds + [len(scen)]
            ax.set_xticks([(a + b - 1) / 2 for a, b in zip(starts, ends)])
            ax.set_xticklabels([scen[a] for a in starts], fontsize=style.SIZES[2])
            ax.tick_params(axis="x", length=0)
            ax.set_yticks(range(len(ylab)))
            ax.set_yticklabels(ylab if ci == 0 else [], fontsize=style.SIZES[2])
            if inf is None:
                for k in range(1, len(pairs)):
                    if pairs[k][0] != pairs[k - 1][0]:
                        ax.axhline(k - 0.5, color="k", lw=0.5)
            ax.set_title(f"{CALNAME[c].split()[0]}: {title}", loc="left")
            style.panel_letter(ax, "abcdef"[ri * 2 + ci], dx=-0.05, dy=1.0)
            if ri == 2:
                ax.set_xlabel("null cell, grouped by scenario")
    cax = fig.add_subplot(gs[:, 2])
    cb = mpl.colorbar.ColorbarBase(cax, cmap=CMAP, norm=NORM, boundaries=BOUNDS, ticks=BOUNDS, spacing="uniform")
    cb.set_label("map-level rejection rate at g = 0 (grey = inside [0.025, 0.075]; × = not evaluated)")
    cb.ax.tick_params(labelsize=style.SIZES[2])
    return save(fig, out, "F2S_maplevel_heatmap")


# ============================================================================ F4
def f4(S, out):
    style.apply_style()
    ests = ["raw_pearson_nonzero", "partial_corr_distance", "gsfc_spline", "vr_dR2_spline", "vr_r2"]
    fig = plt.figure(figsize=(7.2, 8.4))
    gs = fig.add_gridspec(5, 3, height_ratios=[0.16, 1, 1, 1, 1], hspace=0.35, wspace=0.08,
                          left=0.11, right=0.985, top=0.985, bottom=0.06)
    lax = fig.add_subplot(gs[0, :])
    lax.axis("off")
    h = [Line2D([], [], color=BCOL[e], lw=1.6, label=BNAME[e]) for e in ests]
    h += [Line2D([], [], color="k", lw=1.0, marker="o", ms=3, label="G1 (solid, circles)"),
          Line2D([], [], color="k", lw=1.0, ls="--", marker="s", ms=3, label="G2 (dashed, squares)"),
          Line2D([], [], color="k", lw=1.0, alpha=1.0, label="g = 0 (no coupling; opaque)"),
          Line2D([], [], color="k", lw=1.0, alpha=0.35, label="g = 0.5 (faded)")]
    lax.legend(handles=h, ncol=5, loc="center", fontsize=style.SIZES[1], handlelength=2.2, columnspacing=1.2)

    def series(c, metric, e, gen, g, axis):
        gtag = f"g{g:.2f}"
        if axis == "density":
            pat = re.compile(rf"S6_{gen}_dens([0-9.]+)_{gtag}$")
        elif axis == "N":
            pat = re.compile(rf"S7_{gen}_N(\d+)_{gtag}$")
        else:
            pat = re.compile(rf"S5_{gen}_deg([0-9.]+)_{gtag}$")
        r = S[(S.calibration == c) & (S.metric == metric) & (S.estimator == e) & (S.inference == "none")]
        xs, ys, es = [], [], []
        for _, row in r.iterrows():
            m = pat.match(row.cell)
            if m:
                xs.append(float(m.group(1)))
                ys.append(row["mean"])
                es.append(1.96 * row.mc_se)
        if axis == "N":                                   # N = 200 is the base geometry: S2 (g = 0) / S4 (g = 0.5)
            base = f"S2_{gen}_g0.00" if g == 0 else f"S4_{gen}_{gtag}"
            b = r[r.cell == base]
            if len(b):
                xs.append(200.0)
                ys.append(b["mean"].iloc[0])
                es.append(1.96 * b.mc_se.iloc[0])
        o = np.argsort(xs)
        return np.array(xs)[o], np.array(ys)[o], np.array(es)[o]

    rows = [("mica", "mean_est", "MICA-like\nnode-mean estimate"), ("domhof", "mean_est", "HCP-like\nnode-mean estimate"),
            ("mica", "corr_degree", "MICA-like\nρ(estimate, degree)"), ("domhof", "corr_degree", "HCP-like\nρ(estimate, degree)")]
    cols = [("density", "SC density (S6)"), ("N", "number of nodes (S7; 200 = base geometry)"),
            ("deg", "hub spread σ_deg (S5)")]
    k = 0
    for ri, (c, metric, ylab) in enumerate(rows):
        share = None
        for ci, (axis, xlab) in enumerate(cols):
            ax = fig.add_subplot(gs[ri + 1, ci], sharey=share)
            share = share or ax
            for e in ests:
                for gen, ls, mk in (("G1", "-", "o"), ("G2", "--", "s")):
                    for g, al in ((0.0, 1.0), (0.5, 0.35)):
                        x, y, er = series(c, metric, e, gen, g, axis)
                        if len(x):
                            ax.errorbar(x, y, yerr=er, color=BCOL[e], ls=ls, marker=mk, ms=2.2, lw=0.9, alpha=al,
                                        elinewidth=0.6, capsize=0)
            ax.axhline(0, color="0.5", lw=0.5, zorder=0)
            if axis == "N":
                ax.set_xticks([100, 200, 400])
            if ci == 0:
                ax.set_ylabel(ylab)
            else:
                plt.setp(ax.get_yticklabels(), visible=False)
            if ri == 3:
                ax.set_xlabel(xlab)
            ax.margins(x=0.05, y=0.08)
            style.panel_letter(ax, "abcdefghijkl"[k], dx=-0.10 if ci == 0 else -0.05, dy=1.0)
            k += 1
    return save(fig, out, "F4_bias_mechanics")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", required=True)
    ap.add_argument("--configs", default=str(REPO / "configs" / "v1"))
    ap.add_argument("--synthetic", nargs=2, metavar="CAL=NPZ", required=True)
    ap.add_argument("--f2", required=True, help="benchmark-track F2 render (pdf; png alongside if present)")
    ap.add_argument("--out", default=str(REPO / "manuscript" / "figures"))
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    S = pd.read_csv(Path(a.bench) / "benchmark_v1_summary.csv", low_memory=False)
    C = pd.read_csv(Path(a.bench) / "certification_v1.csv")
    cfgs = {c: json.load(open(Path(a.configs) / f"{c}_A.json")) for c in CALS}
    npz = dict(x.split("=", 1) for x in a.synthetic)
    bad = f1_synthetic(npz, S, out) + f2s(S, C, cfgs, out) + f4(S, out)
    shutil.copyfile(a.f2, out / "F2_calibration_heatmap_power.pdf")
    png = Path(a.f2).with_suffix(".png")
    if png.exists():
        shutil.copyfile(png, out / "F2_calibration_heatmap_power.png")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())

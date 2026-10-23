#!/usr/bin/env python
"""Build all manuscript figures (F1, F3, F5 from empirical outputs; F2/F4 copied from the benchmark track).

  python scripts/figures/make_all.py --results confirmatory_results --qc qc_confirmatory \\
      --synthetic-g0 benchmark_v1_out/synthetic_g0_maps.npz --f2 <F2.pdf> --f4 <F4.pdf> --manuscript manuscript

The results label (EXPLORATORY / CONFIRMATORY, read from decision.csv and checked against every input table) decides
the output directory: EXPLORATORY -> manuscript/figures_exploratory/ with a watermark; CONFIRMATORY -> manuscript/figures/.
Inputs used (all written by scripts/run_empirical.py, scripts/decide_primary.py, scripts/qc_empirical.py):
  decision.csv, group_sa.csv, group_nodes.csv, negative_control_reps.csv, spatial_null_surrogates.npz,
  distance_decay.csv (qc dir).  The spatial-null surrogates are the cached S-A surrogates of the run; if the cache is
  absent the script stops unless --regenerate-surrogates is given (then they are rebuilt with the run's seeds and the
  regenerated p-values are checked against group_sa.csv).
Colour scales: one symmetric diverging scale, centred at 0, shared by raw SFC and the primary estimator in every map.
"""
from __future__ import annotations

import argparse
import json, os
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style  # noqa: E402

style.os_env_threads(1)
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import gridspec  # noqa: E402

RAW = "raw_pearson_nonzero"
DS = ["mica-mics", "domhof-ebrains"]
ESTNAME = {RAW: "raw SFC", "gsfc_spline": "gSFC"}
REPO = Path(__file__).resolve().parents[2]


def est_label(e):
    return ESTNAME.get(e, e)


# ============================================================================ inputs
class Inputs:
    def __init__(self, results, qc=None, regen=False, smash_chunks=None, results_secondary=None):
        self.d = Path(results)
        self.qc = Path(qc) if qc else self.d
        self.dec = pd.read_csv(self.d / "decision.csv")
        self.gsa = pd.read_csv(self.d / "group_sa.csv")
        self.nodes = pd.read_csv(self.d / "group_nodes.csv")
        self.nc = pd.read_csv(self.d / "negative_control_reps.csv")
        if results_secondary:   # D2/D3 nulls (strength-preserving weight permutation, mismatch) from the K=200 run
            nc2 = pd.read_csv(Path(results_secondary) / "negative_control_reps.csv")
            dup = set(nc2.null) & set(self.nc.null)
            if dup:
                raise SystemExit(f"null(s) {dup} present in both results directories")
            self.nc = pd.concat([self.nc, nc2], ignore_index=True)
        labels = set(self.dec.label) | set(self.gsa.label) | set(self.nodes.label) | set(self.nc.label)
        if len(labels) != 1:
            raise SystemExit(f"mixed labels {labels}")
        self.label = labels.pop()
        self.primary = self.dec.primary_estimator.iloc[0]
        self.sa = self.nodes[(self.nodes.dataset == DS[0]) & (self.nodes.estimator == RAW)].sort_values("node").sa_axis.to_numpy()
        self.surr = self._surrogates(regen, smash_chunks)

    def group_map(self, ds, est, scale="r"):
        d = self.nodes[(self.nodes.dataset == ds) & (self.nodes.estimator == est)].sort_values("node")
        v = d.group_mean.to_numpy(float)
        return np.tanh(v) if scale == "r" else v

    def _surrogates(self, regen, smash_chunks):
        p = self.d / "spatial_null_surrogates.npz"
        if not p.exists():
            if not regen:
                raise SystemExit(f"{p} missing; pass --regenerate-surrogates to rebuild with the run's seeds")
            raise SystemExit("run scripts/figures/regenerate_surrogates.py <config> --out " + str(p) + " first")
        z = np.load(p, allow_pickle=True)
        out = {k: z[k] for k in z.files if k != "key"}
        # integrity: surrogate p-values must reproduce group_sa.csv
        sys.path.insert(0, str(REPO))
        from scfc.empirical import SpatialNullTester
        t = SpatialNullTester(self.sa, out)
        worst = 0.0
        for ds in DS:
            for est in (RAW, self.primary):
                r = t.test(self.group_map(ds, est, scale="z"))
                o = self.gsa[(self.gsa.dataset == ds) & (self.gsa.estimator == est)].iloc[0]
                for k in ("p_spin_vasa", "p_smash"):
                    worst = max(worst, abs(r[k] - o[k]))
        if worst > 1e-9:
            raise SystemExit(f"spatial surrogates do not reproduce group_sa.csv p-values (max diff {worst:.3g})")
        self.surrogate_check = worst
        return out


# ============================================================================ surface helper
class Surf:
    def __init__(self):
        from nilearn import datasets as nds
        self.fs5 = nds.fetch_surf_fsaverage("fsaverage5")
        self.vi = np.load(REPO / "configs" / "schaefer200_fsaverage5_vertex_index.npz")

    def n2v(self, vals, h):
        idx = self.vi[h]
        out = np.full(idx.size, np.nan)
        m = idx >= 0
        out[m] = vals[idx[m]]
        return out

    def draw(self, fig, spec, vals, h, view, vmax):
        from nilearn import plotting
        ax = fig.add_subplot(spec, projection="3d")
        mesh = self.fs5.infl_left if h == "lh" else self.fs5.infl_right
        bg = self.fs5.sulc_left if h == "lh" else self.fs5.sulc_right
        plotting.plot_surf_stat_map(mesh, self.n2v(vals, h), hemi="left" if h == "lh" else "right", view=view,
                                    bg_map=bg, cmap=style.DIVERGING, vmin=-vmax, vmax=vmax, colorbar=False, axes=ax,
                                    figure=fig, engine="matplotlib")
        ax.set_box_aspect(None, zoom=1.65)
        return ax


def shared_vmax(maps):
    m = max(np.nanmax(np.abs(v)) for v in maps)
    return float(np.ceil(m * 20) / 20)


def colorbar(fig, cax, vmax, label):
    sm = plt.cm.ScalarMappable(cmap=style.DIVERGING, norm=plt.Normalize(-vmax, vmax))
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal")
    cb.set_ticks([-vmax, 0, vmax])
    cb.set_label(label)
    cb.outline.set_visible(False)


# ============================================================================ F1
def make_f1(I: Inputs, surf: Surf, out_dir, synth=None):
    dec = pd.read_csv(I.qc / "distance_decay.csv")
    has_syn = synth is not None
    fig = plt.figure(figsize=(7.2, 6.4))
    gs = gridspec.GridSpec(2, 1, height_ratios=[1.0, 1.25], hspace=0.38, figure=fig)
    ncol = 3 if has_syn else 2
    g1 = gridspec.GridSpecFromSubplotSpec(1, ncol, subplot_spec=gs[0], wspace=0.45)
    letters = iter("abcdef")
    for k, (col, yl, ttl) in enumerate([
            ("log10_sc_mean", "log$_{10}$ SC weight\n(relative to subject maximum)", "SC weight falls with distance"),
            ("fc_mean", "mean FC (Pearson r)", "FC falls with distance")]):
        ax = fig.add_subplot(g1[k])
        for ds in DS:
            for s, dd in dec[dec.dataset == ds].groupby("subject"):
                dd = dd[dd.n_pairs >= 20]
                y = dd[col] - dd[col].max() if col == "log10_sc_mean" else dd[col]
                ax.plot(dd.d_mid, y, color=style.DATASET_COL[ds], lw=0.6, alpha=0.55)
        ax.set_xlabel("Euclidean distance (mm)")
        ax.set_ylabel(yl)
        ax.set_title(ttl)
        ax.margins(0.04)
        style.panel_letter(ax, next(letters))
        if k == 0:
            for j, ds in enumerate(DS):
                n = dec[dec.dataset == ds].subject.nunique()
                ax.text(0.97, 0.95 - 0.09 * j, f"{'MICA-MICs' if ds == DS[0] else 'HCP'} (n = {n})", color=style.DATASET_COL[ds],
                        transform=ax.transAxes, fontsize=style.SIZES[1], ha="right", va="top")
        else:
            ax.axhline(0, color="0.6", lw=0.5, zorder=0)
    if has_syn:
        ax = fig.add_subplot(g1[2])
        z = np.load(synth, allow_pickle=True)
        for j, (key, lab, c) in enumerate([("raw", "raw SFC", style.EST_COL["raw"]),
                                           ("primary", est_label(str(z["primary_name"])), style.EST_COL["primary"])]):
            cells = np.array([str(c) for c in z["cell"]])
            keep = np.array([c.startswith("S2_") for c in cells]) if any(c.startswith("S2_") for c in cells) \
                else np.ones(len(cells), bool)      # F1 shows the full-generator null cells (S2) only
            v = np.nanmean(z[key][keep], 0)        # node-wise mean over replicates
            x = j + (np.random.default_rng(0).random(v.size) - 0.5) * 0.5
            ax.scatter(x, v, s=3, color=c, alpha=0.6, lw=0)
            ax.plot([j - 0.3, j + 0.3], [np.nanmedian(v)] * 2, color="k", lw=1.2)
        ax.axhline(0, color="0.4", lw=0.6)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["raw SFC", est_label(str(z["primary_name"]))])
        ax.set_xlim(-0.6, 1.6)
        ax.set_ylabel("regional estimate (r)\nnode mean over replicates")
        ttl = "Synthetic, no SC→FC dependence (g = 0)"
        ax.set_title(ttl)
        if bool(z["uncalibrated"]):
            ax.text(0.5, 0.5, "uncalibrated generator\nparameters (placeholder)", transform=ax.transAxes,
                    ha="center", va="center", fontsize=style.SIZES[2], color="0.35")
        style.panel_letter(ax, next(letters))
    # maps: MICA-MICs raw vs primary, one shared scale
    ds = DS[0]
    maps = [I.group_map(ds, RAW), I.group_map(ds, I.primary)]
    vmax = shared_vmax(maps)
    g2 = gridspec.GridSpecFromSubplotSpec(3, 5, subplot_spec=gs[1], wspace=0.0, hspace=0.05,
                                          width_ratios=[0.45, 1, 1, 1, 1], height_ratios=[1, 1, 0.12])
    views = [("lh", "lateral"), ("lh", "medial"), ("rh", "medial"), ("rh", "lateral")]
    for i, (est, v) in enumerate(zip([RAW, I.primary], maps)):
        axl = fig.add_subplot(g2[i, 0])
        axl.axis("off")
        axl.text(1.0, 0.5, f"{style.DATASET_NAME[ds]}\n{est_label(est)}", ha="right", va="center",
                 color=style.EST_COL["raw" if est == RAW else "primary"], transform=axl.transAxes)
        if i == 0:
            style.panel_letter(axl, next(letters), dx=0.0)
        for j, (h, view) in enumerate(views):
            surf.draw(fig, g2[i, j + 1], v, h, view, vmax)
    cax = fig.add_subplot(g2[2, 2:4])
    colorbar(fig, cax, vmax, "group-mean regional estimate (r); same scale for both rows")
    return style.save(fig, out_dir, "F1_geometry_and_coupling", I.label)


# ============================================================================ F3
def make_f3(I: Inputs, surf: Surf, out_dir):
    fig = plt.figure(figsize=(7.2, 9.4))
    gs = gridspec.GridSpec(3, 1, height_ratios=[1.75, 1.0, 1.0], hspace=0.42, figure=fig)
    rows = [(ds, e) for ds in DS for e in (RAW, I.primary)]
    vals = {r: I.group_map(*r) for r in rows}
    vmax = shared_vmax(vals.values())
    g1 = gridspec.GridSpecFromSubplotSpec(5, 5, subplot_spec=gs[0], wspace=0.0, hspace=0.04,
                                          width_ratios=[0.5, 1, 1, 1, 1], height_ratios=[1, 1, 1, 1, 0.14])
    views = [("lh", "lateral"), ("lh", "medial"), ("rh", "medial"), ("rh", "lateral")]
    for i, r in enumerate(rows):
        axl = fig.add_subplot(g1[i, 0])
        axl.axis("off")
        axl.text(1.0, 0.5, f"{style.DATASET_NAME[r[0]]}\n{est_label(r[1])}", ha="right", va="center",
                 color=style.DATASET_COL[r[0]], transform=axl.transAxes)
        if i == 0:
            style.panel_letter(axl, "a", dx=0.0)
        for j, (h, view) in enumerate(views):
            ax = surf.draw(fig, g1[i, j + 1], vals[r], h, view, vmax)
            if i == 0:
                ax.set_title(f"{'left' if h == 'lh' else 'right'} {view}", fontsize=style.SIZES[2], pad=-4,
                             loc="center")
    cax = fig.add_subplot(g1[4, 2:4])
    colorbar(fig, cax, vmax, "group-mean regional estimate (r); one scale for all rows")
    # b: scatter vs S-A rank (2 x 2)
    g2 = gridspec.GridSpecFromSubplotSpec(1, 4, subplot_spec=gs[1], wspace=0.55)
    sa_rank = stats.rankdata(I.sa)
    for k, r in enumerate(rows):
        ax = fig.add_subplot(g2[k])
        c = style.EST_COL["raw" if r[1] == RAW else "primary"]
        ax.scatter(sa_rank, vals[r], s=4, color=c, lw=0, alpha=0.8)
        rho = I.gsa[(I.gsa.dataset == r[0]) & (I.gsa.estimator == r[1])].rho.iloc[0]
        ax.text(0.04, 0.98, f"ρ = {rho:.2f}".replace("-", "\u2212"), transform=ax.transAxes, va="top",
                fontsize=style.SIZES[1], bbox=dict(fc="white", ec="none", alpha=0.8, pad=0.5))
        ax.set_xlabel("S-A axis rank")
        if k == 0:
            ax.set_ylabel("regional estimate (r)")
            style.panel_letter(ax, "b", dx=-0.4)
        ax.set_title(f"{'MICA' if r[0] == DS[0] else 'HCP'}: {est_label(r[1])}", color=style.DATASET_COL[r[0]])
        ax.margins(0.05)
    # c: null distributions for the primary estimator; d: bootstrap CIs
    g3 = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=gs[2], wspace=0.45, width_ratios=[1, 1, 1.05])
    from scfc.empirical import _std_ranks
    for k, ds in enumerate(DS):
        ax = fig.add_subplot(g3[k])
        m = I.group_map(ds, I.primary, scale="z")
        rm = _std_ranks(m)
        obs = float(I.gsa[(I.gsa.dataset == ds) & (I.gsa.estimator == I.primary)].rho.iloc[0])
        nulls = [("spin", "spin (Váša)", _std_ranks(I.surr["spin_vasa"]) @ rm / m.size),
                 ("smash", "BrainSMASH", _std_ranks(I.surr["smash"]) @ rm / m.size),
                 ("weightperm", "SC weight permutation",
                  I.nc[(I.nc.dataset == ds) & (I.nc.null == "weightperm") & (I.nc.estimator == I.primary)].rho.to_numpy())]
        bins = np.linspace(-0.8, 0.8, 65)
        for key, lab, x in nulls:
            ax.hist(x, bins=bins, density=True, histtype="step", color=style.NULL_COL[key], lw=1.0,
                    label=f"{lab} ({x.size:,})")
        ax.axvline(obs, color="k", lw=1.3)
        ax.text(obs, ax.get_ylim()[1] * 0.98, " observed", ha="left", va="top", fontsize=style.SIZES[2])
        ax.set_xlabel(f"ρ({est_label(I.primary)} map, S-A axis)")
        ax.set_title(f"{style.DATASET_NAME[ds]}", color=style.DATASET_COL[ds])
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        if k == 0:
            style.panel_letter(ax, "c", dx=-0.16)
            ax.legend(loc="upper left", fontsize=style.SIZES[2], handlelength=1.2, ncol=3,
                      bbox_to_anchor=(0.0, -0.32), columnspacing=1.0)
    ax = fig.add_subplot(g3[2])
    ylab = []
    for j, (ds, e) in enumerate(rows):
        o = I.gsa[(I.gsa.dataset == ds) & (I.gsa.estimator == e)].iloc[0]
        c = style.EST_COL["raw" if e == RAW else "primary"]
        y = len(rows) - 1 - j
        ax.plot([o.boot_bca_lo, o.boot_bca_hi], [y, y], color=c, lw=2)
        ax.plot(o.rho, y, "o", color=c, mec=style.DATASET_COL[ds], mew=1.2, ms=5)
        ylab.append((y, f"{'MICA' if ds == DS[0] else 'HCP'} {est_label(e)}"))
    ax.axvline(0, color="0.5", lw=0.6)
    ax.set_yticks([y for y, _ in ylab])
    ax.set_yticklabels([t for _, t in ylab])
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_xlabel("ρ with S-A axis (95% BCa CI)")
    ax.set_title("Subject bootstrap")
    ax.margins(x=0.08)
    style.panel_letter(ax, "d", dx=-0.75, dy=1.12)
    return style.save(fig, out_dir, "F3_what_survives", I.label)


# ============================================================================ F5
def clopper(k, n):
    from scipy.stats import beta
    lo = 0.0 if k == 0 else beta.ppf(0.025, k, n - k + 1)
    hi = 1.0 if k == n else beta.ppf(0.975, k + 1, n - k)
    return lo, hi


def make_f5(I: Inputs, out_dir):
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.9), gridspec_kw=dict(width_ratios=[1, 1, 1.15], wspace=0.5))
    combos = [(ds, e) for ds in DS for e in (RAW, I.primary)]
    for p, (null, ttl) in enumerate([("weightperm", "SC weights permuted\nwithin distance bins"),
                                     ("weightperm_strength", "Weights permuted,\nnode strength kept")]):
        ax = axs[p]
        ax.axhspan(0.025, 0.075, color="0.9", zorder=0)
        ax.axhline(0.05, color="0.4", lw=0.6, zorder=1)
        for j, (ds, e) in enumerate(combos):
            r = I.nc[(I.nc.dataset == ds) & (I.nc.null == null) & (I.nc.estimator == e)]
            if len(r) == 0:
                continue
            for t, (col, mk, dx) in enumerate([("p_spin_vasa", "o", -0.14), ("p_smash", "^", 0.14)]):
                k, n = int((r[col] < 0.05).sum()), len(r)
                lo, hi = clopper(k, n)
                c = style.EST_COL["raw" if e == RAW else "primary"]
                ax.plot([j + dx] * 2, [lo, hi], color=c, lw=1.2)
                ax.plot(j + dx, k / n, mk, color=c, mec=style.DATASET_COL[ds], mew=0.9, ms=4.5)
        ax.set_xticks(range(len(combos)))
        ax.set_xticklabels([f"{'MICA' if d == DS[0] else 'HCP'}\n{est_label(e)}" for d, e in combos])
        ax.set_ylim(-0.03, 1.03)
        ax.set_ylabel("map-level rejection rate (α = 0.05)" if p == 0 else "")
        ax.set_title(ttl)
        style.panel_letter(ax, "ab"[p], dx=-0.25)
        K = len(I.nc[(I.nc.dataset == DS[0]) & (I.nc.null == null) & (I.nc.estimator == RAW)])
        ax.text(0.98, 0.5, f"K = {K} per point\n○ spin  △ BrainSMASH\ngrey band 0.025–0.075\nbars: 95% CI",
                transform=ax.transAxes, ha="right", va="center", fontsize=style.SIZES[2], color="0.3")
    ax = axs[2]
    for j, (ds, e) in enumerate(combos):
        r = I.nc[(I.nc.dataset == ds) & (I.nc.null == "mismatch") & (I.nc.estimator == e)].rho.to_numpy()
        c = style.EST_COL["raw" if e == RAW else "primary"]
        if r.size:
            vp = ax.violinplot(r, [j], widths=0.7, showextrema=False)
            for b in vp["bodies"]:
                b.set_facecolor(c)
                b.set_edgecolor(style.DATASET_COL[ds])
                b.set_alpha(0.6)
        o = I.gsa[(I.gsa.dataset == ds) & (I.gsa.estimator == e)].rho.iloc[0]
        ax.plot([j - 0.35, j + 0.35], [o, o], color="k", lw=1.4)
    ax.axhline(0, color="0.6", lw=0.5)
    ax.set_xticks(range(len(combos)))
    ax.set_xticklabels([f"{'MICA' if d == DS[0] else 'HCP'}\n{est_label(e)}" for d, e in combos])
    ax.set_ylabel("ρ(group map, S-A axis)")
    ax.set_title("SC of another subject\n(mismatched pairing)")
    ax.text(0.02, 0.97, "black bar: matched SC", transform=ax.transAxes, ha="left", va="top", fontsize=style.SIZES[2])
    style.panel_letter(ax, "c", dx=-0.25)
    return style.save(fig, out_dir, "F5_negative_control", I.label)


# ============================================================================ F2 / F4 (benchmark track)
def copy_external(src, out_dir, stem):
    src = Path(src)
    done = []
    for ext in (".pdf", ".png"):
        s = src.with_suffix(ext)
        if s.exists():
            d = Path(out_dir) / f"{stem}{ext}"
            shutil.copy2(s, d)
            done.append(str(d))
    if not done:
        raise SystemExit(f"neither {src.with_suffix('.pdf')} nor .png exists")
    return done


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", required=True)
    ap.add_argument("--qc", default=None)
    ap.add_argument("--manuscript", default=str(REPO / "manuscript"))
    ap.add_argument("--synthetic-g0", default=None, help="npz from make_synthetic_g0_maps.py (F1 panel c)")
    ap.add_argument("--f2", default=None, help="benchmark-track F2 (pdf/png stem)")
    ap.add_argument("--f4", default=None, help="benchmark-track F4 (pdf/png stem)")
    ap.add_argument("--only", default="F1,F3,F5")
    ap.add_argument("--results-secondary", default=None, help="results dir of the secondary run (F5 panels b, c)")
    ap.add_argument("--regenerate-surrogates", action="store_true")
    a = ap.parse_args(argv)
    sys.path.insert(0, str(REPO))
    style.apply_style()
    I = Inputs(a.results, a.qc, a.regenerate_surrogates, results_secondary=a.results_secondary)
    out_dir = style.out_dir_for(I.label, a.manuscript)
    surf = Surf()
    made = {}
    todo = a.only.split(",")
    if "F1" in todo:
        made["F1"] = make_f1(I, surf, out_dir, a.synthetic_g0)
    if "F3" in todo:
        made["F3"] = make_f3(I, surf, out_dir)
    if "F5" in todo:
        made["F5"] = make_f5(I, out_dir)
    bench_dir = Path(a.manuscript) / "figures"     # synthetic benchmark figures are not split-dependent
    if a.f2:
        made["F2"] = copy_external(a.f2, bench_dir, "F2_estimator_calibration")
    if a.f4:
        made["F4"] = copy_external(a.f4, bench_dir, "F4_bias_mechanics")
    manifest = dict(label=I.label, primary=I.primary, results=os.path.relpath(Path(a.results).resolve(), REPO), results_secondary=a.results_secondary,
                    surrogate_p_check_maxdiff=I.surrogate_check, synthetic_g0=a.synthetic_g0, outputs=made)
    (out_dir / f"{'EXPLORATORY_' if I.label == 'EXPLORATORY' else ''}figure_manifest.json").write_text(
        json.dumps(manifest, indent=1))
    print(json.dumps(manifest, indent=1))


if __name__ == "__main__":
    main()

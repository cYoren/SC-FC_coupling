"""F1 draft (empirical panels): matrices for one exploration subject, distance-decay curves, group raw SFC vs gSFC
surface maps (EXPLORATORY).  Run from the repo root after run_empirical.py (--only real) and qc_empirical.py.
Expects figure-style helpers (apply_figure_style, panel_letter) when available; falls back to plain matplotlib."""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import gridspec
from nilearn import datasets as nds, plotting

from scfc import atlas, geometry as G
from scfc.io import mica

try:
    apply_figure_style()  # noqa: F821
    _pl = panel_letter    # noqa: F821
except NameError:
    def _pl(ax, s, **k):
        ax.text(-0.12, 1.08, s, transform=ax.transAxes, fontweight="bold", fontsize=10, va="bottom")

COL = {"mica-mics": "#1f5fa8", "domhof-ebrains": "#c9711f"}
NAME = {"mica-mics": "MICA-MICs", "domhof-ebrains": "Domhof HCP"}
ESTN = {"raw_pearson_nonzero": "raw SFC", "gsfc_spline": "gSFC"}


def main(out_png="figures/F1_empirical_draft.png", subject="HC001"):
    a = atlas.get_atlas("schaefer200")
    D = G.euclidean(a.centroids_mni)
    vi = np.load("configs/schaefer200_fsaverage5_vertex_index.npz")
    c = mica.load_mica(subject, root="data/mica-mics", with_gd=False)
    dec = pd.read_csv("qc/distance_decay.csv")
    nodes = pd.read_csv("exploration_results/group_nodes.csv")
    fs5 = nds.fetch_surf_fsaverage("fsaverage5")

    def n2v(vals, h):
        idx = vi[h]
        out = np.full(idx.size, np.nan)
        m = idx >= 0
        out[m] = vals[idx[m]]
        return out

    fig = plt.figure(figsize=(7.2, 8.4))
    gs = gridspec.GridSpec(3, 1, height_ratios=[1.0, 0.85, 1.45], hspace=0.42, figure=fig)
    g1 = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=gs[0], wspace=0.45)
    lsc = np.where(c.sc > 0, np.log10(np.where(c.sc > 0, c.sc, 1)), np.nan)
    mats = [(lsc, "SC: log$_{10}$ SIFT2 weight", "viridis", None),
            (c.fc, "FC: Pearson r", "RdBu_r", (-1, 1)),
            (D, "Euclidean distance (mm)", "magma_r", None)]
    for k, (M, ttl, cm, lim) in enumerate(mats):
        ax = fig.add_subplot(g1[k])
        im = ax.imshow(M, cmap=cm, vmin=None if lim is None else lim[0], vmax=None if lim is None else lim[1],
                       interpolation="nearest")
        ax.set_title(ttl, loc="left")
        ax.set_xticks([0, 99.5, 199])
        ax.set_xticklabels(["1", "LH | RH", "200"])
        ax.set_yticks([0, 199])
        ax.set_yticklabels(["1", "200"])
        for s in ax.spines.values():
            s.set_visible(False)
        cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cb.outline.set_visible(False)
        if k == 0:
            _pl(ax, "a")
            ax.set_ylabel(f"node ({subject}, canonical order)")
    g2 = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[1], wspace=0.4)
    for k, (col, yl, ttl) in enumerate([
            ("log10_sc_mean", "log$_{10}$ SC weight\n(relative to subject max)", "SC weight falls with distance"),
            ("fc_mean", "mean FC (Pearson r)", "FC falls with distance")]):
        ax = fig.add_subplot(g2[k])
        for ds in ["mica-mics", "domhof-ebrains"]:
            for s, dd in dec[dec.dataset == ds].groupby("subject"):
                dd = dd[dd.n_pairs >= 20]
                y = dd[col] - dd[col].max() if col == "log10_sc_mean" else dd[col]
                hl = s == subject
                ax.plot(dd.d_mid, y, color=COL[ds], lw=1.6 if hl else 0.6, alpha=1 if hl else 0.45,
                        zorder=3 if hl else 2)
        ax.set_xlabel("Euclidean distance (mm)")
        ax.set_ylabel(yl)
        ax.set_title(ttl, loc="left")
        if k == 0:
            _pl(ax, "b")
            ax.text(0.97, 0.97, "MICA-MICs (n = 10)", color=COL["mica-mics"], ha="right", va="top",
                    transform=ax.transAxes, fontsize=7)
            ax.text(0.97, 0.86, "Domhof HCP (n = 10)", color=COL["domhof-ebrains"], ha="right", va="top",
                    transform=ax.transAxes, fontsize=7)
            ax.text(0.97, 0.75, f"thick line: {subject}", color="0.3", ha="right", va="top", transform=ax.transAxes,
                    fontsize=7)
        else:
            ax.axhline(0, color="0.6", lw=0.5, zorder=1)
        ax.margins(0.04)
    rows = [("mica-mics", "raw_pearson_nonzero"), ("mica-mics", "gsfc_spline"),
            ("domhof-ebrains", "raw_pearson_nonzero"), ("domhof-ebrains", "gsfc_spline")]
    vals = {r: np.tanh(nodes[(nodes.dataset == r[0]) & (nodes.estimator == r[1])].sort_values("node")
                       .group_mean.to_numpy()) for r in rows}
    vmax = float(np.ceil(max(np.nanmax(np.abs(v)) for v in vals.values()) * 20) / 20)
    g3 = gridspec.GridSpecFromSubplotSpec(4, 6, subplot_spec=gs[2], wspace=0.0, hspace=0.0,
                                          width_ratios=[0.55, 1, 1, 1, 1, 0.12])
    views = [("lh", "lateral"), ("lh", "medial"), ("rh", "medial"), ("rh", "lateral")]
    for i, r in enumerate(rows):
        axl = fig.add_subplot(g3[i, 0])
        axl.axis("off")
        axl.text(1.0, 0.5, f"{NAME[r[0]]}\n{ESTN[r[1]]}", ha="right", va="center", fontsize=7,
                 color=COL[r[0]], transform=axl.transAxes)
        if i == 0:
            _pl(axl, "c")
        for j, (h, view) in enumerate(views):
            ax = fig.add_subplot(g3[i, j + 1], projection="3d")
            mesh = fs5.infl_left if h == "lh" else fs5.infl_right
            bg = fs5.sulc_left if h == "lh" else fs5.sulc_right
            plotting.plot_surf_stat_map(mesh, n2v(vals[r], h), hemi="left" if h == "lh" else "right", view=view,
                                        bg_map=bg, cmap="RdBu_r", vmin=-vmax, vmax=vmax, colorbar=False, axes=ax,
                                        figure=fig, engine="matplotlib")
            ax.set_box_aspect(None, zoom=1.7)
            if i == 0:
                ax.set_title(f"{'left' if h == 'lh' else 'right'} {view}", fontsize=7, pad=-2)
    cax = fig.add_subplot(g3[1:3, 5])
    sm = plt.cm.ScalarMappable(cmap="RdBu_r", norm=plt.Normalize(-vmax, vmax))
    cb = fig.colorbar(sm, cax=cax)
    cb.set_label("group mean regional coupling (r)", fontsize=7)
    cb.set_ticks([-vmax, 0, vmax])
    cb.outline.set_visible(False)
    fig.text(0.01, 0.0, "EXPLORATORY: exploration split only (n = 10 per dataset); pipeline check, not a finding. "
                        "Same colour scale for raw SFC and gSFC.", fontsize=6, color="0.35")
    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    fig.savefig(out_png.replace(".png", ".pdf"), bbox_inches="tight")
    plt.close(fig)
    return vmax, {f"{k[0]}|{k[1]}": (float(np.nanmin(v)), float(np.nanmax(v))) for k, v in vals.items()}


if __name__ == "__main__":
    print(main())

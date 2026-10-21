"""QC figures from qc/qc_metrics.csv and qc/distance_decay.csv (EXPLORATORY)."""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

try:
    apply_figure_style()  # noqa: F821
    _pl = panel_letter    # noqa: F821
except NameError:
    def _pl(ax, s, **k):
        ax.text(-0.15, 1.05, s, transform=ax.transAxes, fontweight="bold", fontsize=10)

COL = {"mica-mics": "#1f5fa8", "domhof-ebrains": "#c9711f"}
NAME = {"mica-mics": "MICA-MICs", "domhof-ebrains": "Domhof HCP"}
ALARM = "#7b2d8e"


def decay(out="figures/qc_distance_decay.png"):
    dec = pd.read_csv("qc/distance_decay.csv")
    fig, axs = plt.subplots(2, 3, figsize=(7.2, 4.6), sharex=True)
    for i, ds in enumerate(["mica-mics", "domhof-ebrains"]):
        d = dec[(dec.dataset == ds) & (dec.n_pairs >= 20)]
        for s, dd in d.groupby("subject"):
            hl = s in ("HC026",)
            for j, col in enumerate(["density", "log10_sc_mean", "fc_mean"]):
                axs[i, j].plot(dd.d_mid, dd[col], color=ALARM if hl else COL[ds], lw=1.4 if hl else 0.7,
                               alpha=1 if hl else 0.6)
        axs[i, 0].set_ylabel(f"{NAME[ds]}\nedge density")
        axs[i, 1].set_ylabel("mean log$_{10}$ SC weight")
        axs[i, 2].set_ylabel("mean FC (r)")
        if ds == "mica-mics":
            axs[i, 0].text(0.05, 0.08, "HC026", color=ALARM, transform=axs[i, 0].transAxes, fontsize=7)
    axs[0, 0].set_title("SC edge density by distance", loc="left")
    axs[0, 1].set_title("SC weight on existing edges", loc="left")
    axs[0, 2].set_title("FC by distance", loc="left")
    for ax in axs[1]:
        ax.set_xlabel("Euclidean distance (mm)")
    for ax in axs.flat:
        ax.margins(0.04)
    _pl(axs[0, 0], "a")
    _pl(axs[1, 0], "b")
    fig.text(0.01, -0.02, "EXPLORATORY QC; 25 equal-width distance bins, bins with < 20 pairs omitted; one line per "
                          "subject (n = 10 per dataset).", fontsize=6, color="0.35")
    fig.tight_layout()
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)


def metrics(out="figures/qc_metrics.png"):
    q = pd.read_csv("qc/qc_metrics.csv")
    ex = pd.read_csv("qc/qc_exclusion.csv")
    q = q.merge(ex[["dataset", "subject", "sensitivity_flags"]], on=["dataset", "subject"])
    panels = [("sc_density", "SC edge density", None),
              ("sc_interhemi_density", "interhemispheric SC density", None),
              ("dwi_restricted_rms_rel_prev_mean", "DWI motion: mean relative RMS\n(mm; MICA only)", 1.0),
              ("dwi_outlier_slice_frac", "DWI outlier slice fraction\n(MICA only)", 0.10),
              ("fc_day_similarity", "FC day-1 vs day-2 similarity\n(r; Domhof only)", None),
              ("fc_mean", "mean FC (r)", None)]
    fig, axs = plt.subplots(2, 3, figsize=(7.2, 4.6))
    axs = axs.ravel()
    rng = np.random.default_rng(0)
    for ax, (col, lab, thr) in zip(axs, panels):
        for k, ds in enumerate(["mica-mics", "domhof-ebrains"]):
            d = q[q.dataset == ds]
            y = d[col].to_numpy(float)
            if np.all(np.isnan(y)):
                ax.text(k, np.nan, "")
                continue
            x = k + rng.uniform(-0.12, 0.12, y.size)
            flagged = d["sensitivity_flags"].fillna("").str.len().to_numpy() > 0
            ax.scatter(x[~flagged], y[~flagged], s=10, color=COL[ds], zorder=3)
            ax.scatter(x[flagged], y[flagged], s=16, facecolor="none", edgecolor=ALARM, lw=1.0, zorder=4)
            fl = [(xi, yi, s) for xi, yi, s, f in zip(x, y, d.subject, flagged) if f]
            for n_, (xi, yi, s) in enumerate(sorted(fl, key=lambda t: t[1])):
                ax.annotate(s, (xi, yi), xytext=(8, -6 + 10 * n_), textcoords="offset points", fontsize=6,
                            color=ALARM, va="center")
            ax.hlines(np.nanmedian(y), k - 0.25, k + 0.25, color="0.2", lw=1, zorder=2)
        if thr is not None:
            ax.axhline(thr, color=ALARM, lw=0.6, ls="--")
            ax.text(0.02, 0.98, f"exclusion threshold {thr:g}", transform=ax.transAxes, fontsize=6, color=ALARM,
                    va="top")
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["MICA", "Domhof"])
        ax.set_xlim(-0.6, 1.6)
        ax.set_title(lab, loc="left", fontsize=7)
        ax.margins(y=0.08)
    fig.text(0.01, -0.02, "EXPLORATORY QC; open purple markers = sensitivity flags of qc-rule-v1 (not exclusions); "
                          "bar = median. No subject met an exclusion criterion.", fontsize=6, color="0.35")
    fig.tight_layout()
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    os.makedirs("figures", exist_ok=True)
    decay()
    metrics()

"""Negative-control figure: distribution of rho(group map, S-A axis) over K reps per null vs the observed rho, and
spin/BrainSMASH rejection rates (EXPLORATORY)."""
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
        ax.text(-0.1, 1.05, s, transform=ax.transAxes, fontweight="bold", fontsize=10)

EST = ["raw_pearson_nonzero", "raw_spearman_nonzero", "partial_corr_distance", "gsfc_spline", "vr_r2",
       "vr_dR2_spline"]
ESTL = ["raw Pearson", "raw Spearman", "partial r | D", "gSFC", "VR R²", "VR ΔR²"]
NULLS = [("weightperm", "weight permutation", "#4c72b0"), ("weightperm_strength", "+ strength kept", "#55a868"),
         ("rewire_binary", "binary rewiring", "#8c8c8c"), ("mismatch", "mismatched subject", "#c44e52")]
NAME = {"mica-mics": "MICA-MICs", "domhof-ebrains": "Domhof HCP"}


def main(out="figures/negative_control_rho.png"):
    reps = pd.read_csv("exploration_results/negative_control_reps.csv")
    g = pd.read_csv("exploration_results/group_sa.csv")
    s = pd.read_csv("exploration_results/negative_control_summary.csv")
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 5.4), gridspec_kw=dict(width_ratios=[1.6, 1]), sharex="col")
    for i, ds in enumerate(["mica-mics", "domhof-ebrains"]):
        ax = axs[i, 0]
        for e, est in enumerate(EST):
            for k, (nl, lab, col) in enumerate(NULLS):
                d = reps[(reps.dataset == ds) & (reps.null == nl) & (reps.estimator == est)]["rho"].to_numpy()
                x = e + (k - 1.5) * 0.17
                parts = ax.violinplot(d, [x], widths=0.16, showextrema=False)
                for b in parts["bodies"]:
                    b.set_facecolor(col)
                    b.set_alpha(0.75)
                    b.set_edgecolor("none")
            o = g[(g.dataset == ds) & (g.estimator == est)]["rho"].iloc[0]
            ax.plot([e - 0.42, e + 0.42], [o, o], color="k", lw=1.4, zorder=5)
        ax.axhline(0, color="0.6", lw=0.5)
        ax.set_xticks(range(len(EST)))
        ax.set_xticklabels(ESTL, rotation=30, ha="right")
        ax.set_ylabel(f"{NAME[ds]}\nSpearman ρ(group map, S-A axis)")
        ax.margins(x=0.02)
        ax2 = axs[i, 1]
        for k, (nl, lab, col) in enumerate(NULLS):
            d = s[(s.dataset == ds) & (s.null == nl)].set_index("estimator").loc[EST]
            ax2.plot(np.arange(len(EST)) + (k - 1.5) * 0.15, d["reject_spin_vasa"], "o", color=col, ms=3.5,
                     label=lab)
            ax2.plot(np.arange(len(EST)) + (k - 1.5) * 0.15, d["reject_smash"], "^", color=col, ms=3.5,
                     mfc="none")
        ax2.axhspan(0.025, 0.075, color="0.85", zorder=0)
        ax2.axhline(0.05, color="0.4", lw=0.6)
        ax2.set_ylim(-0.04, 1.04)
        ax2.set_xticks(range(len(EST)))
        ax2.set_xticklabels(ESTL, rotation=30, ha="right")
        ax2.set_ylabel("rejection rate at α = 0.05")
        if i == 0:
            ax.set_title("ρ under geometry-preserving SC nulls vs observed (black bar)", loc="left")
            ax2.set_title("Map-level false-positive rate", loc="left")
            ax2.legend(frameon=False, fontsize=6, loc="center left", bbox_to_anchor=(0.0, 0.55))
            ax2.text(0.42, 0.30, "filled circle: spin (Váša)\nopen triangle: BrainSMASH\ngrey band: 0.025–0.075",
                     transform=ax2.transAxes, ha="left", va="center", fontsize=6)
    _pl(axs[0, 0], "a")
    _pl(axs[0, 1], "b")
    dg = pd.read_csv("exploration_results/null_sc_diagnostics.csv")
    mv = dg[dg.null == "rewire_binary"].groupby("dataset").frac_binary_moved.agg(["mean", "max"])
    K = int(s["K"].iloc[0])
    fig.text(0.01, -0.045, f"EXPLORATORY: n = 10 subjects per dataset, K = {K} reps per null; real FC paired with null SC;\n"
                          f"binary rewiring moved {100 * mv.loc['mica-mics', 'mean']:.1f}% (MICA) and "
                          f"{100 * mv.loc['domhof-ebrains', 'mean']:.1f}% (Domhof) of edges on average "
                          f"(max {100 * mv['max'].max():.1f}%), i.e. near-degenerate at this density.", fontsize=6,
             color="0.35")
    fig.tight_layout()
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()

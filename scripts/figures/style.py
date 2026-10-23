"""Shared figure style for manuscript figures (standalone; no notebook helpers required).

Rules implemented (see manuscript/figures/README.md):
  * three-step font ladder (8 / 7 / 6 pt), sentence-case left-aligned titles, bold lower-case panel letters;
  * colour-blind-safe palette (Okabe-Ito) threaded by entity: dataset colours and estimator colours are fixed here
    and must not be redefined in individual scripts;
  * diverging maps always centred at the semantic zero with symmetric limits shared by raw and adjusted maps;
  * every figure saved as PDF (vector) and PNG at 300 dpi;
  * EXPLORATORY renders carry a large diagonal watermark and are written only to manuscript/figures_exploratory/.
"""
from __future__ import annotations

import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SIZES = (8, 7, 6)          # base (titles, axis labels), annotation/legend, ticks
OKABE = {"blue": "#0072B2", "orange": "#E69F00", "sky": "#56B4E9", "green": "#009E73", "yellow": "#F0E442",
         "vermillion": "#D55E00", "purple": "#CC79A7", "black": "#000000", "grey": "#7F7F7F"}
DATASET_COL = {"mica-mics": OKABE["blue"], "domhof-ebrains": OKABE["orange"]}
DATASET_NAME = {"mica-mics": "MICA-MICs", "domhof-ebrains": "HCP (Domhof release)"}
EST_COL = {"raw": OKABE["grey"], "primary": OKABE["purple"]}
NULL_COL = {"spin": OKABE["sky"], "smash": OKABE["green"], "weightperm": OKABE["vermillion"],
            "weightperm_strength": OKABE["yellow"], "mismatch": OKABE["black"]}
DIVERGING = "RdBu_r"       # blue-white-red is CVD-distinguishable (no red/green opposition)
WATERMARK = "EXPLORATORY — NOT RESULTS"


def apply_style():
    b, m, s = SIZES
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": b, "axes.titlesize": b, "axes.labelsize": b,
        "axes.titlelocation": "left", "axes.titleweight": "normal", "legend.fontsize": m,
        "xtick.labelsize": s, "ytick.labelsize": s, "axes.spines.top": False, "axes.spines.right": False,
        "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "lines.linewidth": 1.0,
        "legend.frameon": False, "savefig.dpi": 300, "pdf.fonttype": 42, "ps.fonttype": 42,
        "figure.dpi": 100, "axes.unicode_minus": True,
    })


def panel_letter(ax, letter, dx=-0.12, dy=1.06):
    ax.text(dx, dy, letter, transform=ax.transAxes, fontsize=SIZES[0] + 2, fontweight="bold", va="bottom",
            ha="left")


def watermark(fig, text=WATERMARK):
    """Diagonal watermark sized to the figure diagonal; excluded from the tight bounding box."""
    import math
    w, h = fig.get_size_inches()
    ang = math.degrees(math.atan2(h, w))
    fs = min(44.0, 3.4 * math.hypot(w, h))
    t = fig.text(0.5, 0.5, text, fontsize=fs, color=(0.85, 0.1, 0.1, 0.22), rotation=ang, ha="center",
                 va="center", fontweight="bold", zorder=1000, transform=fig.transFigure)
    t.set_in_layout(False)
    fig.text(0.0, 1.0, text + " — exploration split only (n = 10 per dataset); pipeline check, not a finding",
             fontsize=SIZES[1], color=(0.7, 0.1, 0.1), ha="left", va="bottom", transform=fig.transFigure)


def out_dir_for(label: str, manuscript_dir: str | Path) -> Path:
    """EXPLORATORY figures go to figures_exploratory/; CONFIRMATORY to figures/.  Anything else is refused."""
    md = Path(manuscript_dir)
    if label == "EXPLORATORY":
        d = md / "figures_exploratory"
    elif label == "CONFIRMATORY":
        d = md / "figures"
    else:
        raise ValueError(f"unknown results label {label!r}; refusing to write figures")
    d.mkdir(parents=True, exist_ok=True)
    return d


def save(fig, out_dir: Path, stem: str, label: str):
    if label == "EXPLORATORY":
        if Path(out_dir).name != "figures_exploratory":
            raise RuntimeError("EXPLORATORY figures may only be written to manuscript/figures_exploratory/")
        stem = "EXPLORATORY_" + stem
        watermark(fig)
    paths = []
    for ext in ("pdf", "png"):
        p = Path(out_dir) / f"{stem}.{ext}"
        fig.savefig(p, dpi=300, bbox_inches="tight")
        paths.append(str(p))
    plt.close(fig)
    return paths


def overlap_report(fig):
    """Text-vs-text bounding-box overlaps (render-then-verify check); returns list of string pairs."""
    import matplotlib as mpl
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    texts = [(t, t.get_window_extent(r)) for t in fig.findobj(mpl.text.Text)
             if t.get_text().strip() and t.get_visible() and WATERMARK not in t.get_text()]
    bad = []
    for i, (a, ba) in enumerate(texts):
        for b, bb in texts[i + 1:]:
            if ba.overlaps(bb):
                bad.append((a.get_text()[:30], b.get_text()[:30]))
    return bad


def os_env_threads(n=1):
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ.setdefault(k, str(n))

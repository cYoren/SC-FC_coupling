# figures/ — CONFIRMATORY figures only

Written by `scripts/figures/make_all.py` when the results label is CONFIRMATORY (F1, F3, F5) and copied from the
benchmark track via `--f2/--f4` (F2, F4). Exploration renders go to `../figures_exploratory/` with a watermark and
are never referenced by main.tex. Style: `scripts/figures/style.py` (Okabe-Ito palette threaded by dataset and
estimator; one symmetric diverging scale centred at 0 shared by raw and adjusted maps; PDF + 300-dpi PNG).

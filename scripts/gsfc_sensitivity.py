"""gSFC sensitivity to spline df and the SC zero rule (SYNTHETIC; parametric p only; small replicate count).

Cells (benchmark registry, v1 base parameters, Schaefer-200 geometry): S2 G1, S2 G2, S10 G1 S-A-aligned hubs
(g = 0), S11 G1 corruption (g = 0): type-I;  S4 G1 g = 0.5: power.
Usage: python scripts/gsfc_sensitivity.py OUT_DIR [--reps 60] [--workers 6]
"""
import argparse
import zlib
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
import pandas as pd
from scipy import stats

from scfc import benchmark as B
from scfc import estimators as E

CELLS = ["S2_G1_g0.00", "S2_G2_g0.00", "S10_G1_hubs_sa_g0.00", "S11_G1_corrupt_g0.00", "S4_G1_g0.50"]
DFS = (2, 3, 5, 8)
ZEROS = ("mask", "log1p", "pseudocount")


def one(args):
    cid, rep = args
    cfg = B.load_config(os.path.join(os.path.dirname(__file__), "..", "configs", "benchmark_v1.yaml"))
    cfg["geometry"]["path"] = os.path.join(os.path.dirname(__file__), "..", "configs", "schaefer200_geometry.npz")
    cell = {c.id: c for c in B.build_cells(cfg)}[cid]
    geom = B.get_geometry(cfg, cell.n_nodes)
    rng = np.random.default_rng([cfg["master_seed"], 777, zlib.crc32(cid.encode()), rep])
    sc, fc, _, _ = B.simulate_cell(cfg, cell, rng, geom)
    ctx = E.SCContext(sc, geom.D, geom.hemi_pair)
    rows = []
    for z in ZEROS:
        for df in DFS:
            r = E.gsfc_spline(sc, fc, geom.D, geom.hemi_pair, df=df, zero=z, ctx=ctx)
            ok = np.isfinite(r.values)
            rows += [dict(cell=cid, rep=rep, zero=z, df=df, metric="node_reject", value=np.mean(r.pvalues[ok] <= 0.05)),
                     dict(cell=cid, rep=rep, zero=z, df=df, metric="mean_est", value=np.mean(r.values[ok])),
                     dict(cell=cid, rep=rep, zero=z, df=df, metric="map_sa_rho",
                          value=stats.spearmanr(r.values[ok], geom.sa_axis[ok])[0])]
        g = E.g_gsfc_spline(sc, fc, geom.D, geom.hemi_pair, zero=z, ctx=ctx)
        rows.append(dict(cell=cid, rep=rep, zero=z, df=5, metric="global_reject", value=float(g.pvalue <= 0.05)))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--reps", type=int, default=60)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    import multiprocessing as mp
    with mp.get_context("fork").Pool(a.workers) as pool:
        rows = [r for rr in pool.imap_unordered(one, [(c, k) for c in CELLS for k in range(a.reps)]) for r in rr]
    df = pd.DataFrame(rows)
    s = df.groupby(["cell", "zero", "df", "metric"])["value"].agg(["mean", "std", "count"]).reset_index()
    s["mc_se"] = s["std"] / np.sqrt(s["count"])
    s.to_csv(os.path.join(a.out, "gsfc_sensitivity_summary.csv"), index=False)
    print(s[s.metric == "node_reject"].pivot_table(index=["zero", "df"], columns="cell", values="mean").round(3))


if __name__ == "__main__":
    main()

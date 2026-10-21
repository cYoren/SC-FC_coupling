"""Validate the degree- and length-preserving rewiring null on the pilot failure cases (SYNTHETIC DATA ONLY).

Pilot failures (benchmark_summary.md): (i) whole-matrix Pearson under rewiring anti-conservative (0.81 in S2,
8 bins); (ii) global partial correlation | linear D under rewiring: 0 rejections at g <= 0.5.

Design: pilot generator (G1 defaults: EDR SC, OU FC, no hemisphere structure), Schaefer-200 volumetric
centroids.  Cells: S2 (g = 0, type-I) and S4 (g = 0.5, power).  For each replicate the SC/FC pair is drawn
once (common random numbers) and every rewiring configuration is applied to the same pair with its own null
stream.  Configurations:
  pilot8      random proposal, 8 bins, open-ended end bins, weights travel, 200 attempts/edge  (pilot replica)
  T{nb}       targeted MH proposal, closed bins, weights travel,      nb in {8,16,32,64}
  R{nb}       targeted MH proposal, closed bins, weights length_rank, nb in {8,16,32,64}
  nnt10       netneurotools.match_length_degree_distribution (nbins=10, nswap=20N)  [reduced replicates]
Two-sided permutation p-values are reported under both conventions: equal-tail ('reject', default in scfc)
and |null| >= |obs| ('reject_abs', pilot convention).
Usage: python scripts/validate_rewiring.py OUT_DIR [--reps 80] [--nnull 39] [--workers 11] [--nnt_reps 20]
"""
import argparse
import os
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
import pandas as pd

from scfc import estimators as E
from scfc import nulls as Nl
from scfc import simulate as S

SEED = 20261021
GEOM_NPZ = os.path.join(os.path.dirname(__file__), "..", "configs", "schaefer200_geometry.npz")
CELLS = {"S2_g0.00": 0.0, "S4_g0.50": 0.5}
CONFIGS = {"pilot8": dict(proposal="random", n_bins=8, clip_range=False, weight_mode="travel", attempts_per_edge=200)}
for nb in (8, 16, 32, 64):
    CONFIGS[f"T{nb}"] = dict(proposal="targeted", n_bins=nb, clip_range=True, weight_mode="travel", attempts_per_edge=100)
for nb in (8, 16, 32, 64):
    CONFIGS[f"R{nb}"] = dict(proposal="targeted", n_bins=nb, clip_range=True, weight_mode="length_rank",
                             attempts_per_edge=100)
CONFIGS["nnt10"] = dict(netneurotools=True, n_bins=10)
GLOB = ["g_raw_pearson_nonzero", "g_partial_corr_distance", "g_gsfc_spline"]
REG = ["raw_pearson_nonzero", "partial_corr_distance", "gsfc_spline"]


def geometry():
    z = np.load(GEOM_NPZ)
    return S.geometry_from_arrays(z["centroids"], z["hemi"].astype(str), z["sa_axis"], z["sphere"], name="schaefer200")


def _edge_stats(sc, fc, D):
    iu = np.triu_indices(sc.shape[0], 1)
    m = sc[iu] > 0
    s, d = np.log10(sc[iu][m]), D[iu][m]
    return np.corrcoef(s, d)[0, 1], d.mean()


def one(args):
    cell, rep, nnull, nnt_reps = args
    geom = geometry()
    ci = list(CELLS).index(cell)
    rng = np.random.default_rng([SEED, ci, rep])
    r = S.G1().generate(geom, rng, CELLS[cell])
    sc, fc, D = r.sc, r.fc, geom.D
    obs_g = {n: E.GLOBAL[n](sc, fc, D) for n in GLOB}
    obs_r = {n: E.REGIONAL[n](sc, fc, D).values for n in REG}
    rsd_obs, _ = _edge_stats(sc, fc, D)
    rows = []

    def R(cfg, metric, value):
        rows.append(dict(cell=cell, rep=rep, config=cfg, metric=metric, value=float(value)))

    for k, (cname, c) in enumerate(CONFIGS.items()):
        if c.get("netneurotools") and rep >= nnt_reps:
            continue
        nrng = np.random.default_rng([SEED, ci, rep, k + 1])
        ng = {n: [] for n in GLOB}
        nr = {n: [] for n in REG}
        diag = []
        t0 = time.perf_counter()
        for _ in range(nnull):
            if c.get("netneurotools"):
                W, _ = Nl.rewire_netneurotools(sc, D, nrng, n_bins=c["n_bins"])
                v = Nl.validate_rewire(sc, W, D)
                mv, ks, acc = v["frac_moved"], v["ks_length"], np.nan
            else:
                rr = Nl.rewire_degree_length(sc, D, nrng, **{kk: vv for kk, vv in c.items()})
                W, mv, ks, acc = rr.sc, rr.frac_moved, rr.ks_length, rr.accept_rate
            for n in GLOB:
                ng[n].append(E.GLOBAL[n](W, fc, D))
            for n in REG:
                nr[n].append(E.REGIONAL[n](W, fc, D).values)
            rsd, _ = _edge_stats(W, fc, D)
            diag.append((mv, ks, acc, rsd))
        diag = np.array(diag)
        R(cname, "t_per_null", (time.perf_counter() - t0) / nnull)
        R(cname, "frac_moved", diag[:, 0].mean())
        R(cname, "ks_length", diag[:, 1].mean())
        R(cname, "accept_rate", np.nanmean(diag[:, 2]) if np.isfinite(diag[:, 2]).any() else np.nan)
        R(cname, "r_logw_D_obs", rsd_obs)
        R(cname, "r_logw_D_null", diag[:, 3].mean())
        for n in GLOB:
            vals = np.array([x.value for x in ng[n]])
            p = Nl.perm_pvalue(np.array(obs_g[n].value), vals, "two")
            R(cname, f"{n}:reject", float(p) <= 0.05)
            R(cname, f"{n}:reject_abs", float(Nl.perm_pvalue(np.array(obs_g[n].value), vals, "two_abs")) <= 0.05)
            R(cname, f"{n}:obs", obs_g[n].value)
            R(cname, f"{n}:null_mean", vals.mean())
            R(cname, f"{n}:null_sd", vals.std())
            R(cname, f"{n}:z_obs", (obs_g[n].value - vals.mean()) / vals.std())
            if n == "g_partial_corr_distance":
                R(cname, f"{n}:obs_parametric_reject", obs_g[n].pvalue <= 0.05)
                for comp in ("r_sf", "r_sd", "r_fd"):
                    R(cname, f"{n}:{comp}_obs", obs_g[n].meta[comp])
                    R(cname, f"{n}:{comp}_null", np.mean([x.meta[comp] for x in ng[n]]))
        for n in REG:
            ok = np.isfinite(obs_r[n])
            for conv, lab in (("two", "node_reject"), ("two_abs", "node_reject_abs")):
                p = Nl.perm_pvalue(obs_r[n], np.array(nr[n]), conv)
                R(cname, f"{n}:{lab}", np.mean(p[ok] <= 0.05))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--reps", type=int, default=80)
    ap.add_argument("--nnull", type=int, default=39)
    ap.add_argument("--workers", type=int, default=11)
    ap.add_argument("--nnt_reps", type=int, default=20)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    tasks = [(c, r, a.nnull, a.nnt_reps) for r in range(a.reps) for c in CELLS]
    import multiprocessing as mp
    rows = []
    t0 = time.time()
    with mp.get_context("fork").Pool(a.workers) as pool:
        for i, rr in enumerate(pool.imap_unordered(one, tasks)):
            rows.extend(rr)
            if (i + 1) % 20 == 0:
                print(f"[{time.time() - t0:6.0f}s] {i + 1}/{len(tasks)}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(a.out, "rewiring_validation_tidy.csv.gz"), index=False)
    s = df.groupby(["cell", "config", "metric"])["value"].agg(["mean", "std", "count"]).reset_index()
    s["mc_se"] = s["std"] / np.sqrt(s["count"])
    s.to_csv(os.path.join(a.out, "rewiring_validation_summary.csv"), index=False)
    print("done", time.time() - t0)


if __name__ == "__main__":
    main()

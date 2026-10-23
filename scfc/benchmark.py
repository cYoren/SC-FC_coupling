"""scfc.benchmark — scenario registry, estimator × inference grid, tidy output, certification.

Usage:  ``python -m scfc.benchmark configs/benchmark_v1.yaml [--reps R] [--only S2,S4] [--workers W]``

Tidy output columns: scenario, generator, cell, estimator, inference, n_nodes, density, g, rep, metric, value.
(``cell`` is added because several cells of one scenario share n_nodes/density/g, e.g. S5 σ_deg levels.)
``g`` is NaN for regional-map cells (S4 map_sa / map_random), whose g varies by node.

Seeds: replicate r of cell c uses ``np.random.default_rng([master_seed, crc32(c), r])``; spatial surrogates of the
S-A axis use ``[master_seed, crc32('spatial'), n_nodes]``.  Results are therefore independent of execution order,
worker count and registry ordering.  Resumable: one shard per (cell, block of reps); existing shards are skipped.

Inference labels
  parametric     the estimator's own p-value (t / F)
  edge_shuffle   FC values permuted among SC>0 edges and among SC=0 pairs (repository null), estimator recomputed
                 (two-sided permutation p-values are equal-tailed, nulls.perm_pvalue; P >= 39 needed at α = 0.05)
  rewire         SC rewired (degree- and length-preserving, nulls.rewire_degree_length), estimator recomputed
  sign_rule      CV estimators only: 'reject' iff ΔR²_cv > 0 (not a test; reported for completeness)
  spin / smash / naive   map-level Spearman test of the regional map against the S-A axis (or a GRF in S9)

Certification rule (pre-specified; parameters in the YAML ``certification`` block)
  An (estimator, inference) pair is ADMISSIBLE iff, in EVERY null cell (g = 0 by construction, all generators):
    (a) node-level type-I (mean over valid nodes of p < α) lies in [lo, hi];
    (b) map-level type-I lies in [lo, hi] for every metric in ``map_metrics`` (default):
        map_fwer_any — family-wise rejection of the node map for this inference: any node significant after
        BH at q = α (parametric p; under the complete null BH controls FWER) or the max-T permutation test
        (Westfall–Young, node statistics standardised by their null mean/SD) for edge_shuffle / rewire;
        map_sa_reject_spin and map_sa_reject_smash (shared by all inferences of the estimator).
        (Optional metric map_bh_any for permutation inference is 'not evaluable' when the minimum attainable
        p exceeds α/N, and then makes the pair inadmissible.)
    (c) the g = 0 map is uncorrelated with the S-A axis: |mean ρ(map, SA)| + z·MC-SE <= sa_margin.
  Point estimates are compared with the interval; Monte-Carlo SEs are reported alongside.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import time
import zlib
from dataclasses import asdict, dataclass, field, replace

import numpy as np
import pandas as pd
import yaml
from scipy import stats

from . import estimators as E
from . import nulls
from . import simulate as S

TIDY_COLUMNS = ["scenario", "generator", "cell", "estimator", "inference", "n_nodes", "density", "g", "rep",
                "metric", "value"]

DEFAULT_CONFIG = {
    "master_seed": 20261020,
    "alpha": 0.05,
    "reps": 200,
    "rep_block": 10,
    "workers": 11,
    "output_dir": "benchmark_out",
    "geometry": {"source": "synthetic", "path": None},
    "generators": ["G1", "G2"],
    "base_params": {
        "G1": {"interhemi_logit": -2.0, "interhemi_input": 0.5},
        "G2": {"interhemi_logit": -2.0, "interhemi_input": 0.5},
        "G3": {},
    },
    "g_levels": {"weak": 0.25, "moderate": 0.5, "strong": 0.85},
    "scenarios": ["S1", "S2", "S3", "S4", "S5", "S6", "S7", "S8", "S9", "S10", "S11"],
    "estimators": list(E.REGIONAL),
    "global_estimators": list(E.GLOBAL),
    "estimator_kwargs": {},
    "inference": {
        "parametric": True,
        "edge_shuffle": {"n_perm": 99},
        "rewire": {"n_null": 99, "n_bins": 32, "attempts_per_edge": 100, "weight_mode": "length_rank",
                   "clip_range": True, "proposal": "targeted", "stratify_hemi": True},
        "spatial": {"n_spin": 999, "n_smash": 999, "n_smash_grf": 199, "spin_method": "vasa", "grf_ell": 30.0},
    },
    "inference_skip": {"edge_shuffle": [], "rewire": []},
    "corruption": {"fp_rate": 0.02, "fp_lambda": 15.0, "fn_max": 0.3, "fn_power": 1.0, "fc_fwhm_mm": 10.0},
    "certification": {"lo": 0.025, "hi": 0.075, "z": 1.96, "sa_margin": 0.10,
                      "map_metrics": ["map_fwer_any", "map_sa_reject_spin", "map_sa_reject_smash"]},
}


def deep_update(base, upd):
    out = copy.deepcopy(base)
    for k, v in (upd or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_update(out[k], v)
        else:
            out[k] = v
    return out


def load_config(path=None, **overrides):
    cfg = copy.deepcopy(DEFAULT_CONFIG)
    if path is not None:
        with open(path) as fh:
            cfg = deep_update(cfg, yaml.safe_load(fh) or {})
    return deep_update(cfg, overrides)


# ============================================================================ scenario registry
@dataclass
class Cell:
    id: str
    scenario: str
    generator: str
    g: float | str = 0.0               # float, 'map:sa' or 'map:random'
    params: dict = field(default_factory=dict)
    n_nodes: int = 200
    mismatch: str | None = None        # None | 'independent' | 'shared_hubs'
    corrupt: bool = False
    grf_target: bool = False           # S9: add independent smooth random target maps

    @property
    def is_null(self):
        return (not isinstance(self.g, str)) and float(self.g) == 0.0 and self.mismatch is None

    @property
    def is_null_amended(self):
        """Amendment 1: S8 (mismatched-subject SC, null with respect to the paired SC) counts as a null cell."""
        return self.is_null or (self.mismatch is not None)

    @property
    def g_numeric(self):
        return np.nan if isinstance(self.g, str) else float(self.g)


def build_cells(cfg):
    """Expand the registry for the configured generators.  Null cells: g = 0 and no mismatch.
    S8 (mismatch) is a null *with respect to the paired SC* and is flagged separately (``mismatch``)."""
    gl = cfg["g_levels"]
    gm = gl["moderate"]
    cells = []

    def add(scen, gen, tag, **kw):
        cells.append(Cell(id=f"{scen}_{gen}_{tag}", scenario=scen, generator=gen, **kw))

    for gen in cfg["generators"]:
        if gen == "G3":
            # G3 needs empirical SC/FC; in synthetic runs it uses a G1 draw as stand-in (see analyse_rep)
            for g in (0.0, gm):
                add("S2" if g == 0 else "S4", gen, f"standin_g{g:.2f}", g=g)
            continue
        two = (0.0, gm)
        sc_geo_only = {"sigma_w": 0.25}
        if gen == "G1":
            add("S1", gen, "geometry_only", params={**sc_geo_only, "fc": "static"})
        else:
            add("S1", gen, "geometry_only", params={**sc_geo_only, "fc": "communicability"})
        add("S2", gen, "g0.00", g=0.0)
        for g in two:
            add("S3", gen, f"topology_only_g{g:.2f}", g=g,
                params={"distance_rule": False} if gen == "G1" else {"eta": 0.0})
        for lvl, g in gl.items():
            add("S4", gen, f"g{g:.2f}", g=g)
        add("S4", gen, "map_sa", g="map:sa")
        add("S4", gen, "map_random", g="map:random")
        for sd in (0.5, 1.0, 1.5):
            for g in two:
                add("S5", gen, f"deg{sd:.1f}_g{g:.2f}", g=g, params={"sigma_deg": sd, "hubs": "iid"})
        for dens in cfg.get("s6_densities", (0.05, 0.10, 0.25, 0.35, 0.50)):
            for g in two:
                add("S6", gen, f"dens{dens:.2f}_g{g:.2f}", g=g, params={"density": dens})
        for n in (100, 400):
            for g in two:
                add("S7", gen, f"N{n}_g{g:.2f}", g=g, n_nodes=n)
        add("S8", gen, "mismatch", g=gm, mismatch="independent")
        add("S8", gen, "mismatch_sharedhubs", g=gm, mismatch="shared_hubs", params={"sigma_deg": 1.0})
        add("S9", gen, "grf_targets_g0.00", g=0.0, grf_target=True)
        for hubs in ("sa", "spatial"):
            for g in two:
                add("S10", gen, f"hubs_{hubs}_g{g:.2f}", g=g, params={"sigma_deg": 1.0, "hubs": hubs})
        for g in two:
            add("S11", gen, f"corrupt_g{g:.2f}", g=g, corrupt=True)
    keep = set(cfg["scenarios"])
    return [c for c in cells if c.scenario in keep]


# ============================================================================ geometry & spatial surrogates
_GEOM: dict = {}
_SPATIAL: dict = {}


def get_geometry(cfg, n):
    key = (cfg["geometry"]["source"], cfg["geometry"].get("path"), n)
    if key in _GEOM:
        return _GEOM[key]
    src = cfg["geometry"]["source"]
    geom = None
    if src == "npz" and cfg["geometry"].get("path"):
        z = np.load(cfg["geometry"]["path"], allow_pickle=False)
        if int(z["centroids"].shape[0]) == n:
            geom = S.geometry_from_arrays(z["centroids"], z["hemi"].astype(str), sa_axis=z["sa_axis"],
                                          sphere=z["sphere"] if "sphere" in z else None,
                                          labels=[str(x) for x in z["labels"]] if "labels" in z else None,
                                          name=f"npz{n}")
    elif src == "real":                         # v1: real Schaefer-n centroids + Sydnor S-A axis (scfc.calibrate_v1)
        from . import calibrate_v1 as _cal
        geom = _cal.real_geometry(n, cfg["geometry"]["path"], cfg["geometry"]["sa_axis_csv"])
    elif src == "atlas" and n == 200:
        from . import atlas as _atlas  # DATA track
        at = _atlas.get_atlas("schaefer200")
        sphere = None
        if cfg["geometry"].get("path"):        # sphere coordinates for the spin test (atlas has none)
            z = np.load(cfg["geometry"]["path"], allow_pickle=False)
            if [str(x) for x in z["labels"]] != list(at.labels):
                raise ValueError("sphere npz label order differs from scfc.atlas canonical order")
            sphere = z["sphere"]
            sa = z["sa_axis"]
        geom = S.geometry_from_atlas(at, sa_axis=sa if sphere is not None else None, sphere=sphere)
    if geom is None:                               # S7 node-count cells and the synthetic default
        geom = S.make_synthetic_geometry(n)
    _GEOM[key] = geom
    return geom


def spatial_surrogates(cfg, geom):
    key = (geom.name, geom.n)
    if key in _SPATIAL:
        return _SPATIAL[key]
    sp = cfg["inference"]["spatial"]
    rng = np.random.default_rng([cfg["master_seed"], zlib.crc32(b"spatial"), geom.n])
    out = {"smash": nulls.brainsmash_surrogates(geom.sa_axis, geom.D, sp["n_smash"], rng)}
    out["spin"] = (nulls.spin_permutations(geom.sphere, geom.hemi, sp["n_spin"], rng, sp["spin_method"])
                   if geom.sphere is not None else None)
    _SPATIAL[key] = out
    return out


# ============================================================================ one replicate
def _gen_params(cfg, cell):
    cls = S.GENERATORS[cell.generator].Params
    base = cfg["base_params"].get(cell.generator, {})
    p = {**base, **cell.params}
    if base.get("w_model") == "empirical":        # v1 calibrated generators (declared adaptations)
        if cell.scenario == "S1":
            p["sigma_str"] = 0.0                  # 'geometry only' SC: no node fitness
        elif "sigma_deg" in cell.params and cfg.get("strength_follows_sigma_deg", True):
            p["sigma_str"] = float(base.get("sigma_str", 0.0)) * float(cell.params["sigma_deg"])
    for k in ("w_knots_d", "w_knots_intra", "w_knots_inter", "w_resid_q"):
        if k in p and isinstance(p[k], list):
            p[k] = tuple(p[k])
    valid = set(cls.__dataclass_fields__)
    return cls(**{k: v for k, v in p.items() if k in valid})


def simulate_cell(cfg, cell, rng, geom):
    gen = S.GENERATORS[cell.generator](_gen_params(cfg, cell))
    if isinstance(cell.g, str):
        kind = cell.g.split(":")[1]
        g = S.g_map(geom, kind, rng=np.random.default_rng([cfg["master_seed"], zlib.crc32(b"gmap"), geom.n]))
    else:
        g = float(cell.g)
    meta = {}
    if cell.generator == "G3":
        stand = S.G1(_gen_params(cfg, replace(cell, generator="G1", params={}))).generate(geom, rng, 0.0)
        res = gen.generate(geom, rng, g, sc_emp=stand.sc, fc_emp=stand.fc)
        meta.update(res.meta.get("rewire", {}))
    else:
        res = gen.generate(geom, rng, g)
    sc, fc = res.sc, res.fc
    if cell.mismatch is not None:            # SC of an independent synthetic subject with the same geometry
        if cell.generator == "G1":
            lt = res.meta.get("logtheta") if cell.mismatch == "shared_hubs" else None
            sc, _ = S.g1_sc(geom, gen.params, rng, logtheta=lt)
        else:
            sc = S.g2_sc(geom, gen.params, rng)
    if cell.corrupt:
        c = cfg["corruption"]
        sc, info = S.corrupt_sc(sc, geom.D, rng, c["fp_rate"], c["fp_lambda"], c["fn_max"], c["fn_power"])
        if c["fc_fwhm_mm"] > 0:
            fc = S.smooth_fc(fc, geom.D, c["fc_fwhm_mm"])
        meta.update(info)
    return sc, fc, res, meta


def _bh_any(p, alpha):
    p = p[np.isfinite(p)]
    if p.size == 0:
        return np.nan
    ps = np.sort(p)
    return float(np.any(ps <= alpha * np.arange(1, p.size + 1) / p.size))


def _maxT_p(obs, null, sided):
    """Map-level max-T permutation p (Westfall & Young 1993): node statistics are standardised by their null
    mean/SD; the map statistic is the maximum over valid nodes (|z| two-sided, z one-sided)."""
    ok = np.isfinite(obs) & np.all(np.isfinite(null), 0)
    if ok.sum() == 0:
        return np.nan
    # v1 fix (2026-10-21): standardise over the full permutation set {observed} ∪ nulls.  Standardising by the
    # null draws only (v0.2) shrinks each null's own extreme values but not the observed one; under exact
    # exchangeability (200 nodes, P = 99) that gave FWER 0.127 instead of 0.05 (tests/test_v1_extensions.py).
    allv = np.vstack([obs[None, ok], null[:, ok]])
    mu, sd = allv.mean(0), allv.std(0)
    sd = np.where(sd > 0, sd, np.inf)
    zo, zn = (obs[ok] - mu) / sd, (null[:, ok] - mu) / sd
    if sided == "two":
        zo, zn = np.abs(zo), np.abs(zn)
    return float((1 + np.sum(zn.max(1) >= zo.max())) / (null.shape[0] + 1))


def _evaluate(names, registry, sc, fc, geom, kw_all, ctx):
    out = {}
    for n in names:
        out[n] = registry[n](sc, fc, geom.D, geom.hemi_pair, ctx=ctx, **kw_all.get(n, {}))
    return out


def analyse_rep(cfg, cell, rep):
    t0 = time.perf_counter()
    rng = np.random.default_rng([cfg["master_seed"], zlib.crc32(cell.id.encode()), rep])
    geom = get_geometry(cfg, cell.n_nodes)
    sc, fc, res, simmeta = simulate_cell(cfg, cell, rng, geom)
    t_gen = time.perf_counter() - t0
    alpha = cfg["alpha"]
    inf = cfg["inference"]
    kw = cfg.get("estimator_kwargs", {})
    reg_names, glob_names = cfg["estimators"], cfg["global_estimators"]
    ctx = E.SCContext(sc, geom.D, geom.hemi_pair)
    obs = _evaluate(reg_names, E.REGIONAL, sc, fc, geom, kw, ctx)
    gobs = _evaluate(glob_names, E.GLOBAL, sc, fc, geom, kw, ctx)
    iu = np.triu_indices(geom.n, 1)
    density = float(np.mean(sc[iu] > 0))
    deg = (sc > 0).sum(1)
    rows = []
    # decision rule everywhere: reject iff p <= alpha (exact for permutation p-values (1+c)/(P+1))

    def R(est, infn, metric, val):
        rows.append((cell.scenario, cell.generator, cell.id, est, infn, geom.n, density, cell.g_numeric, rep,
                     metric, float(val)))

    pvals = {n: {} for n in reg_names}
    maxT = {n: {} for n in reg_names}
    gp = {n: {} for n in glob_names}
    if inf.get("parametric", True):
        for n in reg_names:
            if obs[n].pvalues is not None:
                pvals[n]["parametric"] = obs[n].pvalues
        for n in glob_names:
            if gobs[n].pvalue is not None:
                gp[n]["parametric"] = gobs[n].pvalue

    def null_loop(label, P, make):
        skip = set(cfg.get("inference_skip", {}).get(label, []))
        skip |= set(cfg.get("inference_skip_by_scenario", {}).get(cell.scenario, {}).get(label, []))
        rn = [n for n in reg_names if n not in skip]
        gn = [n for n in glob_names if n not in skip]
        nr = {n: [] for n in rn}
        ng = {n: [] for n in gn}
        extra = []
        for _ in range(P):
            sc_n, fc_n, c_n, info = make()
            o = _evaluate(rn, E.REGIONAL, sc_n, fc_n, geom, kw, c_n)
            go = _evaluate(gn, E.GLOBAL, sc_n, fc_n, geom, kw, c_n)
            for n in rn:
                nr[n].append(o[n].values)
            for n in gn:
                ng[n].append(go[n].value)
            extra.append(info)
        for n in rn:
            nullarr = np.array(nr[n])
            pvals[n][label] = nulls.perm_pvalue(obs[n].values, nullarr, E.REGIONAL[n].sided)
            maxT[n][label] = _maxT_p(obs[n].values, nullarr, E.REGIONAL[n].sided)
        for n in gn:
            gp[n][label] = float(nulls.perm_pvalue(np.array(gobs[n].value), np.array(ng[n]), E.GLOBAL[n].sided))
        return extra

    timings = {}
    def _runs(label):                            # v1: optional restriction of a null to listed scenarios
        lst = cfg.get("null_scenarios", {}).get(label)
        return bool(inf.get(label)) and (lst is None or cell.scenario in lst)

    if _runs("edge_shuffle"):
        t1 = time.perf_counter()
        null_loop("edge_shuffle", inf["edge_shuffle"]["n_perm"],
                  lambda: (sc, nulls.edge_shuffle_fc(fc, sc, rng), ctx, None))
        timings["t_edge_shuffle"] = time.perf_counter() - t1
    if _runs("rewire"):
        rw = inf["rewire"]
        t1 = time.perf_counter()

        def mk():
            r = nulls.rewire_degree_length(sc, geom.D, rng, n_bins=rw["n_bins"],
                                           attempts_per_edge=rw["attempts_per_edge"],
                                           weight_mode=rw["weight_mode"], clip_range=rw["clip_range"],
                                           proposal=rw.get("proposal", "targeted"),
                                           strata=geom.hemi_pair if rw.get("stratify_hemi") else None)
            return r.sc, fc, E.SCContext(r.sc, geom.D, geom.hemi_pair), (r.frac_moved, r.ks_length, r.accept_rate)
        ex = null_loop("rewire", rw["n_null"], mk)
        timings["t_rewire"] = time.perf_counter() - t1
        ex = np.array(ex)
        R("_run", "rewire", "frac_moved", ex[:, 0].mean())
        R("_run", "rewire", "ks_length", ex[:, 1].mean())
        R("_run", "rewire", "accept_rate", ex[:, 2].mean())

    for label in ("wperm", "wperm_str"):         # v1: length-binned weight permutation (scfc.nulls_wperm)
        wp = inf.get(label)
        if not _runs(label):
            continue
        from . import nulls_wperm as _wp
        t1 = time.perf_counter()

        def mkw(wp=wp):
            r = _wp.weight_permute_binned(sc, geom.D, rng, n_bins=wp.get("n_bins", 32),
                                          strata=geom.hemi_pair if wp.get("stratify_hemi", True) else None,
                                          strength_preserving=wp.get("strength_preserving", label == "wperm_str"),
                                          swaps_per_edge=wp.get("swaps_per_edge", 20))
            return r.sc, fc, E.SCContext(r.sc, geom.D, geom.hemi_pair), (r.frac_changed, r.corr_logw,
                                                                          r.strength_rel_rmse, r.strength_spearman)
        ex = null_loop(label, wp["n_null"], mkw)
        timings[f"t_{label}"] = time.perf_counter() - t1
        ex = np.array(ex)
        for k, nm in enumerate(("frac_changed", "corr_logw", "strength_rel_rmse", "strength_spearman")):
            R("_run", label, nm, ex[:, k].mean())

    # ---- spatial (map-level) tests
    sp = spatial_surrogates(cfg, geom)
    grf = None
    if cell.grf_target:
        grf = S.gaussian_random_field(geom.D, rng, inf["spatial"]["grf_ell"])
        grf_smash = nulls.brainsmash_surrogates(grf, geom.D, inf["spatial"]["n_smash_grf"], rng)
        grf_spin = (nulls.spin_permutations(geom.sphere, geom.hemi, inf["spatial"]["n_smash_grf"], rng,
                                            inf["spatial"]["spin_method"]) if geom.sphere is not None else None)
    gtrue = res.g
    for n in reg_names:
        v = obs[n].values
        ok = np.isfinite(v)
        R(n, "none", "valid_frac", ok.mean())
        if ok.sum() < 10:
            continue
        R(n, "none", "mean_est", np.mean(v[ok]))
        R(n, "none", "sd_est", np.std(v[ok]))
        R(n, "none", "corr_degree", stats.spearmanr(v[ok], deg[ok])[0])
        rho, pn = stats.spearmanr(v[ok], geom.sa_axis[ok])
        R(n, "none", "map_sa_rho", rho)
        R(n, "naive", "map_sa_reject", pn <= alpha)
        R(n, "smash", "map_sa_reject", nulls.map_null_test(v, geom.sa_axis, sp["smash"])[1] <= alpha)
        if sp["spin"] is not None:
            R(n, "spin", "map_sa_reject", nulls.spin_test(v, geom.sa_axis, sp["spin"])[1] <= alpha)
        if isinstance(cell.g, str):
            R(n, "none", "recovery_spearman", stats.spearmanr(v[ok], gtrue[ok])[0])
        if grf is not None:
            R(n, "naive", "map_grf_reject", stats.spearmanr(v[ok], grf[ok])[1] <= alpha)
            R(n, "smash", "map_grf_reject", nulls.map_null_test(v, grf, grf_smash)[1] <= alpha)
            if grf_spin is not None:
                R(n, "spin", "map_grf_reject", nulls.spin_test(v, grf, grf_spin)[1] <= alpha)
        for lab, p in pvals[n].items():
            R(n, lab, "node_reject", np.nanmean(p[ok] <= alpha))
            R(n, lab, "map_bh_any", _bh_any(p[ok], alpha))
            # map-level FWER: BH-any for parametric p; max-T (Westfall–Young) for permutation nulls
            R(n, lab, "map_fwer_any", (maxT[n][lab] <= alpha) if lab in maxT[n] else _bh_any(p[ok], alpha))
            R(n, lab, "min_attainable_p", (2.0 if E.REGIONAL[n].sided == "two" else 1.0)
              / (inf[lab].get("n_null", inf[lab].get("n_perm")) + 1) if lab in ("rewire", "edge_shuffle", "wperm",
                                                                             "wperm_str") else 0.0)
        if not E.REGIONAL[n].parametric:
            R(n, "sign_rule", "node_reject", np.mean(v[ok] > 0))
    for n in glob_names:
        R(n, "none", "value", gobs[n].value)
        for lab, p in gp[n].items():
            R(n, lab, "global_reject", p <= alpha)
        if not E.GLOBAL[n].parametric:
            R(n, "sign_rule", "global_reject", gobs[n].value > 0)
    R("_run", "none", "maxT_version", 2.0)        # 2 = observed-inclusive standardisation (v1 fix)
    R("_run", "none", "t_gen", t_gen)
    R("_run", "none", "t_total", time.perf_counter() - t0)
    for k, v in timings.items():
        R("_run", "none", k, v)
    for k, v in simmeta.items():
        if np.isscalar(v):
            R("_run", "none", k, v)
    R("_run", "none", "corr_logSC_D", np.corrcoef(np.log(sc[iu][sc[iu] > 0]), geom.D[iu][sc[iu] > 0])[0, 1])
    R("_run", "none", "corr_FC_D", np.corrcoef(fc[iu], geom.D[iu])[0, 1])
    return rows


# ============================================================================ runner (resumable, parallel)
def _shard_path(out, cell, b):
    return os.path.join(out, "shards", cell.id, f"block{b:04d}.csv.gz")


def _run_block(args):
    cfg, cell, b, reps = args
    from threadpoolctl import threadpool_limits
    with threadpool_limits(1):
        rows = []
        for r in reps:
            rows.extend(analyse_rep(cfg, cell, r))
    path = _shard_path(cfg["output_dir"], cell, b)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp.csv.gz"
    pd.DataFrame(rows, columns=TIDY_COLUMNS).to_csv(tmp, index=False)
    os.replace(tmp, path)
    return cell.id, b, len(rows)


def run(cfg, only=None, log=print):
    cells = build_cells(cfg)
    if only:
        cells = [c for c in cells if c.scenario in only or c.id in only]
    out = cfg["output_dir"]
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "config_resolved.json"), "w") as fh:
        json.dump(cfg, fh, indent=1, default=str)
    with open(os.path.join(out, "cells.json"), "w") as fh:
        json.dump([asdict(c) | {"is_null": c.is_null} for c in cells], fh, indent=1)
    blk = cfg["rep_block"]
    tasks = []
    for c in cells:
        for b0 in range(cfg.get("rep_start", 0), cfg["reps"], blk):
            b = b0 // blk
            if not os.path.exists(_shard_path(out, c, b)):
                tasks.append((cfg, c, b, list(range(b0, min(b0 + blk, cfg["reps"])))))
    log(f"{len(cells)} cells, {len(tasks)} pending blocks")
    t0 = time.time()
    if cfg["workers"] <= 1:
        for t in tasks:
            log(_run_block(t))
    else:
        import multiprocessing as mp
        with mp.get_context("fork").Pool(cfg["workers"]) as pool:
            for i, res in enumerate(pool.imap_unordered(_run_block, tasks)):
                log(f"[{time.time() - t0:7.0f}s] {i + 1}/{len(tasks)} {res}")
    return collect(out)


def collect(out):
    import glob
    files = sorted(glob.glob(os.path.join(out, "shards", "*", "block*.csv.gz")))
    if not files:
        return pd.DataFrame(columns=TIDY_COLUMNS)
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True)


def summarise(df):
    keys = ["scenario", "generator", "cell", "estimator", "inference", "n_nodes", "g", "metric"]
    d = df.copy()
    d["g"] = d["g"].fillna(-1.0)
    s = d.groupby(keys, dropna=False)["value"].agg(["mean", "std", "count"]).reset_index()
    s["mc_se"] = s["std"] / np.sqrt(s["count"])
    s["density"] = d.groupby(keys, dropna=False)["density"].mean().values
    s.loc[s["g"] == -1.0, "g"] = np.nan
    return s.rename(columns={"count": "n_reps"})


def certify(summary, cells, cfg):
    """Apply the certification rule (module docstring). Returns one row per (estimator, inference)."""
    rule = cfg["certification"]
    lo, hi, z, margin = rule["lo"], rule["hi"], rule["z"], rule["sa_margin"]
    null_ids = {c.id for c in cells if c.is_null}
    s = summary[summary["cell"].isin(null_ids)]
    out = []
    reg = s[s["estimator"].isin(list(E.REGIONAL))]
    for est in sorted(reg["estimator"].unique()):
        se = reg[reg["estimator"] == est]
        sa = se[se["metric"] == "map_sa_rho"]
        sa_bound = (sa["mean"].abs() + z * sa["mc_se"]).max() if len(sa) else np.nan
        shared_fail = []
        if not (sa_bound <= margin):
            shared_fail.append(f"sa_bound={sa_bound:.3f}")
        for mm in rule["map_metrics"]:
            if mm.startswith("map_sa_reject_"):
                lab = mm.rsplit("_", 1)[1]
                m = se[(se["metric"] == "map_sa_reject") & (se["inference"] == lab)]
                if len(m) == 0:
                    shared_fail.append(f"{mm}: not evaluated")
                bad = m[(m["mean"] < lo) | (m["mean"] > hi)]
                shared_fail += [f"{mm}@{r.cell}={r['mean']:.3f}" for _, r in bad.iterrows()]
        for lab in sorted(set(se["inference"]) - {"none", "naive", "spin", "smash"}):
            node = se[(se["metric"] == "node_reject") & (se["inference"] == lab)]
            if len(node) == 0:
                continue
            fail = list(shared_fail)
            badn = node[(node["mean"] < lo) | (node["mean"] > hi)]
            fail += [f"node@{r.cell}={r['mean']:.3f}" for _, r in badn.iterrows()]
            if "map_fwer_any" in rule["map_metrics"]:
                fw = se[(se["metric"] == "map_fwer_any") & (se["inference"] == lab)]
                if len(fw) == 0:
                    fail.append("map_fwer_any: not evaluated")
                badf = fw[(fw["mean"] < lo) | (fw["mean"] > hi)]
                fail += [f"fwer@{r.cell}={r['mean']:.3f}" for _, r in badf.iterrows()]
            if "map_bh_any" in rule["map_metrics"]:
                mp_ = se[(se["metric"] == "min_attainable_p") & (se["inference"] == lab)]
                n_nodes = node["n_nodes"].max()
                if len(mp_) and mp_["mean"].max() > cfg["alpha"] / n_nodes:
                    fail.append("map_bh_any: not evaluable (p resolution)")
                else:
                    bh = se[(se["metric"] == "map_bh_any") & (se["inference"] == lab)]
                    badb = bh[(bh["mean"] < lo) | (bh["mean"] > hi)]
                    fail += [f"bh@{r.cell}={r['mean']:.3f}" for _, r in badb.iterrows()]
            out.append(dict(estimator=est, inference=lab, admissible=len(fail) == 0, n_null_cells=node["cell"].nunique(),
                            node_type1_min=node["mean"].min(), node_type1_max=node["mean"].max(),
                            sa_bound=sa_bound, n_failures=len(fail), failures="; ".join(fail[:12])))
    return pd.DataFrame(out)


# ============================================================================ Amendment 1 (2026-10-21T09:53:33Z)
AMENDED_DEFAULT = {"lo": 0.025, "hi": 0.075, "alpha_family": 0.05, "liberal_bound": 0.075, "rho_max": 0.05,
                   "s6_grid": [0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95],
                   "map_fwer_metric": "map_fwer_any", "sa_labels": ["spin", "smash"]}


def amended_null_cells(cells, rule=None):
    """Null cells under Amendment 1: g = 0 cells plus S8 mismatch cells; S6 restricted to the amended density grid."""
    rule = {**AMENDED_DEFAULT, **(rule or {})}
    grid = [round(float(x), 6) for x in rule["s6_grid"]]
    out = []
    for c in cells:
        if not c.is_null_amended:
            continue
        if c.scenario == "S6" and round(float(c.params.get("density", -1)), 6) not in grid:
            continue
        out.append(c)
    return out


def _binom_liberal_p(k, n, p0):
    """Exact one-sided binomial p-value for H0: rate <= p0 against rate > p0: P(X >= k | n, p0)."""
    return float(stats.binom.sf(k - 1, n, p0))


def _map_check(rows, n_cells, rule, tag):
    """Amended map-level criterion for one binary metric over null cells (rows: summary rows, one per cell).
    Returns (failures, conservative_cells, pooled_rate)."""
    fail, cons = [], []
    if len(rows) == 0:
        return [f"{tag}: not evaluated"], cons, np.nan
    k = np.rint(rows["mean"].to_numpy() * rows["n_reps"].to_numpy()).astype(int)
    n = rows["n_reps"].to_numpy().astype(int)
    a_cell = rule["alpha_family"] / n_cells
    for (_, r), kk, nn in zip(rows.iterrows(), k, n):
        pv = _binom_liberal_p(kk, nn, rule["liberal_bound"])
        if pv < a_cell:
            fail.append(f"{tag}@{r['cell']}={kk}/{nn} (binom p={pv:.2g} < {a_cell:.2g})")
        if r["mean"] < rule["lo"]:
            cons.append(f"{tag}@{r['cell']}={r['mean']:.3f}")
    pooled = float(k.sum() / n.sum())
    if not (rule["lo"] <= pooled <= rule["hi"]):
        fail.append(f"{tag}: pooled={pooled:.3f} outside [{rule['lo']}, {rule['hi']}]")
    return fail, cons, pooled


def certify_amended(summary, cells, cfg):
    """Amendment 1 certification (see docs/certification_amendment_1.md).  ADMISSIBLE iff, over the amended null
    cells of the calibration (all generators):
      1. node-level type-I point estimate in [lo, hi] in every null cell;
      2. map-level FWER metric (map_fwer_any for this inference): no cell liberal by an exact one-sided binomial
         test of H0: rate <= 0.075 at alpha_family / n_null_cells, and pooled rate in [lo, hi];
      3. S-A association tests (spin and smash map nulls, shared by the estimator's inferences) obey 2, and in
         every null cell |mean ρ(map, S-A)| <= rho_max.
    Conservative cells (< lo) are listed but not disqualifying.  Coverage (cells evaluated) is reported; a pair
    evaluated in fewer than all null cells is flagged ``full_coverage = False``."""
    rule = {**AMENDED_DEFAULT, **cfg.get("certification", {}).get("amended", {})}
    lo, hi = rule["lo"], rule["hi"]
    nulls_ = amended_null_cells(cells, rule)
    null_ids = {c.id for c in nulls_}
    n_cells = len(null_ids)
    s = summary[summary["cell"].isin(null_ids)]
    reg = s[s["estimator"].isin(list(E.REGIONAL))]
    out = []
    for est in sorted(reg["estimator"].unique()):
        se = reg[reg["estimator"] == est]
        shared_fail, shared_cons, pooled_sa = [], [], {}
        rho = se[se["metric"] == "map_sa_rho"]
        badr = rho[rho["mean"].abs() > rule["rho_max"]]
        shared_fail += [f"rho@{r['cell']}={r['mean']:.3f}" for _, r in badr.iterrows()]
        if len(rho) < n_cells:
            shared_fail.append(f"rho: evaluated in {len(rho)}/{n_cells} cells")
        for lab in rule["sa_labels"]:
            m = se[(se["metric"] == "map_sa_reject") & (se["inference"] == lab)]
            f, cns, pooled_sa[lab] = _map_check(m, n_cells, rule, f"sa_{lab}")
            shared_fail += f
            shared_cons += cns
        for lab in sorted(set(se["inference"]) - {"none", "naive", "spin", "smash"}):
            node = se[(se["metric"] == "node_reject") & (se["inference"] == lab)]
            if len(node) == 0:
                continue
            fail = list(shared_fail)
            cons = list(shared_cons)
            badn = node[(node["mean"] < lo) | (node["mean"] > hi)]
            fail += [f"node@{r['cell']}={r['mean']:.3f}" for _, r in badn.iterrows()]
            fw = se[(se["metric"] == rule["map_fwer_metric"]) & (se["inference"] == lab)]
            f, cns, pooled_fw = _map_check(fw, n_cells, rule, "fwer")
            fail += f
            cons += cns
            ncov = node["cell"].nunique()
            out.append(dict(estimator=est, inference=lab, admissible=len(fail) == 0, n_null_cells=n_cells,
                            n_cells_evaluated=int(ncov), full_coverage=bool(ncov == n_cells),
                            node_type1_min=node["mean"].min(), node_type1_max=node["mean"].max(),
                            fwer_pooled=pooled_fw, sa_spin_pooled=pooled_sa.get("spin", np.nan),
                            sa_smash_pooled=pooled_sa.get("smash", np.nan),
                            max_abs_rho=float(rho["mean"].abs().max()) if len(rho) else np.nan,
                            n_failures=len(fail), failures="; ".join(fail[:12]),
                            n_conservative=len(cons), conservative="; ".join(cons[:12])))
    return pd.DataFrame(out)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--reps", type=int)
    ap.add_argument("--workers", type=int)
    ap.add_argument("--only", type=str, default="")
    ap.add_argument("--output_dir", type=str)
    a = ap.parse_args(argv)
    ov = {k: v for k, v in (("reps", a.reps), ("workers", a.workers), ("output_dir", a.output_dir)) if v is not None}
    cfg = load_config(a.config, **ov)
    df = run(cfg, only=[x for x in a.only.split(",") if x] or None)
    summ = summarise(df)
    summ.to_csv(os.path.join(cfg["output_dir"], "summary.csv"), index=False)
    cert = certify(summ, build_cells(cfg), cfg)
    cert.to_csv(os.path.join(cfg["output_dir"], "certification.csv"), index=False)
    df.to_csv(os.path.join(cfg["output_dir"], "tidy.csv.gz"), index=False)
    print(cert.to_string())


if __name__ == "__main__":
    main()

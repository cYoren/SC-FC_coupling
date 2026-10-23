#!/usr/bin/env python
"""Regional maps of raw SFC and the primary estimator in benchmark null cells (g = 0), for the F1 synthetic panel.

The benchmark harness stores rejection rates, not node maps, so this script regenerates replicates of chosen null
cells with the benchmark's own seeds (default_rng([master_seed, crc32(cell_id), rep])) and evaluates the two
estimators only.  Output: an .npz with raw (R x N), primary (R x N), sa_axis (N,), cell ids and the config hash.
If the benchmark config still contains uncalibrated placeholder parameters, pass --uncalibrated so the figure says so.

  python scripts/figures/make_synthetic_g0_maps.py configs/benchmark_v1.yaml --cells S2_G1_g0.00 S2_G2_g0.00 \\
      --reps 20 --primary gsfc_spline --out benchmark_v1_out/synthetic_g0_maps.npz
"""
import argparse
import hashlib
import json
import zlib

import numpy as np

from scfc import benchmark as B
from scfc import estimators as E


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--cells", nargs="+", default=["S2_G1_g0.00", "S2_G2_g0.00"])
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--primary", required=True)
    ap.add_argument("--uncalibrated", action="store_true")
    ap.add_argument("--out", required=True)
    ap.add_argument("--geometry-npz", default=None,
                    help="override cfg.geometry.path (resolved benchmark configs carry absolute paths of the run machine)")
    ap.add_argument("--sa-axis-csv", default=None, help="override cfg.geometry.sa_axis_csv")
    a = ap.parse_args(argv)
    if a.config.endswith(".json"):          # fully resolved benchmark-v1 config, loaded as run_benchmark_v1.py does
        cfg = json.load(open(a.config))    # (YAML would read '1e-05' as a string)
    else:
        cfg = B.load_config(a.config)
    if a.geometry_npz:
        cfg["geometry"]["path"] = a.geometry_npz
    if a.sa_axis_csv:
        cfg["geometry"]["sa_axis_csv"] = a.sa_axis_csv
    cells = {c.id: c for c in B.build_cells(cfg)}
    kw = cfg.get("estimator_kwargs", {})
    raw, pri, cid = [], [], []
    for cname in a.cells:
        cell = cells[cname]
        if not cell.is_null:
            raise SystemExit(f"{cname} is not a null cell")
        geom = B.get_geometry(cfg, cell.n_nodes)
        for rep in range(a.reps):
            rng = np.random.default_rng([cfg["master_seed"], zlib.crc32(cell.id.encode()), rep])
            sc, fc, _, _ = B.simulate_cell(cfg, cell, rng, geom)
            ctx = E.SCContext(sc, geom.D, geom.hemi_pair)
            raw.append(E.REGIONAL["raw_pearson_nonzero"](sc, fc, geom.D, geom.hemi_pair, ctx=ctx,
                                                         **kw.get("raw_pearson_nonzero", {})).values)
            pri.append(E.REGIONAL[a.primary](sc, fc, geom.D, geom.hemi_pair, ctx=ctx, **kw.get(a.primary, {})).values)
            cid.append(cname)
            print(cname, rep, flush=True)
    gen_params = {k: v for k, v in cfg.get("base_params", {}).items()}   # calibrated generator parameters used
    chash = hashlib.sha256(json.dumps(gen_params, sort_keys=True, default=str).encode()).hexdigest()
    np.savez_compressed(a.out, raw=np.array(raw), primary=np.array(pri), cell=np.array(cid),
                        sa_axis=geom.sa_axis, primary_name=a.primary, config_sha256=chash,
                        uncalibrated=bool(a.uncalibrated), reps=a.reps,
                        config_path=str(a.config), generator_params_json=json.dumps(gen_params, sort_keys=True))
    print("wrote", a.out)


if __name__ == "__main__":
    main()

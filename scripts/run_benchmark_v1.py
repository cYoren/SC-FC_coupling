"""Benchmark v1 driver: tiered, prioritised, resumable execution of scfc.benchmark cells.

Usage: python scripts/run_benchmark_v1.py configs/v1/plan.json [--workers 8] [--dry]
plan.json = {"tiers": [{"name", "config" (resolved cfg dict path), "cells" (list of cell ids), "priority"}...]}
Each tier writes its own output_dir (shards per cell × block of reps).  Tasks are ordered by
(priority, -estimated cost) so that the most important and largest blocks start first.
"""
import argparse, json, os, sys, time
import multiprocessing as mp

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scfc import benchmark as B  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("plan")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    plan = json.load(open(a.plan))
    tasks = []
    for t in plan["tiers"]:
        cfg = json.load(open(t["config"]))
        cells = {c.id: c for c in B.build_cells(cfg)}
        os.makedirs(cfg["output_dir"], exist_ok=True)
        json.dump(cfg, open(os.path.join(cfg["output_dir"], "config_resolved.json"), "w"), indent=1, default=str)
        for cid in t["cells"]:
            c = cells[cid]
            cost = (c.n_nodes / 200.0) ** 2.3
            for b0 in range(cfg.get("rep_start", 0), cfg["reps"], cfg["rep_block"]):
                b = b0 // cfg["rep_block"]
                if not os.path.exists(B._shard_path(cfg["output_dir"], c, b)):
                    reps = list(range(b0, min(b0 + cfg["rep_block"], cfg["reps"])))
                    tasks.append((t["priority"], -cost, t["name"], (cfg, c, b, reps)))
    tasks.sort(key=lambda x: (x[0], x[1]))
    print(f"{len(tasks)} pending blocks", flush=True)
    if a.dry:
        return
    # precompute S-A spatial surrogates once per node count in the parent (inherited by forked workers)
    seen = set()
    for _, _, _, (cfg, c, b, reps) in tasks:
        if c.n_nodes not in seen:
            t0 = time.time()
            B.spatial_surrogates(cfg, B.get_geometry(cfg, c.n_nodes))
            seen.add(c.n_nodes)
            print(f"surrogates n={c.n_nodes} {time.time() - t0:.0f}s", flush=True)
    t0 = time.time()
    with mp.get_context("fork").Pool(a.workers, maxtasksperchild=50) as pool:
        for i, res in enumerate(pool.imap_unordered(B._run_block, [x[3] for x in tasks], chunksize=1)):
            print(f"[{time.time() - t0:7.0f}s] {i + 1}/{len(tasks)} {res}", flush=True)


if __name__ == "__main__":
    main()

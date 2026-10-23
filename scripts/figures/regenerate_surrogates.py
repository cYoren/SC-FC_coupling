#!/usr/bin/env python
"""Rebuild the S-A axis spatial-null surrogates of an empirical run (spin Váša/Hungarian + BrainSMASH) with the run's
seeds, for figures only, when the run's cache file spatial_null_surrogates.npz is not available.

BrainSMASH surrogates are generated in ``--smash-chunks`` chunks with seeds seed_for(master, 'smash', chunk);
run_empirical.py uses chunks = worker count of the run (3 for the exploration run), so pass the same number.
The output is accepted by make_all.py only if it reproduces group_sa.csv p-values exactly.

  python scripts/figures/regenerate_surrogates.py configs/empirical_exploration.yaml --smash-chunks 3 \\
      --out exploration_results/spatial_null_surrogates.npz
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO / "scripts")]
import run_empirical as RE  # noqa: E402
from scfc import nulls  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--smash-chunks", type=int, required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    cfg = RE.load_config(a.config)
    at, D, hp = RE.geometry(cfg)
    sa = RE.load_sa_axis(cfg, at.labels)
    sn = cfg["spatial_nulls"]
    g = np.load(sn["sphere"], allow_pickle=True)
    if list(g["labels"]) != list(at.labels):
        raise SystemExit("sphere labels differ from atlas order")
    out = {}
    for m in sn["spin_methods"]:
        perms = nulls.spin_permutations(g["sphere"], at.hemi, int(sn["n_spin"]),
                                        RE.seed_for(cfg["seeds"]["master"], "spin", m), method=m)
        out[f"spin_{m}"] = sa[perms]
    sizes = np.diff(np.linspace(0, int(sn["n_smash"]), a.smash_chunks + 1).astype(int))
    out["smash"] = np.concatenate([RE._smash_chunk(sa, D, int(s), int(cfg["seeds"]["master"]), k)
                                   for k, s in enumerate(sizes)])
    key = dict(n_spin=int(sn["n_spin"]), n_smash=int(sn["n_smash"]), seed=int(cfg["seeds"]["master"]),
               methods=list(sn["spin_methods"]), sphere=str(sn["sphere"]))
    np.savez_compressed(a.out, key=json.dumps(key), **out)
    print("wrote", a.out)


if __name__ == "__main__":
    main()

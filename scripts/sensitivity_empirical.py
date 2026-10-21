#!/usr/bin/env python
"""Pre-specified sensitivity analyses of the group S-A test (qc-rule-v1):
  (s1) drop subjects with any sensitivity flag in qc/qc_exclusion.csv;
  (s2) MICA only: recompute FC of subjects with T > modal T from the first modal-T volumes (T homogenisation).
    python scripts/sensitivity_empirical.py configs/empirical_exploration.yaml qc/qc_exclusion.csv
Writes <output_dir>/group_sa_sensitivity.csv."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import run_empirical as RE  # noqa: E402


def main(cfg_path, qc_path):
    cfg = RE.load_config(cfg_path)
    from scfc import empirical as em
    from scfc.io import mica
    out = Path(cfg["output_dir"])
    a, D, hp = RE.geometry(cfg)
    sa = RE.load_sa_axis(cfg, a.labels)
    surr, _ = RE.build_spatial_nulls(cfg, a, D, sa, out, 1)
    tester = em.SpatialNullTester(sa, surr)
    z = np.load(out / "real_maps.npz")
    est = list(z["estimators"])
    qc = pd.read_csv(qc_path, dtype={"subject": str})
    fns = RE.estimator_fns(cfg)
    rows = []
    for ds, dcfg in cfg["datasets"].items():
        subs = RE.resolve_subjects(ds, dcfg["subjects"])
        M = z[ds.replace("-", "_")]
        q = qc[qc.dataset == ds].set_index("subject").reindex(subs)
        keep = q["sensitivity_flags"].fillna("").str.len().to_numpy() == 0
        dropped = [s for s, k in zip(subs, keep) if not k]
        r, _ = RE.group_pipeline(M[:, keep], est, cfg, tester, sa, RE.seed_for(cfg["seeds"]["master"], ds, "boot_s1"),
                                 int(cfg["group"].get("n_boot", 2000)))
        rows += [dict(label=cfg["label"], dataset=ds, analysis="s1_drop_flagged", dropped=";".join(dropped), **x)
                 for x in r]
        if ds == "mica-mics":
            cons = [RE.load_subject(ds, s, dcfg, cfg["atlas"]) for s in subs]
            Ts = [mica.load_mica_timeseries(s, cfg["atlas"], root=dcfg.get("root")) for s in subs]
            modal = int(pd.Series([t.shape[0] for t in Ts]).mode().iloc[0])
            M2 = M.copy()
            changed = []
            for i, (c, ts) in enumerate(zip(cons, Ts)):
                if ts.shape[0] > modal:
                    fc = np.corrcoef(ts[:modal].T)
                    fc = (fc + fc.T) / 2
                    np.fill_diagonal(fc, 1.0)
                    M2[:, i] = RE.subject_maps(c.sc, fc, D, hp, fns)[0]
                    changed.append(f"{c.subject}:{ts.shape[0]}->{modal}")
            r, _ = RE.group_pipeline(M2, est, cfg, tester, sa, RE.seed_for(cfg["seeds"]["master"], ds, "boot_s2"),
                                     int(cfg["group"].get("n_boot", 2000)))
            rows += [dict(label=cfg["label"], dataset=ds, analysis="s2_T_truncated", dropped=";".join(changed), **x)
                     for x in r]
    pd.DataFrame(rows).to_csv(out / "group_sa_sensitivity.csv", index=False)
    print(pd.DataFrame(rows)[["dataset", "analysis", "dropped", "estimator", "rho", "p_spin_vasa", "p_smash"]]
          .round(4).to_string())


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])

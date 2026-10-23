#!/usr/bin/env python
"""Empirical SFC pipeline (exploration runs and the frozen confirmatory run).

    python scripts/run_empirical.py configs/empirical_exploration.yaml [--only real|nc|all]

Steps (all config-driven; see configs/empirical_exploration.yaml for every key):
  1. Load each subject via scfc.io (firewall enforced by the loaders), geometry from scfc.atlas centroids:
     Euclidean distance D and hemisphere-pair indicator.
  2. Regional maps per subject for every estimator; parametric per-node p where the estimator defines one.
  3. Group level per dataset and estimator: per-node mean (Fisher z for correlation-type estimators) with a
     one-sample t across subjects (subjects = independent units) + BH-FDR over nodes; Spearman rho(group map,
     S-A axis) with spin (Váša and Hungarian) and BrainSMASH nulls of the S-A axis; subject-bootstrap CI of rho.
  4. Held-out-subject global ΔR² (FC ~ geometry vs geometry + log SC; leave one subject out). Descriptive.
  5. Negative controls: real FC paired with null SC (length-binned weight permutation; strength-preserving variant;
     binary degree+length rewiring) or with another subject's SC (mismatched pairing); the whole group pipeline is
     rerun K times.  Per-subject per-node permutation p from the weight-permutation null.
Every output row carries the run label from the config (EXPLORATORY for exploration runs).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

PLACEHOLDER = "__SET_AFTER_BENCHMARK_V1_CERTIFICATION__"
REQUIRED_KEYS = ["label", "atlas", "datasets", "estimators", "primary_estimator", "group", "sa_axis",
                 "spatial_nulls", "negative_control", "seeds", "workers", "output_dir"]
KNOWN_ESTIMATORS = ["raw_pearson_nonzero", "raw_spearman_nonzero", "partial_corr_distance", "gsfc_spline",
                    "vr_r2", "vr_dR2_spline"]
# estimators whose per-node parametric p is a defined test of SC-FC association (validity is what the benchmark
# certifies; reported here as 'parametric_uncertified').  vr_r2's F includes distance; vr_dR2's F was invalid in
# the pilot -> no per-subject parametric p reported for them.
PARAMETRIC_P = {"raw_pearson_nonzero", "raw_spearman_nonzero", "partial_corr_distance", "gsfc_spline"}


# ============================================================================================ config
def load_config(path):
    cfg = yaml.safe_load(Path(path).read_text())
    validate_config(cfg)
    return cfg


def validate_config(cfg):
    missing = [k for k in REQUIRED_KEYS if k not in cfg]
    if missing:
        raise ValueError(f"config missing keys: {missing}")
    if cfg["primary_estimator"] in (None, "", PLACEHOLDER):
        raise ValueError("primary_estimator is a placeholder: set it to the benchmark-v1-certified estimator "
                         "before running (pre-registration step)")
    bad = [e for e in cfg["estimators"] if e not in KNOWN_ESTIMATORS]
    if bad:
        raise ValueError(f"unknown estimators {bad}")
    if cfg["primary_estimator"] not in cfg["estimators"]:
        raise ValueError("primary_estimator must be in estimators")
    if int(cfg["workers"]) < 1:
        raise ValueError("workers must be >= 1")
    conf = [ds for ds, d in cfg["datasets"].items() if d.get("subjects") == "confirmatory"]
    if conf and cfg["label"] != "CONFIRMATORY":
        raise ValueError("confirmatory subjects requested but label != CONFIRMATORY")
    if not conf and cfg["label"] == "CONFIRMATORY":
        raise ValueError("label CONFIRMATORY requires subjects: confirmatory")
    if conf and not os.environ.get("SCFC_CONFIRMATORY_UNLOCK", "").strip():
        raise PermissionError("confirmatory run requested but SCFC_CONFIRMATORY_UNLOCK is not set "
                              "(set it to the preregistration identifier)")
    return True


def resolve_subjects(dataset, spec):
    from scfc.io import split
    if spec == "exploration":
        return list(split.exploration_subjects(dataset))
    if spec == "confirmatory":
        return list(split.load_manifest()["datasets"][dataset]["confirmatory"])
    if isinstance(spec, list):
        return [str(s) for s in spec]
    raise ValueError(f"subjects spec {spec!r}")


def apply_qc(cfg, subjects):
    """Apply qc-rule-v1 exclusions (plan §2). CONFIRMATORY runs require cfg['qc_exclusion'] covering every subject.
    cfg['qc_drop_flagged'] (sensitivity only) additionally drops subjects with any sensitivity flag."""
    import pandas as pd
    path = cfg.get("qc_exclusion")
    if not path:
        if cfg["label"] == "CONFIRMATORY":
            raise ValueError("CONFIRMATORY run requires qc_exclusion (output of scripts/qc_empirical.py)")
        return subjects, {}
    q = pd.read_csv(path, dtype={"subject": str})
    if cfg["label"] == "CONFIRMATORY" and set(q.label) != {"CONFIRMATORY"}:
        raise ValueError("qc_exclusion file was not produced by a CONFIRMATORY QC run")
    kept, dropped = {}, {}
    for ds, subs in subjects.items():
        qd = q[q.dataset == ds].set_index("subject")
        missing = [s for s in subs if s not in qd.index]
        if missing:
            raise ValueError(f"qc_exclusion lacks {len(missing)} {ds} subjects, e.g. {missing[:3]}")
        drop = set(qd.index[qd.exclude.astype(bool)])
        if cfg.get("qc_drop_flagged", False):
            drop |= set(qd.index[qd.sensitivity_flags.fillna("").astype(str).str.len() > 0])
        kept[ds] = [s for s in subs if s not in drop]
        dropped[ds] = sorted(drop & set(subs))
    return kept, dropped


def seed_for(master, *parts):
    return np.random.default_rng([int(master)] + [zlib.crc32(str(p).encode()) for p in parts])


# ============================================================================================ data
def geometry(cfg):
    from scfc import atlas, geometry as G
    a = atlas.get_atlas(cfg["atlas"])
    cent = {"mni_2mm": a.centroids_mni, "mni_1mm": a.centroids_mni_1mm,
            "fsaverage5": a.centroids_fsaverage5}[cfg.get("centroids", "mni_2mm")]
    return a, G.euclidean(cent), G.hemi_pair(a.hemi)


def load_subject(dataset, subject, dcfg, atlas_name):
    from scfc.io import mica, ebrains
    if dataset == "mica-mics":
        return mica.load_mica(subject, atlas_name, root=dcfg.get("root"), with_gd=False)
    if dataset == "domhof-ebrains":
        return ebrains.load_domhof(subject, atlas_name, root=dcfg.get("root"),
                                   fc_run=dcfg.get("fc_run", "concatenated"))
    raise ValueError(dataset)


def load_sa_axis(cfg, atlas_labels):
    want = cfg["sa_axis"].get("sha256")
    if want:
        import hashlib
        got = hashlib.sha256(Path(cfg["sa_axis"]["path"]).read_bytes()).hexdigest()
        if got != want:
            raise ValueError(f"S-A axis sha256 mismatch: {got}")
    s = pd.read_csv(cfg["sa_axis"]["path"])
    if list(s["label"]) != list(atlas_labels):
        raise ValueError("S-A axis label order differs from atlas canonical order")
    return s[cfg["sa_axis"].get("column", "sa_axis_value")].to_numpy(float)


# ============================================================================================ estimators
def estimator_fns(cfg):
    from scfc import estimators as E
    kw = cfg.get("estimator_kwargs", {}) or {}
    return {e: (getattr(E, e), dict(kw.get(e, {}) or {})) for e in cfg["estimators"]}


def subject_maps(sc, fc, D, hp, fns):
    """Returns values (E, N) and parametric p (E, N) (NaN where not defined), k (N,) (SC neighbours)."""
    vals, ps = [], []
    for name, (f, kw) in fns.items():
        r = f(sc, fc, D, hp, **kw)
        vals.append(np.asarray(r.values, float))
        ps.append(np.asarray(r.pvalues, float) if (name in PARAMETRIC_P and r.pvalues is not None)
                  else np.full(sc.shape[0], np.nan))
    return np.stack(vals), np.stack(ps), (sc > 0).sum(1)


# ============================================================================================ spatial nulls
def build_spatial_nulls(cfg, a, D, sa, out_dir, workers):
    from scfc import nulls
    sn = cfg["spatial_nulls"]
    cache = Path(sn.get("cache", out_dir / "spatial_null_surrogates.npz"))
    key = dict(n_spin=int(sn["n_spin"]), n_smash=int(sn["n_smash"]), seed=int(cfg["seeds"]["master"]),
               methods=list(sn["spin_methods"]), sphere=str(sn["sphere"]))
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        if json.loads(str(z["key"])) == key:
            return {k: z[k] for k in z.files if k != "key"}, {"cache": str(cache), "regenerated": False}
    g = np.load(sn["sphere"], allow_pickle=True)
    if list(g["labels"]) != list(a.labels):
        raise ValueError("sphere file labels differ from atlas order")
    out = {}
    t0 = time.time()
    for m in sn["spin_methods"]:
        perms = nulls.spin_permutations(g["sphere"], a.hemi, int(sn["n_spin"]),
                                        seed_for(cfg["seeds"]["master"], "spin", m), method=m)
        out[f"spin_{m}"] = sa[perms]
    nchunk = max(1, workers)
    sizes = np.diff(np.linspace(0, int(sn["n_smash"]), nchunk + 1).astype(int))
    with ProcessPoolExecutor(nchunk) as ex:
        parts = list(ex.map(_smash_chunk, [sa] * nchunk, [D] * nchunk, sizes.tolist(),
                            [int(cfg["seeds"]["master"])] * nchunk, list(range(nchunk))))
    out["smash"] = np.concatenate(parts)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, key=json.dumps(key), **out)
    return out, {"cache": str(cache), "regenerated": True, "gen_seconds": time.time() - t0}


def _smash_chunk(sa, D, n, master, chunk):
    from scfc import nulls
    return nulls.brainsmash_surrogates(sa, D, n, seed_for(master, "smash", chunk))


# ============================================================================================ group pipeline
def transform_of(cfg, est):
    return (cfg["group"].get("transform", {}) or {}).get(est, "fisher")


def group_pipeline(maps, est_names, cfg, tester, sa, rng=None, n_boot=0):
    """maps: (E, S, N).  Returns (summary rows, node table dict per estimator)."""
    from scfc import empirical as em
    rows, nodes = [], {}
    alpha = float(cfg["group"].get("fdr_alpha", 0.05))
    for e, name in enumerate(est_names):
        tr = transform_of(cfg, name)
        st = em.group_node_stats(maps[e], tr)
        res = tester.test(st["mean"])
        row = dict(estimator=name, transform=tr, n_subjects=int(maps.shape[1]), **res,
                   group_mean=float(np.nanmean(st["mean"])), n_sig_fdr=int(np.nansum(st["q"] < alpha)),
                   n_pos_sig_fdr=int(np.nansum((st["q"] < alpha) & (st["mean"] > 0))))
        if n_boot:
            lo, hi, b, ex = em.bootstrap_rho(maps[e], sa, rng, n_boot, tr)
            row.update(boot_bca_lo=lo, boot_bca_hi=hi, boot_pct_lo=ex["pct_lo"], boot_pct_hi=ex["pct_hi"],
                       boot_mean=ex["boot_mean"], n_boot=n_boot,
                       boot_frac_same_sign=float(np.mean(np.sign(b) == np.sign(res["rho"]))))
        rows.append(row)
        nodes[name] = st
    return rows, nodes


# ============================================================================================ negative control workers
_W = {}


def _init_worker(cfg, datasets_subjects):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    a, D, hp = geometry(cfg)
    _W.update(cfg=cfg, D=D, hp=hp, fns=estimator_fns(cfg), cons={})
    for ds, subs in datasets_subjects.items():
        _W["cons"][ds] = [load_subject(ds, s, cfg["datasets"][ds], cfg["atlas"]) for s in subs]


def null_sc(kind, sc, D, hp, rng, ncfg):
    """Returns (null SC, diagnostics dict)."""
    from scfc import empirical as em, nulls
    if kind in ("weightperm", "weightperm_strength"):
        r = em.length_binned_weight_permutation(
            sc, D, rng, strata=hp if ncfg.get("stratify_hemi", True) else None, n_bins=int(ncfg.get("n_bins", 32)),
            strength="anneal" if kind == "weightperm_strength" else "none",
            anneal_iter_per_edge=int(ncfg.get("anneal_iter_per_edge", 50)))
        d = dict(frac_weight_changed=r.frac_weight_changed, frac_binary_moved=0.0,
                 corr_logw_orig=r.corr_logw_orig, strength_corr=r.strength_corr,
                 strength_rel_err=r.strength_rel_err, min_class_size=r.min_class_size, accept_rate=np.nan)
        return r.sc, d
    if kind == "rewire_binary":
        r = nulls.rewire_degree_length(sc, D, rng, n_bins=int(ncfg.get("n_bins", 32)),
                                       attempts_per_edge=int(ncfg.get("attempts_per_edge", 100)),
                                       strata=hp if ncfg.get("stratify_hemi", True) else None,
                                       proposal=ncfg.get("proposal", "targeted"),
                                       weight_mode=ncfg.get("weight_mode", "length_rank"))
        c = em.count_changed(sc, r.sc)
        s0, s1 = sc.sum(1), r.sc.sum(1)
        d = dict(frac_weight_changed=c["frac_weight_changed"], frac_binary_moved=r.frac_moved,
                 corr_logw_orig=c["corr_logw_on_common"], strength_corr=float(np.corrcoef(s0, s1)[0, 1]),
                 strength_rel_err=float(np.linalg.norm(s1 - s0) / np.linalg.norm(s0)), min_class_size=np.nan,
                 accept_rate=r.accept_rate)
        return r.sc, d
    raise ValueError(kind)


def _nc_task(args):
    ds, kind, rep = args
    from scfc import empirical as em
    cfg, D, hp, fns = _W["cfg"], _W["D"], _W["hp"], _W["fns"]
    cons = _W["cons"][ds]
    ncfg = cfg["negative_control"]["nulls"][kind] or {}
    t0 = time.time()
    S = len(cons)
    diags, scs = [], []
    if kind == "mismatch":
        perm = em.random_derangement(S, seed_for(cfg["seeds"]["master"], ds, kind, rep))
        scs = [cons[perm[i]].sc for i in range(S)]
        diags = [dict(subject=cons[i].subject, sc_from=cons[perm[i]].subject) for i in range(S)]
    else:
        for i, c in enumerate(cons):
            m, d = null_sc(kind, c.sc, D, hp, seed_for(cfg["seeds"]["master"], ds, kind, rep, c.subject), ncfg)
            scs.append(m)
            diags.append(dict(subject=c.subject, **d))
    maps = np.stack([subject_maps(scs[i], cons[i].fc, D, hp, fns)[0] for i in range(S)], 1)  # (E, S, N)
    hd = {}
    if cfg.get("heldout_dr2", {}).get("in_negative_control", True):
        for cen in cfg["heldout_dr2"].get("center", ["none"]):
            r = em.heldout_delta_r2(scs, [c.fc for c in cons], D, hp, df=int(cfg["heldout_dr2"].get("df", 5)),
                                    interaction="full", center=cen)
            hd[f"heldout_dr2_{cen}_mean"] = float(np.mean([x["delta_r2"] for x in r]))
    return ds, kind, rep, maps.astype(np.float32), diags, hd, time.time() - t0


# ============================================================================================ main
def git_commit(repo):
    try:
        return subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()
    except Exception:
        return "unknown"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--only", choices=["real", "nc", "all", "subjp"], default="all",
                    help="subjp: rerun only the weightperm null (same seeds) to write per-subject permutation p")
    ap.add_argument("--K", type=int, default=None, help="override negative_control.K (declared in manifest)")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    from scfc import empirical as em
    label = cfg["label"]
    out = Path(cfg["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    workers = min(int(cfg["workers"]), 3) if cfg.get("cap_workers_at_3", True) else int(cfg["workers"])
    timings = []

    def tick(step, t0, **kw):
        timings.append(dict(step=step, seconds=time.time() - t0, **kw))
        print(f"[{label}] {step}: {time.time() - t0:.1f}s {kw}", flush=True)

    t0 = time.time()
    a, D, hp = geometry(cfg)
    sa = load_sa_axis(cfg, a.labels)
    subjects = {ds: resolve_subjects(ds, d["subjects"]) for ds, d in cfg["datasets"].items()}
    subjects, qc_dropped = apply_qc(cfg, subjects)
    print(f"[{label}] QC exclusions: {qc_dropped}", flush=True)
    fns = estimator_fns(cfg)
    est = list(fns)
    tick("setup", t0)

    t0 = time.time()
    surr, sinfo = build_spatial_nulls(cfg, a, D, sa, out, workers)
    tester = em.SpatialNullTester(sa, surr)
    tick("spatial_nulls", t0, **{k: v for k, v in sinfo.items() if k != "cache"},
         n_spin=int(cfg["spatial_nulls"]["n_spin"]), n_smash=int(cfg["spatial_nulls"]["n_smash"]))

    manifest = dict(label=label, qc_dropped=qc_dropped, config=cfg, config_path=str(args.config), git_commit=git_commit(Path(__file__).parents[1]),
                    started=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), subjects=subjects,
                    spatial_nulls=sinfo, workers=workers, K_override=args.K)
    real_maps = {}
    if args.only in ("real", "all"):
        sub_rows, grp_rows, node_rows, hd_rows = [], [], [], []
        for ds, subs in subjects.items():
            t0 = time.time()
            cons = [load_subject(ds, s, cfg["datasets"][ds], cfg["atlas"]) for s in subs]
            tick(f"load_{ds}", t0, n=len(cons))
            t0 = time.time()
            M, P, K = [], [], []
            for c in cons:
                v, p, k = subject_maps(c.sc, c.fc, D, hp, fns)
                M.append(v), P.append(p), K.append(k)
            M, P, K = np.stack(M, 1), np.stack(P, 1), np.stack(K)       # (E,S,N), (E,S,N), (S,N)
            real_maps[ds] = M
            tick(f"subject_maps_{ds}", t0, n=len(cons), per_subject=(time.time() - t0) / len(cons))
            for e, name in enumerate(est):
                for i, c in enumerate(cons):
                    sub_rows.append(pd.DataFrame(dict(
                        label=label, dataset=ds, subject=c.subject, estimator=name, node=np.arange(a.n),
                        node_label=a.labels, value=M[e, i], p_parametric=P[e, i],
                        p_parametric_status="parametric_uncertified" if name in PARAMETRIC_P else "not_defined",
                        k_sc=K[i])))
            t0 = time.time()
            rows, nodes = group_pipeline(M, est, cfg, tester, sa, seed_for(cfg["seeds"]["master"], ds, "boot"),
                                         int(cfg["group"].get("n_boot", 2000)))
            for r in rows:
                grp_rows.append(dict(label=label, dataset=ds, **r))
            for name, st in nodes.items():
                node_rows.append(pd.DataFrame(dict(label=label, dataset=ds, estimator=name, node=np.arange(a.n),
                                                   node_label=a.labels, network7=a.network7, sa_axis=sa,
                                                   group_mean=st["mean"], t=st["t"], p=st["p"], q_fdr=st["q"],
                                                   n_subjects=st["n"])))
            tick(f"group_{ds}", t0, n_boot=int(cfg["group"].get("n_boot", 2000)))
            t0 = time.time()
            hcfg = cfg.get("heldout_dr2", {}) or {}
            for inter in hcfg.get("interactions", ["full"]):
                for cen in hcfg.get("center", ["none"]):
                    for i, r in enumerate(em.heldout_delta_r2([c.sc for c in cons], [c.fc for c in cons], D, hp,
                                                              df=int(hcfg.get("df", 5)), interaction=inter,
                                                              center=cen)):
                        hd_rows.append(dict(label=label, dataset=ds, heldout_subject=cons[i].subject,
                                            interaction_requested=inter, **r))
            tick(f"heldout_dr2_{ds}", t0)
        pd.concat(sub_rows).to_csv(out / "subject_maps.csv", index=False)
        pd.DataFrame(grp_rows).to_csv(out / "group_sa.csv", index=False)
        pd.concat(node_rows).to_csv(out / "group_nodes.csv", index=False)
        pd.DataFrame(hd_rows).to_csv(out / "heldout_dr2.csv", index=False)
        np.savez_compressed(out / "real_maps.npz", estimators=np.array(est),
                            **{ds.replace("-", "_"): m for ds, m in real_maps.items()})

    if args.only in ("nc", "all", "subjp"):
        nc = cfg["negative_control"]
        K = int(args.K or nc["K"])
        kinds = list(nc["nulls"]) if args.only != "subjp" else ["weightperm"]
        if not real_maps and (out / "real_maps.npz").exists():
            z = np.load(out / "real_maps.npz")
            if list(z["estimators"]) != est:
                raise ValueError("real_maps.npz estimators differ from config")
            real_maps = {ds: z[ds.replace("-", "_")] for ds in subjects}
        tasks = [(ds, kind, rep) for kind in kinds for ds in subjects for rep in range(K)]
        t0 = time.time()
        rep_rows, diag_rows, nc_maps = [], [], {}
        tsum = {}
        with ProcessPoolExecutor(workers, initializer=_init_worker, initargs=(cfg, subjects)) as ex:
            for n_done, (ds, kind, rep, maps, diags, hd, dt) in enumerate(
                    ex.map(_nc_task, tasks, chunksize=1), 1):
                rows, _ = group_pipeline(maps.astype(float), est, cfg, tester, sa)
                for r in rows:
                    rep_rows.append(dict(label=label, dataset=ds, null=kind, rep=rep, **r, **hd))
                for d in diags:
                    diag_rows.append(dict(label=label, dataset=ds, null=kind, rep=rep, **d))
                if kind == "weightperm" and nc.get("subject_perm_p", True):
                    nc_maps.setdefault(ds, []).append(maps)
                tsum[(ds, kind)] = tsum.get((ds, kind), 0.0) + dt
                if n_done % 50 == 0:
                    print(f"[{label}] negative control {n_done}/{len(tasks)} {time.time() - t0:.0f}s", flush=True)
        for (ds, kind), s in tsum.items():
            timings.append(dict(step=f"nc_{kind}_{ds}", seconds=s, per_rep_worker_seconds=s / K, K=K,
                                n_subjects=len(subjects[ds])))
        tick("negative_control_wall", t0, K=K, n_tasks=len(tasks))
        reps = pd.DataFrame(rep_rows)
        sfx = "" if args.only != "subjp" else "_subjp_rerun"
        reps.to_csv(out / f"negative_control_reps{sfx}.csv", index=False)
        pd.DataFrame(diag_rows).to_csv(out / f"null_sc_diagnostics{sfx}.csv", index=False)
        # per-subject per-node permutation p (weight-permutation null; equal-tail, P = K)
        if nc_maps and real_maps:
            from scfc.nulls import perm_pvalue
            rows = []
            for ds, lst in nc_maps.items():
                null = np.stack(lst).astype(float)          # (K, E, S, N)
                obs = real_maps[ds]
                p = perm_pvalue(obs, null, "two")
                for e, name in enumerate(est):
                    for i, s in enumerate(subjects[ds]):
                        rows.append(pd.DataFrame(dict(label=label, dataset=ds, subject=s, estimator=name,
                                                      node=np.arange(a.n), value=obs[e, i],
                                                      null_mean=null[:, e, i].mean(0), null_sd=null[:, e, i].std(0),
                                                      p_weightperm=p[e, i], n_null=null.shape[0])))
            pd.concat(rows).to_csv(out / "subject_weightperm_p.csv", index=False)
        if args.only != "subjp":
            summarise_nc(reps, out, label, alpha=float(cfg.get("alpha", 0.05)))
    pd.DataFrame(timings).to_csv(out / f"timings_{args.only}.csv", index=False)
    manifest["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    (out / f"run_manifest_{args.only}.json").write_text(json.dumps(manifest, indent=1, default=str))


def summarise_nc(reps, out, label, alpha=0.05):
    from scfc.nulls import perm_pvalue
    g = pd.read_csv(out / "group_sa.csv") if (out / "group_sa.csv").exists() else None
    rows = []
    for (ds, kind, name), d in reps.groupby(["dataset", "null", "estimator"], sort=False):
        K = len(d)
        r = dict(label=label, dataset=ds, null=kind, estimator=name, K=K,
                 rho_mean=d["rho"].mean(), rho_sd=d["rho"].std(ddof=1),
                 rho_q025=d["rho"].quantile(0.025), rho_q975=d["rho"].quantile(0.975))
        for col in [c for c in d.columns if c.startswith("p_")]:
            rate = float((d[col] < alpha).mean())
            r[f"reject_{col[2:]}"] = rate
            r[f"reject_{col[2:]}_mcse"] = float(np.sqrt(rate * (1 - rate) / K))
        pcols = [c for c in d.columns if c.startswith("p_")]
        both = (d[pcols] < alpha).all(axis=1)
        r["reject_all_spatial"] = float(both.mean())
        r["any_node_fdr_rate"] = float((d["n_sig_fdr"] > 0).mean())
        r["n_sig_fdr_mean"] = float(d["n_sig_fdr"].mean())
        r["group_mean_mean"] = float(d["group_mean"].mean())
        for col in [c for c in d.columns if c.startswith("heldout_dr2_")]:
            r[col.replace("_mean", "_null_mean")] = float(d[col].mean())
        if g is not None:
            o = g[(g.dataset == ds) & (g.estimator == name)]
            if len(o):
                obs = float(o["rho"].iloc[0])
                r["rho_observed"] = obs
                r["p_observed_vs_nc"] = float(perm_pvalue(np.array([obs]), d["rho"].to_numpy()[:, None], "two")[0])
        rows.append(r)
    pd.DataFrame(rows).to_csv(out / "negative_control_summary.csv", index=False)


if __name__ == "__main__":
    sys.exit(main())

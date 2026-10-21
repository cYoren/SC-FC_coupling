#!/usr/bin/env python
"""Fetch the Schaefer-200 input files of the CONFIRMATORY subjects (or, with --exploration, of the
exploration subjects) through the firewall-checked scfc.io downloaders.

    # list what would be fetched (no network, no unlock needed, nothing written)
    python scripts/fetch_confirmatory.py --dry-run

    # real confirmatory fetch (only after the analysis plan is frozen)
    SCFC_CONFIRMATORY_UNLOCK=<frozen-plan identifier> \
        python scripts/fetch_confirmatory.py --accept-hcp-terms

    # exploration subjects (refuses if SCFC_CONFIRMATORY_UNLOCK is set)
    python scripts/fetch_confirmatory.py --exploration --accept-hcp-terms

Files per subject (exactly what scripts/run_empirical.py and scripts/qc_empirical.py read):
  MICA-MICs (OSF j532r, micapipe_MICs_v1.1.zip, HTTP-range extraction of single members):
    desc-sc, desc-edgeLength (dwinative), desc-fc, desc-timeseries (fsnative), desc-gd (fsnative midsurface)
    via scfc.io.mica.download_mica; and the four FSL eddy QC files fetched for the exploration subjects
    (dwi/eddy/dwi_post_eddy.eddy_{movement_rms,restricted_movement_rms,outlier_map,outlier_report};
    qc_empirical.py reads the first three for R4/R5 and the DWI-motion flag).
    scfc.io.mica has no eddy kind, so these are extracted by download_mica_eddy() below, which repeats the
    download_mica procedure (firewall check before any network I/O, single-member range read, sha256,
    provenance line).
  Domhof EBRAINS v1.1 (doi:10.25493/NVS8-XS5; 200-Schaefer17Networks.zip) via scfc.io.ebrains.download_domhof:
    Counts.csv, Lengths.csv, EmpCorrFC_concatenated.csv and the four runs REST1-LR/RL, REST2-LR/RL (QC flag F3).

Gates for a real (non-dry) confirmatory run, all checked before any network I/O:
  G1  SCFC_CONFIRMATORY_UNLOCK is set to a non-whitespace identifier (same rule as scfc.io.split.check_access);
  G2  the frozen analysis plan exists (--plan, default docs/analysis_plan_v1.md) and is not marked DRAFT;
  G3  the confirmatory config (--config) no longer carries the primary-estimator placeholder;
  G4  Domhof is fetched only when --accept-hcp-terms is given; accept_hcp_terms=True is passed to
      download_domhof only in that case (the HCP WU-Minn Open Access Data Use Terms must have been accepted
      by the person running the script).
The scfc.io downloaders apply the firewall again for every subject.

Outputs: data/confirmatory_sha256.csv (data/exploration_sha256.csv with --exploration), one row per file;
provenance lines in $SCFC_PROVENANCE_LOG (default here: data/provenance_confirmatory_downloads.jsonl).
Resumable: a file whose on-disk sha256 equals its recorded sha256 is not fetched again.
"""
from __future__ import annotations

import argparse
import csv
import datetime as _dt
import os
import sys
from pathlib import Path

DATASETS = ("mica-mics", "domhof-ebrains")
ATLAS = "schaefer200"
N = 200
MICA_KINDS = ("sc", "fc", "length", "gd", "timeseries")
EDDY_SUFFIXES = ("eddy_movement_rms", "eddy_restricted_movement_rms", "eddy_outlier_map",
                 "eddy_outlier_report")
DOMHOF_RUNS = ("concatenated", "REST1-LR", "REST1-RL", "REST2-LR", "REST2-RL")
PLACEHOLDER = "__SET_AFTER_BENCHMARK_V1_CERTIFICATION__"
CSV_FIELDS = ("time", "dataset", "subject", "partition", "kind", "member", "path", "bytes", "sha256",
              "crc32_zip", "unlock_id")


class FetchRefused(SystemExit):
    """Raised (exit status 2) when a gate fails; nothing has been downloaded at that point."""

    def __init__(self, msg: str):
        super().__init__(2)
        self.msg = msg

    def __str__(self):
        return self.msg


# --------------------------------------------------------------------------- #
# file plan (pure; no network)
# --------------------------------------------------------------------------- #
def eddy_member(subject: str, suffix: str) -> str:
    from scfc.io import mica
    sub = mica._norm_subject(subject)
    return f"{mica.ZIP_PREFIX}/sub-{sub}/ses-01/dwi/eddy/dwi_post_eddy.{suffix}"


def subjects_for(dataset: str, partition: str) -> list:
    from scfc.io import split
    return list(split.load_manifest()["datasets"][dataset][partition])


def plan_files(datasets, partition: str, mica_root: Path, domhof_root: Path) -> list:
    """Every file to fetch: dicts with dataset, subject, kind, member, path. No I/O beyond the manifest."""
    from scfc.io import mica, ebrains
    rows = []
    for ds in datasets:
        for s in subjects_for(ds, partition):
            if ds == "mica-mics":
                for k in MICA_KINDS:
                    m = mica.member_name(s, ATLAS, k)
                    rows.append(dict(dataset=ds, subject=s, kind=k, member=m,
                                     path=str(mica_root / m[len(mica.ZIP_PREFIX) + 1:])))
                for suf in EDDY_SUFFIXES:
                    m = eddy_member(s, suf)
                    rows.append(dict(dataset=ds, subject=s, kind=suf, member=m,
                                     path=str(mica_root / m[len(mica.ZIP_PREFIX) + 1:])))
            else:
                for role, m in ebrains.member_names(s, N, DOMHOF_RUNS).items():
                    rows.append(dict(dataset=ds, subject=s, kind=role, member=m, path=str(domhof_root / m)))
    return rows


# --------------------------------------------------------------------------- #
# sha256 ledger (resumability)
# --------------------------------------------------------------------------- #
def read_ledger(path: Path) -> dict:
    if not path.exists():
        return {}
    with open(path, newline="") as f:
        return {r["path"]: r for r in csv.DictReader(f)}


def append_ledger(path: Path, recs: list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS, extrasaction="ignore")
        if new:
            w.writeheader()
        for r in recs:
            w.writerow(r)
        f.flush()
        os.fsync(f.fileno())


def is_done(row: dict, ledger: dict) -> bool:
    from scfc import provenance
    p = Path(row["path"])
    rec = ledger.get(row["path"])
    return bool(rec) and p.exists() and provenance.sha256_file(p) == rec["sha256"]


# --------------------------------------------------------------------------- #
# gates
# --------------------------------------------------------------------------- #
def unlock_id():
    from scfc.io.split import UNLOCK_ENV
    return os.environ.get(UNLOCK_ENV, "").strip() or None


def check_gates(args) -> dict:
    """Return gate info; raise FetchRefused before any network I/O if a gate fails (real runs only)."""
    from scfc import provenance
    from scfc.io.split import UNLOCK_ENV
    info = {"unlock_id": unlock_id(), "plan_sha256": None}
    if args.exploration:
        if info["unlock_id"] is not None:
            raise FetchRefused(f"--exploration refuses to run while {UNLOCK_ENV} is set "
                               "(exploration runs must never carry the unlock).")
    else:
        if info["unlock_id"] is None:
            raise FetchRefused(f"Refused: {UNLOCK_ENV} is not set. Confirmatory files may be fetched only after "
                               "the analysis plan is frozen; set it to the frozen plan's identifier.")
        plan = Path(args.plan)
        if not plan.exists():
            raise FetchRefused(f"Refused: frozen analysis plan {plan} not found (the DRAFT does not count).")
        text = plan.read_text(encoding="utf-8")
        if "Status: DRAFT" in text or "DRAFT" in plan.name.upper():
            raise FetchRefused(f"Refused: {plan} is still marked DRAFT.")
        info["plan_sha256"] = provenance.sha256_file(plan)
        cfg = Path(args.config)
        if not cfg.exists() or PLACEHOLDER in cfg.read_text(encoding="utf-8"):
            raise FetchRefused(f"Refused: {cfg} is missing or still has primary_estimator = {PLACEHOLDER}.")
    if "domhof-ebrains" in args.datasets and not args.accept_hcp_terms:
        raise FetchRefused("Refused: Domhof EBRAINS files are covered by the HCP WU-Minn Open Access Data Use "
                           "Terms. Accept them, then pass --accept-hcp-terms (or use --datasets mica-mics).")
    return info


# --------------------------------------------------------------------------- #
# downloads
# --------------------------------------------------------------------------- #
def download_mica_eddy(subjects, dest, suffixes=EDDY_SUFFIXES, url=None) -> list:
    """Extract the FSL eddy QC files from the OSF zip; mirrors scfc.io.mica.download_mica."""
    from scfc import provenance
    from scfc.io import mica
    from scfc.io.split import check_access
    subjects = [mica._norm_subject(s) for s in subjects]
    decisions = {s: check_access(mica.DATASET, s) for s in subjects}   # raises before any network I/O
    f, zf = mica.open_remote_zip(url or mica.OSF_ZIP_URL)
    dest = Path(dest)
    out = []
    for s in subjects:
        for suf in suffixes:
            name = eddy_member(s, suf)
            info = zf.getinfo(name)
            target = dest / name[len(mica.ZIP_PREFIX) + 1:]
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info) as src, open(target, "wb") as dst:
                dst.write(src.read())
            rec = {"member": name, "path": str(target), "bytes": target.stat().st_size,
                   "sha256": provenance.sha256_file(target), "crc32_zip": f"{info.CRC:08x}"}
            provenance.log_event("download", dataset=mica.DATASET, subject=s, atlas=ATLAS, url=f.url,
                                 partition=decisions[s].partition, unlock_id=decisions[s].unlock_id,
                                 kind=suf, **rec)
            out.append(rec)
    return out


def _chunks(xs, k):
    for i in range(0, len(xs), k):
        yield xs[i:i + k]


def fetch(args, todo: list, ledger_path: Path, gate: dict, plan: list) -> int:
    from scfc.io import mica, ebrains
    from scfc.io.split import partition_of
    # look up over the whole plan: download_domhof also rewrites files of a subject that were already done
    by_path = {r["path"]: r for r in plan}
    n_done = 0

    def record(ds, recs):
        nonlocal n_done
        now = _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")
        rows = []
        for rec in recs:
            pr = by_path.get(rec["path"])
            if not pr:
                raise RuntimeError(f"downloader wrote a file outside the plan: {rec['path']}")
            subj = pr["subject"]
            rows.append(dict(time=now, dataset=ds, subject=subj, partition=partition_of(ds, subj),
                             kind=pr["kind"], unlock_id=gate["unlock_id"] or "", **rec))
        append_ledger(ledger_path, rows)
        n_done += len(rows)

    if "mica-mics" in args.datasets:
        rows = [r for r in todo if r["dataset"] == "mica-mics"]
        subs = sorted({r["subject"] for r in rows})
        for chunk in _chunks(subs, args.chunk):
            need = [r for r in rows if r["subject"] in chunk]
            # after an interruption the missing kinds can differ between subjects: group by them
            groups = {}
            for s in chunk:
                ks = tuple(k for k in MICA_KINDS if any(r["subject"] == s and r["kind"] == k for r in need))
                es = tuple(k for k in EDDY_SUFFIXES if any(r["subject"] == s and r["kind"] == k for r in need))
                groups.setdefault((ks, es), []).append(s)
            for (ks, es), ss in groups.items():
                if ks:
                    record("mica-mics", mica.download_mica(ss, ATLAS, dest=args.mica_root, kinds=ks))
                if es:
                    record("mica-mics", download_mica_eddy(ss, args.mica_root, suffixes=es))
    if "domhof-ebrains" in args.datasets:
        rows = [r for r in todo if r["dataset"] == "domhof-ebrains"]
        subs = sorted({r["subject"] for r in rows})
        for chunk in _chunks(subs, args.chunk):
            # download_domhof always writes Counts + Lengths + the requested runs (subject granularity)
            record("domhof-ebrains", ebrains.download_domhof(chunk, ATLAS, dest=args.domhof_root,
                                                             runs=DOMHOF_RUNS,
                                                             accept_hcp_terms=(args.accept_hcp_terms is True)))
    return n_done


# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true",
                    help="list files and their status; no network, no writes, no unlock needed")
    ap.add_argument("--exploration", action="store_true",
                    help="fetch the exploration subjects instead (refuses if the unlock is set)")
    ap.add_argument("--accept-hcp-terms", action="store_true",
                    help="assert that you have accepted the HCP WU-Minn Open Access Data Use Terms (Domhof)")
    ap.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    ap.add_argument("--mica-root", type=Path, default=Path("data/mica-mics"))
    ap.add_argument("--domhof-root", type=Path, default=Path("data/domhof-ebrains"))
    ap.add_argument("--ledger", type=Path, default=None,
                    help="sha256 CSV (default data/confirmatory_sha256.csv or data/exploration_sha256.csv)")
    ap.add_argument("--plan", type=Path, default=Path("docs/analysis_plan_v1.md"))
    ap.add_argument("--config", type=Path, default=Path("configs/empirical_confirmatory.yaml"))
    ap.add_argument("--chunk", type=int, default=5, help="subjects per remote-zip session")
    return ap


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    partition = "exploration" if args.exploration else "confirmatory"
    ledger_path = args.ledger or Path(f"data/{partition}_sha256.csv")
    plan = plan_files(args.datasets, partition, args.mica_root, args.domhof_root)
    if args.dry_run:
        ledger = read_ledger(ledger_path)
        # without the unlock, confirmatory files are never opened (not even hashed): status from the ledger only
        may_hash = args.exploration or unlock_id() is not None
        n_present = 0
        print("dataset\tsubject\tkind\tstatus\tmember\tpath")
        for r in plan:
            if may_hash:
                st = "done" if is_done(r, ledger) else "missing"
            else:
                st = "recorded-unverified" if r["path"] in ledger else "missing"
            n_present += st != "missing"
            print(f"{r['dataset']}\t{r['subject']}\t{r['kind']}\t{st}\t{r['member']}\t{r['path']}")
        subs = {d: len({r['subject'] for r in plan if r['dataset'] == d}) for d in args.datasets}
        print(f"# DRY RUN ({partition}): {len(plan)} files, {n_present} already recorded, subjects {subs}. "
              f"Unlock {'set' if unlock_id() else 'NOT set'}; HCP terms flag "
              f"{'given' if args.accept_hcp_terms else 'NOT given'}. Nothing was downloaded.", file=sys.stderr)
        return 0
    try:
        gate = check_gates(args)
    except FetchRefused as e:
        print(str(e), file=sys.stderr)
        raise
    # every gate passed: from here on the scfc.io downloaders re-check the firewall per subject
    os.environ.setdefault("SCFC_PROVENANCE_LOG", f"data/provenance_{partition}_downloads.jsonl")
    from scfc import provenance
    ledger = read_ledger(ledger_path)
    todo = [r for r in plan if not is_done(r, ledger)]
    provenance.log_event("fetch_start", script="scripts/fetch_confirmatory.py", partition=partition,
                         argv=list(argv) if argv is not None else sys.argv[1:], unlock_id=gate["unlock_id"],
                         plan=str(args.plan) if not args.exploration else None, plan_sha256=gate["plan_sha256"],
                         hcp_terms_asserted=bool(args.accept_hcp_terms), n_planned=len(plan), n_todo=len(todo))
    n = fetch(args, todo, ledger_path, gate, plan) if todo else 0
    ledger = read_ledger(ledger_path)
    missing = [r["path"] for r in plan if not is_done(r, ledger)]
    provenance.log_event("fetch_end", partition=partition, n_fetched=n, n_missing=len(missing))
    print(f"{partition}: fetched {n} files; {len(plan) - len(missing)}/{len(plan)} verified in {ledger_path}")
    return 0 if not missing else 1


if __name__ == "__main__":
    sys.exit(main())    # a failed gate raises FetchRefused, i.e. SystemExit(2)

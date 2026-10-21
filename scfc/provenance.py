"""Provenance: sha256 of inputs and an append-only JSONL log of every load/download.

Log location: environment variable ``SCFC_PROVENANCE_LOG`` if set, else
``./scfc_provenance.jsonl`` in the current working directory.
"""
from __future__ import annotations

import datetime as _dt
import getpass
import hashlib
import json
import os
import platform
from pathlib import Path

LOG_ENV = "SCFC_PROVENANCE_LOG"


def sha256_file(path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def log_path() -> Path:
    return Path(os.environ.get(LOG_ENV, "scfc_provenance.jsonl"))


def _now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")


def log_event(event: str, **fields) -> dict:
    from scfc import __version__
    rec = {"time": _now(), "event": event, "scfc_version": __version__,
           "python": platform.python_version()}
    try:
        rec["user"] = getpass.getuser()
    except Exception:  # pragma: no cover
        rec["user"] = None
    rec.update(fields)
    p = log_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a") as f:
        f.write(json.dumps(rec, default=str, sort_keys=True) + "\n")
    return rec


def read_log(path=None) -> list:
    p = Path(path) if path else log_path()
    if not p.exists():
        return []
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()]


def file_records(paths: dict) -> dict:
    """{role: path} -> {role: {path, sha256, bytes}}"""
    out = {}
    for role, p in paths.items():
        if p is None:
            continue
        out[role] = {"path": str(p), "sha256": sha256_file(p), "bytes": Path(p).stat().st_size}
    return out

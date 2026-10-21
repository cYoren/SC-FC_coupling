"""Exploration / confirmatory firewall.

The split is defined by a deterministic rule that was fixed (and the manifest
written) *before* any data beyond the verification files were downloaded.

Rule (``RULE_TEXT``): for each dataset the exploration set consists of the
subjects already opened during dataset verification (``SEED_SUBJECTS``) plus
the non-seed subjects with the lowest
``sha256(f"{dataset}:{subject}:scfc-split-v1")`` hex digest, until the set
holds ``N_EXPLORATION`` = 10 subjects. All other subjects are confirmatory.

String conventions entering the hash (fixed here; changing them changes the
split): dataset keys are ``"mica-mics"`` and ``"domhof-ebrains"``; MICA-MICs
subject IDs are written without the BIDS prefix (``"HC001"``); Domhof IDs are
the zero-padded folder names (``"000"``).

Access rule: :func:`check_access` raises :class:`FirewallError` for a
confirmatory subject unless the environment variable
``SCFC_CONFIRMATORY_UNLOCK`` holds a non-empty preregistration identifier.
"""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from importlib import resources
from pathlib import Path

SALT = "scfc-split-v1"
N_EXPLORATION = 10
UNLOCK_ENV = "SCFC_CONFIRMATORY_UNLOCK"

RULE_TEXT = (
    "For each dataset, exploration set = subjects already opened during dataset "
    "verification (mica-mics: HC001, HC002; domhof-ebrains: 000) plus the remaining "
    "subjects with the lowest sha256(f'{dataset}:{subject}:scfc-split-v1') hex digest "
    "(lexicographic on the lowercase hex string, equivalent to numeric order) until "
    "the set has 10 subjects; every other subject is confirmatory. Hash strings use "
    "dataset keys 'mica-mics' / 'domhof-ebrains', MICA subject IDs without the 'sub-' "
    "prefix (e.g. 'HC001') and Domhof zero-padded IDs (e.g. '000'). Confirmatory "
    "subjects may be loaded only when environment variable SCFC_CONFIRMATORY_UNLOCK "
    "is set to a non-empty preregistration identifier."
)

SEED_SUBJECTS: dict[str, tuple[str, ...]] = {
    "mica-mics": ("HC001", "HC002"),
    "domhof-ebrains": ("000",),
}


class FirewallError(PermissionError):
    """Raised when a confirmatory subject is requested without an unlock id."""


def subject_hash(dataset: str, subject: str) -> str:
    return hashlib.sha256(f"{dataset}:{subject}:{SALT}".encode("utf-8")).hexdigest()


def compute_split(dataset: str, subjects, seeds=None, n_exploration: int = N_EXPLORATION) -> dict:
    """Apply the rule. Pure function of (dataset, subjects, seeds, n)."""
    seeds = SEED_SUBJECTS[dataset] if seeds is None else tuple(seeds)
    subjects = sorted(set(subjects))
    missing = [s for s in seeds if s not in subjects]
    if missing:
        raise ValueError(f"seed subjects not in subject list: {missing}")
    if len(seeds) > n_exploration:
        raise ValueError("more seeds than exploration slots")
    hashes = {s: subject_hash(dataset, s) for s in subjects}
    rest = sorted((s for s in subjects if s not in seeds), key=lambda s: hashes[s])
    exploration = list(seeds) + rest[: n_exploration - len(seeds)]
    confirmatory = [s for s in subjects if s not in exploration]
    return {
        "dataset": dataset,
        "n_subjects": len(subjects),
        "seeds": list(seeds),
        "exploration": sorted(exploration),
        "confirmatory": confirmatory,
        "hashes": hashes,
    }


def build_manifest(subject_lists: dict, created: str, sources: dict) -> dict:
    return {
        "name": "scfc exploration/confirmatory split",
        "version": SALT,
        "created": created,
        "rule": RULE_TEXT,
        "n_exploration": N_EXPLORATION,
        "unlock_env": UNLOCK_ENV,
        "subject_list_sources": sources,
        "datasets": {d: compute_split(d, s) for d, s in subject_lists.items()},
    }


# --------------------------------------------------------------------------- #
# runtime access
# --------------------------------------------------------------------------- #
_MANIFEST_CACHE: dict | None = None


def manifest_path() -> Path:
    override = os.environ.get("SCFC_SPLIT_MANIFEST")
    if override:
        return Path(override)
    return Path(str(resources.files("scfc.data").joinpath("split_manifest.json")))


def load_manifest(verify: bool = True) -> dict:
    """Load the packaged manifest. With verify=True the rule is re-applied to the
    stored subject list and a mismatch raises (guards against hand edits)."""
    global _MANIFEST_CACHE
    override = bool(os.environ.get("SCFC_SPLIT_MANIFEST"))
    if _MANIFEST_CACHE is not None and not override:
        return _MANIFEST_CACHE
    man = json.loads(manifest_path().read_text())
    if verify:
        for d, rec in man["datasets"].items():
            subj = rec["exploration"] + rec["confirmatory"]
            re_ = compute_split(d, subj, tuple(rec["seeds"]), man["n_exploration"])
            if re_["exploration"] != rec["exploration"]:
                raise RuntimeError(f"split manifest for {d} does not match its rule")
    if not override:
        _MANIFEST_CACHE = man
    return man


@dataclass(frozen=True)
class AccessDecision:
    dataset: str
    subject: str
    partition: str           # "exploration" | "confirmatory"
    unlock_id: str | None


def partition_of(dataset: str, subject: str) -> str:
    man = load_manifest()
    if dataset not in man["datasets"]:
        raise KeyError(f"unknown dataset {dataset!r}; known: {list(man['datasets'])}")
    rec = man["datasets"][dataset]
    if subject in rec["exploration"]:
        return "exploration"
    if subject in rec["confirmatory"]:
        return "confirmatory"
    raise KeyError(f"subject {subject!r} not in the {dataset} subject list")


def exploration_subjects(dataset: str) -> list:
    return list(load_manifest()["datasets"][dataset]["exploration"])


def check_access(dataset: str, subject: str) -> AccessDecision:
    part = partition_of(dataset, subject)
    unlock = os.environ.get(UNLOCK_ENV, "").strip() or None
    if part == "confirmatory" and unlock is None:
        raise FirewallError(
            f"{dataset}:{subject} is in the confirmatory set. Set {UNLOCK_ENV} to the "
            f"preregistration identifier to load it.")
    return AccessDecision(dataset, subject, part, unlock)

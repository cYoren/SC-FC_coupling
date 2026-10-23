"""scripts/fetch_confirmatory.py: refusal gates, dry-run listing, resumable ledger.

No test touches the network (sockets and the remote-zip openers are patched to fail) and no test sets
SCFC_CONFIRMATORY_UNLOCK outside monkeypatch. Where a "real" run is exercised, the scfc.io downloaders are
replaced by fakes that write placeholder bytes into tmp_path.
"""
import csv
import importlib.util
import io
import socket
import zipfile
from pathlib import Path

import pytest

from scfc.io import ebrains, mica, split

spec = importlib.util.spec_from_file_location(
    "fetch_confirmatory", Path(__file__).parents[1] / "scripts" / "fetch_confirmatory.py")
fc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fc)

N_MICA_CONF, N_DOMHOF_CONF = 40, 190
PER_MICA, PER_DOMHOF = 5 + 4, 2 + 5


class NetworkUsed(AssertionError):
    pass


@pytest.fixture(autouse=True)
def no_network(monkeypatch, tmp_path):
    def boom(*a, **k):
        raise NetworkUsed("network access attempted")
    monkeypatch.setattr(socket.socket, "connect", boom)
    monkeypatch.setattr(mica, "open_remote_zip", boom)
    monkeypatch.setattr(ebrains, "open_remote_zip", boom)
    monkeypatch.chdir(tmp_path)
    yield


@pytest.fixture
def frozen(tmp_path):
    plan = tmp_path / "analysis_plan_v1.md"
    plan.write_text("# Frozen analysis plan v1\nStatus: FROZEN\n")
    cfg = tmp_path / "empirical_confirmatory.yaml"
    cfg.write_text("label: CONFIRMATORY\nprimary_estimator: gsfc_spline\n")
    return ["--plan", str(plan), "--config", str(cfg)]


def _roots(tmp_path):
    return ["--mica-root", str(tmp_path / "mica"), "--domhof-root", str(tmp_path / "domhof"),
            "--ledger", str(tmp_path / "ledger.csv")]


def _assert_nothing_written(tmp_path):
    assert not (tmp_path / "ledger.csv").exists()
    assert not (tmp_path / "mica").exists() and not (tmp_path / "domhof").exists()
    assert not (tmp_path / "prov.jsonl").exists()
    assert not (tmp_path / "data").exists()


# ----------------------------------------------------------------------------- refusal
@pytest.mark.parametrize("value", [None, "", "   ", "\t\n"])
def test_refuses_without_unlock(tmp_path, monkeypatch, frozen, value):
    if value is not None:
        monkeypatch.setenv(split.UNLOCK_ENV, value)
    with pytest.raises(fc.FetchRefused) as e:
        fc.main(["--accept-hcp-terms", *frozen, *_roots(tmp_path)])
    assert e.value.code == 2 and split.UNLOCK_ENV in str(e.value)
    _assert_nothing_written(tmp_path)


def test_refuses_without_frozen_plan(tmp_path, monkeypatch, frozen):
    monkeypatch.setenv(split.UNLOCK_ENV, "test-only-id")
    with pytest.raises(fc.FetchRefused, match="not found"):
        fc.main(["--accept-hcp-terms", "--plan", str(tmp_path / "nope.md"), "--config", frozen[3],
                 *_roots(tmp_path)])
    draft = tmp_path / "analysis_plan_v1.md"
    draft.write_text("# plan\nStatus: DRAFT. It becomes frozen when ...\n")
    with pytest.raises(fc.FetchRefused, match="DRAFT"):
        fc.main(["--accept-hcp-terms", "--plan", str(draft), "--config", frozen[3], *_roots(tmp_path)])
    # the repository's own draft must be refused as well
    repo_draft = Path(__file__).parents[1] / "docs" / "analysis_plan_v1_DRAFT.md"
    with pytest.raises(fc.FetchRefused, match="DRAFT"):
        fc.main(["--accept-hcp-terms", "--plan", str(repo_draft), "--config", frozen[3], *_roots(tmp_path)])
    _assert_nothing_written(tmp_path)


def test_refuses_with_placeholder_config(tmp_path, monkeypatch, frozen):
    monkeypatch.setenv(split.UNLOCK_ENV, "test-only-id")
    # the frozen repo config no longer carries the placeholder; the pre-freeze TEMPLATE does
    repo_cfg = Path(__file__).parents[1] / "configs" / "empirical_confirmatory_TEMPLATE.yaml"
    assert fc.PLACEHOLDER in repo_cfg.read_text()
    with pytest.raises(fc.FetchRefused, match="primary_estimator"):
        fc.main(["--accept-hcp-terms", "--plan", frozen[1], "--config", str(repo_cfg), *_roots(tmp_path)])
    _assert_nothing_written(tmp_path)


def test_refuses_domhof_without_hcp_flag(tmp_path, monkeypatch, frozen):
    monkeypatch.setenv(split.UNLOCK_ENV, "test-only-id")
    with pytest.raises(fc.FetchRefused, match="HCP"):
        fc.main([*frozen, *_roots(tmp_path)])
    with pytest.raises(fc.FetchRefused, match="HCP"):
        fc.main(["--datasets", "domhof-ebrains", *frozen, *_roots(tmp_path)])
    _assert_nothing_written(tmp_path)


def test_exploration_refuses_when_unlock_set(tmp_path, monkeypatch):
    monkeypatch.setenv(split.UNLOCK_ENV, "test-only-id")
    with pytest.raises(fc.FetchRefused, match="exploration"):
        fc.main(["--exploration", "--accept-hcp-terms", *_roots(tmp_path)])
    _assert_nothing_written(tmp_path)


def test_cli_exit_status_is_2(tmp_path):
    with pytest.raises(SystemExit) as e:
        fc.main(["--accept-hcp-terms", *_roots(tmp_path)])
    assert e.value.code == 2


# ----------------------------------------------------------------------------- dry run
def _dry(capsys, args):
    assert fc.main(["--dry-run", *args]) == 0
    out = capsys.readouterr()
    rows = [l.split("\t") for l in out.out.strip().splitlines()[1:]]
    return rows, out.err


def test_dry_run_lists_confirmatory_files_without_unlock(tmp_path, capsys):
    rows, err = _dry(capsys, _roots(tmp_path))
    assert len(rows) == N_MICA_CONF * PER_MICA + N_DOMHOF_CONF * PER_DOMHOF == 1690
    man = split.load_manifest()["datasets"]
    for ds, n in (("mica-mics", N_MICA_CONF), ("domhof-ebrains", N_DOMHOF_CONF)):
        subs = {r[1] for r in rows if r[0] == ds}
        assert subs == set(man[ds]["confirmatory"]) and len(subs) == n
        assert not subs & set(man[ds]["exploration"])
    assert all(r[3] == "missing" for r in rows)
    assert "NOT set" in err and "Nothing was downloaded" in err
    # members are exactly the loaders' names
    mica_members = {r[4] for r in rows if r[0] == "mica-mics"}
    assert mica.member_name("HC003", "schaefer200", "gd") in mica_members
    assert "micapipe/sub-HC003/ses-01/dwi/eddy/dwi_post_eddy.eddy_outlier_map" in mica_members
    dom = {r[4] for r in rows if r[0] == "domhof-ebrains" and r[1] == "001"}
    assert dom == set(ebrains.member_names("001", 200, fc.DOMHOF_RUNS).values())
    # paths are where the loaders / qc_empirical.py look
    p = {r[5] for r in rows if r[1] == "HC003"}
    assert str(tmp_path / "mica" / "sub-HC003/ses-01/dwi/eddy/dwi_post_eddy.eddy_restricted_movement_rms") in p
    _assert_nothing_written(tmp_path)


def test_dry_run_exploration_and_dataset_filter(tmp_path, capsys):
    rows, _ = _dry(capsys, ["--exploration", *_roots(tmp_path)])
    assert len(rows) == 10 * PER_MICA + 10 * PER_DOMHOF
    assert {r[1] for r in rows if r[0] == "mica-mics"} == set(split.exploration_subjects("mica-mics"))
    rows, _ = _dry(capsys, ["--datasets", "mica-mics", *_roots(tmp_path)])
    assert {r[0] for r in rows} == {"mica-mics"} and len(rows) == N_MICA_CONF * PER_MICA


def test_dry_run_never_opens_confirmatory_files_without_unlock(tmp_path, capsys, monkeypatch):
    target = tmp_path / "mica" / "sub-HC003/ses-01/dwi/sub-HC003_ses-01_space-dwinative_atlas-schaefer200_desc-sc.txt"
    target.parent.mkdir(parents=True)
    target.write_bytes(b"placeholder")
    fc.append_ledger(tmp_path / "ledger.csv", [dict(path=str(target), sha256="0" * 64)])
    from scfc import provenance

    def no_hash(*a, **k):
        raise AssertionError("confirmatory file opened without unlock")
    monkeypatch.setattr(provenance, "sha256_file", no_hash)
    rows, _ = _dry(capsys, _roots(tmp_path))
    st = {r[5]: r[3] for r in rows}
    assert st[str(target)] == "recorded-unverified"


# ----------------------------------------------------------------------------- fake real run
def _fake_downloaders(monkeypatch, calls):
    from scfc import provenance

    def fake_mica(subjects, atlas="schaefer200", dest="data/mica-mics", kinds=fc.MICA_KINDS, url=None):
        calls["mica"].append((tuple(subjects), tuple(kinds)))
        out = []
        for s in subjects:
            split.check_access("mica-mics", s)
            for k in kinds:
                name = mica.member_name(s, atlas, k)
                t = Path(dest) / name[len(mica.ZIP_PREFIX) + 1:]
                t.parent.mkdir(parents=True, exist_ok=True)
                t.write_bytes(f"{s}{k}".encode())
                out.append(dict(member=name, path=str(t), bytes=t.stat().st_size,
                                sha256=provenance.sha256_file(t), crc32_zip="0"))
        return out

    def fake_domhof(subjects, atlas="schaefer200", dest="data/domhof-ebrains", runs=ebrains.RUNS,
                    accept_hcp_terms=False, bucket=None):
        calls["domhof"].append((tuple(subjects), tuple(runs), accept_hcp_terms))
        if accept_hcp_terms is not True:
            raise ebrains.HCPTermsNotAccepted("fake")
        out = []
        for s in subjects:
            split.check_access("domhof-ebrains", s)
            for role, name in ebrains.member_names(s, 200, runs).items():
                t = Path(dest) / name
                t.parent.mkdir(parents=True, exist_ok=True)
                t.write_bytes(f"{s}{role}".encode())
                out.append(dict(member=name, path=str(t), bytes=t.stat().st_size,
                                sha256=provenance.sha256_file(t), crc32_zip="0"))
        return out

    class FakeRemote:
        url = "https://example.invalid/fake.zip"

    def fake_zip(url):
        calls["zip"] += 1
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as z:
            for s in split.load_manifest()["datasets"]["mica-mics"]["confirmatory"]:
                for suf in fc.EDDY_SUFFIXES:
                    z.writestr(fc.eddy_member(s, suf), f"0 0\n{s}{suf}\n")
        return FakeRemote(), zipfile.ZipFile(io.BytesIO(buf.getvalue()))

    monkeypatch.setattr(mica, "download_mica", fake_mica)
    monkeypatch.setattr(ebrains, "download_domhof", fake_domhof)
    monkeypatch.setattr(mica, "open_remote_zip", fake_zip)


def test_fake_run_ledger_hcp_flag_and_resume(tmp_path, monkeypatch, frozen):
    monkeypatch.setenv(split.UNLOCK_ENV, "test-only-id")
    calls = {"mica": [], "domhof": [], "zip": 0}
    _fake_downloaders(monkeypatch, calls)
    args = ["--accept-hcp-terms", *frozen, *_roots(tmp_path)]
    assert fc.main(args) == 0
    assert calls["domhof"] and all(c[2] is True for c in calls["domhof"])
    assert all(c[1] == fc.DOMHOF_RUNS for c in calls["domhof"])
    with open(tmp_path / "ledger.csv", newline="") as f:
        led = list(csv.DictReader(f))
    assert len(led) == 1690 and len({r["path"] for r in led}) == 1690
    assert {r["partition"] for r in led} == {"confirmatory"} and {r["unlock_id"] for r in led} == {"test-only-id"}
    assert all(len(r["sha256"]) == 64 for r in led)
    log = (tmp_path / "prov.jsonl").read_text()
    assert '"fetch_start"' in log and '"fetch_end"' in log and '"hcp_terms_asserted": true' in log
    # resume: nothing left to do
    calls.update(mica=[], domhof=[], zip=0)
    assert fc.main(args) == 0
    assert calls == {"mica": [], "domhof": [], "zip": 0}
    # a corrupted MICA eddy file and a deleted Domhof run are fetched again, nothing else
    bad = tmp_path / "mica" / "sub-HC004/ses-01/dwi/eddy/dwi_post_eddy.eddy_outlier_map"
    bad.write_bytes(b"truncated")
    (tmp_path / "domhof" / "200-Schaefer17Networks/2FunctionalConnectivity/002/EmpCorrFC_REST2-RL.csv").unlink()
    assert fc.main(args) == 0
    assert calls["mica"] == [] and calls["zip"] == 1
    assert [c[0] for c in calls["domhof"]] == [("002",)]


def test_fake_run_mica_only_needs_no_hcp_flag(tmp_path, monkeypatch, frozen):
    monkeypatch.setenv(split.UNLOCK_ENV, "test-only-id")
    calls = {"mica": [], "domhof": [], "zip": 0}
    _fake_downloaders(monkeypatch, calls)
    assert fc.main(["--datasets", "mica-mics", *frozen, *_roots(tmp_path)]) == 0
    assert calls["domhof"] == [] and calls["mica"]
    assert sum(len(s) for s, _ in calls["mica"]) == N_MICA_CONF

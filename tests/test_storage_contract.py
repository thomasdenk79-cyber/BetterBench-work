"""Storage contract v2: Run-ID, immutable run-dir, atomic create-new,
append-only flock index, provenance fields, --comment roundtrip and recovery."""
from __future__ import annotations

import hashlib
import json
import multiprocessing as mp
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import pytest

from betterbench import cli, storage
from betterbench.cli import main

FAST = {"warmup": 0, "runs_per_category": 1,
        "concurrency_levels": [1], "concurrency_requests": 1,
        "prefill_depths": [200], "prefill_runs": 1, "prefill_warmup": 0}


def _index_worker(root: str, worker: int, count: int) -> None:
    for i in range(count):
        storage.append_index(
            {"event": "test", "worker": worker, "n": i, "run_id": f"{worker}-{i}"},
            root=root)


def _run_dir(home: Path) -> Path:
    return next(p for p in (home / "results").iterdir() if p.is_dir())


def _run_prefill(server, home: Path, monkeypatch, *flags):
    monkeypatch.setenv("BETTERBENCH_HOME", str(home))
    home.mkdir(parents=True, exist_ok=True)
    cfg = home / "cfg.json"
    cfg.write_text(json.dumps(FAST))
    main(["run", "--endpoint", server(), "--model", "mock",
          "--config", str(cfg), "--prefill", *flags])


def test_berlin_run_id_and_dst_offsets():
    winter = datetime(2026, 1, 15, 11, 0, tzinfo=timezone.utc)
    summer = datetime(2026, 7, 15, 11, 0, tzinfo=timezone.utc)
    rid_w = storage.make_run_id("mock", now=winter, nonce="n")
    rid_s = storage.make_run_id("mock", now=summer, nonce="n")
    assert rid_w.startswith("20260115-120000+0100-mock-")
    assert rid_s.startswith("20260715-130000+0200-mock-")
    assert storage.berlin_iso(winter).startswith("2026-01-15T12:00:00+01:00")
    assert storage.berlin_iso(summer).startswith("2026-07-15T13:00:00+02:00")
    # hash12 is deterministic for the frozen seed and changes with the nonce
    assert storage.make_run_id("mock", now=winter, nonce="n") == rid_w
    assert storage.make_run_id("mock", now=winter, nonce="n2") != rid_w
    tail = rid_w.rsplit("-", 1)[1]
    assert len(tail) == 12 and int(tail, 16) >= 0


def test_existing_run_id_is_a_hard_error_and_never_overwritten(tmp_path):
    now = datetime(2026, 1, 15, 11, 0, tzinfo=timezone.utc)
    d, run_id = storage.allocate_results_run(
        "mock", now=now, nonce="fixed", root=tmp_path)
    marker = d / "report.json"
    marker.write_text("old run")
    with pytest.raises(FileExistsError):
        storage.create_run_dir(run_id, root=tmp_path)
    with pytest.raises(FileExistsError):
        storage.allocate_results_run(
            "mock", now=now, nonce="fixed", root=tmp_path)
    assert marker.read_text() == "old run"


def test_write_run_bundle_crash_mid_write_marks_partial_and_keeps_old_run(
        tmp_path, monkeypatch):
    now = datetime(2026, 1, 15, 11, 0, tzinfo=timezone.utc)
    old_dir, old_id = storage.allocate_results_run(
        "old", now=now, nonce="old", root=tmp_path)
    old_prov = storage.build_provenance(
        old_id, model="old", endpoint="http://x/v1", argv=["run"],
        comment="old", gpu_snapshot_start={"available": False, "reason": "none"},
        gpu_snapshot_end={"available": False, "reason": "none"}, now=now)
    storage.write_run_bundle(
        old_dir, report={"schema": 3}, markdown="# old\n", provenance=old_prov)
    before = {p.name: p.read_bytes() for p in old_dir.iterdir()}

    new_dir, new_id = storage.allocate_results_run(
        "new", now=now, nonce="new", root=tmp_path)
    storage.index_started(tmp_path, run_id=new_id, model="new",
                          binary_sha256=None, pack_sha256=None,
                          comment="new", now=now)
    calls = {"n": 0}
    real_create = storage.atomic_create

    def failing_create(path, data, mode=0o600):
        calls["n"] += 1
        if calls["n"] == 2:              # report.md write dies
            raise OSError("simulated crash mid-write")
        return real_create(path, data, mode=mode)

    monkeypatch.setattr(storage, "atomic_create", failing_create)
    prov = storage.build_provenance(
        new_id, model="new", endpoint="http://x/v1", argv=["run"],
        comment="new", gpu_snapshot_start={"available": False, "reason": "none"},
        gpu_snapshot_end={"available": False, "reason": "none"}, now=now)
    with pytest.raises(OSError, match="simulated crash"):
        storage.write_run_bundle(
            new_dir, report={"schema": 3}, markdown="# new\n", provenance=prov)
    assert (new_dir / "report.json").exists()
    assert not (new_dir / "report.md").exists()
    assert not (new_dir / "provenance.json").exists()
    assert {p.name: p.read_bytes() for p in old_dir.iterdir()} == before

    # Next run recovers the orphaned started entry as partial, never deletes it.
    result = storage.recover_orphans(root=tmp_path, stale_after_s=0, now=now)
    assert any(r["run_id"] == new_id and r["status"] == "partial"
               for r in result["recovered"])
    rec = json.loads((new_dir / "recovery.json").read_text())
    assert rec["status"] == "partial"
    events, warnings = storage.read_index(tmp_path)
    assert warnings == []
    assert any(e.get("event") == "recovered" and e.get("run_id") == new_id
               and e.get("status") == "partial" for e in events)


def test_stale_tmp_residue_is_marked_orphan_not_deleted(tmp_path):
    root = tmp_path / "results"
    root.mkdir()
    p = root / ".report.json.123.abcd.tmp"
    p.write_text("partial bytes")
    old = 1_000_000.0
    os.utime(p, (old, old))
    marked = storage.mark_orphan_temps(root, age_s=60,
                                       now=datetime(2026, 1, 1, tzinfo=timezone.utc))
    assert marked and marked[0]["from"].endswith(".tmp")
    orphan = root / (p.name + ".orphan")
    assert orphan.exists() and orphan.read_text() == "partial bytes"
    assert not p.exists()
    # fresh temp files belong to active writers and are left alone
    fresh = root / ".fresh.tmp"
    fresh.write_text("active")
    assert storage.mark_orphan_temps(root, age_s=60) == []


def test_index_flock_parallel_processes_append_complete_lines(tmp_path):
    root = tmp_path / "results"
    workers, count = 4, 20
    ctx = mp.get_context("fork")
    procs = [ctx.Process(target=_index_worker, args=(str(root), w, count))
             for w in range(workers)]
    for p in procs:
        p.start()
    for p in procs:
        p.join(timeout=20)
        assert p.exitcode == 0
    events, warnings = storage.read_index(root)
    assert warnings == []
    assert len(events) == workers * count
    # append-only: the earlier bytes are an exact prefix after another append
    before = (root / storage.INDEX_FILENAME).read_bytes()
    storage.append_index({"event": "after"}, root=root)
    after = (root / storage.INDEX_FILENAME).read_bytes()
    assert after.startswith(before)
    assert len(after.splitlines()) == workers * count + 1


def test_index_incomplete_last_line_warns_and_is_ignored(tmp_path):
    root = tmp_path / "results"
    storage.append_index({"event": "started", "run_id": "r1"}, root=root)
    with open(root / storage.INDEX_FILENAME, "ab") as f:
        f.write(b'{"event":"incomplete"')
    events, warnings = storage.read_index(root)
    assert len(events) == 1
    assert any("incomplete last line" in w for w in warnings)


def test_comment_roundtrip_keys_power_log_and_provenance(server, tmp_path,
                                                         monkeypatch):
    home = tmp_path / "bb"
    comment = ("url:https://example.test/x repo:org/repo branch:pr-1228 "
               "commit:abc1234 patch:PR1228 free text stays primary")
    log = tmp_path / "power.log"
    log.write_bytes(b"W,12.3\nW,14.5\n")
    _run_prefill(server, home, monkeypatch, "--comment", comment,
                 "--baseline-ref", "run-baseline-7",
                 "--binary-sha256", "b" * 64, "--pack-sha256", "c" * 64,
                 "--power-log", str(log))
    d = _run_dir(home)
    report = json.loads((d / "report.json").read_text())
    prov = json.loads((d / "provenance.json").read_text())
    md = (d / "report.md").read_text()
    html = (d / "report.html").read_text()
    events, warnings = storage.read_index(home / "results")
    assert warnings == []

    expected_keys = {"url": "https://example.test/x", "repo": "org/repo",
                     "branch": "pr-1228", "commit": "abc1234",
                     "patch": "PR1228"}
    assert prov["comment"] == comment
    assert prov["comment_keys"] == expected_keys
    assert report["comment"] == comment
    assert report["comment_keys"] == expected_keys
    assert f"- **comment**: {comment}" in md
    assert comment in html
    started = next(e for e in events if e["event"] == "started")
    finished = next(e for e in events if e["event"] == "finished")
    assert started["comment"] == comment and started["comment_keys"] == expected_keys
    assert finished["comment"] == comment and finished["comment_keys"] == expected_keys

    # mandatory provenance fields and schema_version/clock_id binding
    assert storage.validate_provenance(prov) == []
    assert prov["schema_version"] == 4
    assert prov["binary_sha256"] == "b" * 64 and prov["binary_sha256_reason"] is None
    assert prov["pack_sha256"] == "c" * 64 and prov["pack_sha256_reason"] is None
    assert prov["baseline_ref"] == "run-baseline-7"
    assert "--comment" in prov["flags"] and comment in prov["flags"]
    assert prov["host"] and prov["betterbench_version"]
    assert prov["gpu"]["client_local"]["source"] == "client_local"
    assert prov["measurement_schema"]["clock_id"] == prov["clock_id"]
    assert prov["measurement_schema"]["schema_version"] == prov["schema_version"]
    assert prov["measurement_ids"]["run_id"] == prov["run_id"] == d.name
    assert prov["client_gpu_snapshot"]["start"] and prov["client_gpu_snapshot"]["end"]
    assert prov["server_gpu_snapshot"]["start"] is None
    assert prov["server_gpu_snapshot"]["end"] is None
    assert prov["server_gpu_snapshot"]["reason"] == "server_gpu_not_queried"
    assert prov["status"] == "complete"

    # power log copied into raw/ with digest, ref points at the copy
    ref = json.loads((d / "power-log-ref.json").read_text())
    assert ref["status"] == "copied" and ref["copy"] == "raw/power.log"
    copy = d / ref["copy"]
    assert copy.read_bytes() == log.read_bytes()
    assert ref["sha256"] == hashlib.sha256(log.read_bytes()).hexdigest()
    assert prov["artifacts"]["raw/power.log"]["sha256"] == ref["sha256"]


def test_empty_comment_warns_visibly_and_keeps_raw_value(server, tmp_path,
                                                         monkeypatch):
    home = tmp_path / "bb"
    raw = "   "
    _run_prefill(server, home, monkeypatch, "--comment", raw)
    d = _run_dir(home)
    prov = json.loads((d / "provenance.json").read_text())
    md = (d / "report.md").read_text()
    html = (d / "report.html").read_text()
    assert prov["comment"] == raw                 # raw value unchanged
    assert prov["comment_missing"] is True
    assert prov["comment_warning"] == "kein Kommentar angegeben"
    assert "kein Kommentar angegeben" in md
    assert "kein Kommentar angegeben" in html
    report = json.loads((d / "report.json").read_text())
    assert report["comment"] == raw
    assert report["comment_warning"] == "kein Kommentar angegeben"


def test_missing_comment_warns_and_is_not_invented(server, tmp_path, monkeypatch):
    home = tmp_path / "bb"
    _run_prefill(server, home, monkeypatch)
    d = _run_dir(home)
    prov = json.loads((d / "provenance.json").read_text())
    assert prov["comment"] is None and prov["comment_keys"] == {}
    assert "kein Kommentar angegeben" in (d / "report.md").read_text()
    assert "kein Kommentar angegeben" in (d / "report.html").read_text()


def test_gpu_snapshot_null_path_has_reason(monkeypatch, tmp_path):
    def no_smi(*a, **k):
        raise FileNotFoundError("nvidia-smi not installed")

    monkeypatch.setattr(storage.subprocess, "run", no_smi)
    snap = storage.capture_client_gpu_snapshot()
    assert snap["available"] is False
    assert snap["gpus"] is None
    assert "nvidia-smi unavailable" in snap["reason"]
    assert snap["label"] == "alle GPUs des Clients, ungepinnt"
    assert snap["pinned"] is False and snap["gpu_indices"] is None
    prov = storage.build_provenance(
        "r1", model="m", endpoint="http://x", argv=["run"],
        comment=None, gpu_snapshot_start=snap, gpu_snapshot_end=snap)
    assert prov["client_gpu_snapshot"]["start"]["available"] is False
    assert storage.validate_provenance(prov) == []


class _FakeSmi:
    def __init__(self, stdout):
        self.stdout = stdout
        self.returncode = 0
        self.stderr = ""


_SMI_TWO_GPUS = "0, 10, 1800, 50.5, 55, 1000\n1, 90, 2400, 120.0, 70, 4000\n"


def test_client_snapshot_unpinned_and_pinned_labels(monkeypatch):
    monkeypatch.setattr(storage.subprocess, "run",
                        lambda *a, **k: _FakeSmi(_SMI_TWO_GPUS))
    all_snap = storage.capture_client_gpu_snapshot()
    assert all_snap["available"] is True
    assert all_snap["scope"] == "client_local"
    assert all_snap["pinned"] is False
    assert all_snap["gpu_indices"] is None
    assert all_snap["label"] == "alle GPUs des Clients, ungepinnt"
    assert [g["index"] for g in all_snap["gpus"]] == [0, 1]
    assert all_snap["gpus"][1]["power_draw_w"] == 120.0
    assert all_snap["gpus"][1]["clocks_sm_mhz"] == 2400

    pinned = storage.capture_client_gpu_snapshot(gpu_indices=[1])
    assert pinned["available"] is True
    assert pinned["pinned"] is True and pinned["gpu_indices"] == [1]
    assert "1" in pinned["label"]
    assert [g["index"] for g in pinned["gpus"]] == [1]
    missing = storage.capture_client_gpu_snapshot(gpu_indices=[7])
    assert missing["available"] is False and missing["gpus"] is None
    assert "not present" in missing["reason"]


def test_remote_endpoint_keeps_server_snapshot_null_and_labels_client(monkeypatch):
    monkeypatch.setattr(storage.subprocess, "run",
                        lambda *a, **k: _FakeSmi(_SMI_TWO_GPUS))
    snap = storage.capture_client_gpu_snapshot()
    prov = storage.build_provenance(
        "r1", model="m", endpoint="http://192.0.2.10:8080/v1",
        argv=["run"], comment="remote", gpu_snapshot_start=snap,
        gpu_snapshot_end=snap)
    assert prov["endpoint_scope"] == "remote"
    assert prov["client_gpu_snapshot"]["start"]["scope"] == "client_local"
    assert prov["client_gpu_snapshot"]["start"]["label"] == (
        "alle GPUs des Clients, ungepinnt")
    assert prov["server_gpu_snapshot"] == {
        "scope": "server", "start": None, "end": None, "available": False,
        "reason": "server_gpu_not_queried"}
    assert storage.validate_provenance(prov) == []


def test_local_run_gpu_snapshot_pinned_via_cli(server, tmp_path, monkeypatch):
    home = tmp_path / "bb"
    calls = []

    def fake_capture(now=None, *, gpu_indices=None):
        calls.append(gpu_indices)
        return {"scope": "client_local",
                "label": storage._client_snapshot_label(gpu_indices),
                "pinned": bool(gpu_indices), "gpu_indices": gpu_indices,
                "available": False, "source": "nvidia-smi",
                "captured_at": "2026-01-01T00:00:00+01:00",
                "reason": "test fixture", "gpus": None}

    monkeypatch.setattr(storage, "capture_client_gpu_snapshot", fake_capture)
    _run_prefill(server, home, monkeypatch, "--client-gpu-index", "0")
    d = _run_dir(home)
    prov = json.loads((d / "provenance.json").read_text())
    assert calls and all(c == [0] for c in calls)
    assert prov["endpoint_scope"] == "local"
    client = prov["client_gpu_snapshot"]
    assert client["start"]["pinned"] is True
    assert client["start"]["gpu_indices"] == [0]
    assert "0" in client["start"]["label"]
    assert prov["server_gpu_snapshot"]["start"] is None
    assert prov["server_gpu_snapshot"]["reason"] == "server_gpu_not_queried"
    assert storage.validate_provenance(prov) == []


def test_legacy_v2_gpu_snapshot_without_split_remains_readable(monkeypatch):
    old_snap = {"available": False, "reason": "legacy no gpu", "gpus": None}
    prov = storage.build_provenance(
        "old-run", model="m", endpoint="http://127.0.0.1:8080/v1",
        argv=["run"], comment=None, gpu_snapshot_start=old_snap,
        gpu_snapshot_end=old_snap)
    # recreate a pre-split v2 provenance: old gpu_snapshot only
    prov.pop("client_gpu_snapshot")
    prov.pop("server_gpu_snapshot")
    prov["gpu_snapshot"] = {"start": old_snap, "end": old_snap}
    assert storage.validate_provenance(prov) == []
    view = storage.gpu_snapshots_view(prov)
    assert view["legacy"] is True
    assert view["client_gpu_snapshot"]["start"] == old_snap
    assert view["server_gpu_snapshot"]["reason"] == "server_gpu_not_queried"


def test_provenance_null_hashes_need_reason():
    prov = storage.build_provenance(
        "r1", model="m", endpoint="http://x", argv=["run"], comment=None,
        gpu_snapshot_start={"available": False, "reason": "no gpu"},
        gpu_snapshot_end={"available": False, "reason": "no gpu"})
    assert prov["binary_sha256"] is None and prov["binary_sha256_reason"]
    assert prov["pack_sha256"] is None and prov["pack_sha256_reason"]
    assert prov["baseline_ref"] is None
    prov_bad = dict(prov, binary_sha256=None, binary_sha256_reason=None)
    assert any("binary_sha256" in i for i in storage.validate_provenance(prov_bad))


def test_abort_writes_partial_report_with_reason(server, tmp_path, monkeypatch):
    home = tmp_path / "bb"
    monkeypatch.setenv("BETTERBENCH_HOME", str(home))
    home.mkdir()
    cfg = home / "cfg.json"
    cfg.write_text(json.dumps({**FAST, "run_prefill": False,
                               "run_concurrency": False}))
    monkeypatch.setattr(cli, "single_stream",
                        lambda *a, **k: (_ for _ in ()).throw(
                            RuntimeError("measurement exploded")))
    with pytest.raises(RuntimeError, match="measurement exploded"):
        main(["run", "--endpoint", server(), "--model", "mock",
              "--config", str(cfg), "--decode", "--comment", "partial test"])
    d = _run_dir(home)
    report = json.loads((d / "report.json").read_text())
    prov = json.loads((d / "provenance.json").read_text())
    assert report["status"] == "partial"
    assert "measurement exploded" in report["partial_reason"]
    assert prov["status"] == "partial"
    assert "measurement exploded" in prov["reason"]
    assert "PARTIAL" in (d / "report.md").read_text()
    events, _ = storage.read_index(home / "results")
    fin = next(e for e in events if e["event"] == "finished")
    assert fin["status"] == "partial" and "measurement exploded" in fin["reason"]


def test_ab_default_run_has_comment_header_and_index_entry(server, tmp_path,
                                                           monkeypatch):
    home = tmp_path / "bb"
    monkeypatch.setenv("BETTERBENCH_HOME", str(home))
    home.mkdir()
    cfg = home / "cfg.json"
    cfg.write_text(json.dumps({"warmup": 0, "ab_min_pairs": 1,
                               "ab_max_pairs": 2}))
    comment = "repo:org/repo commit:abc1234 A/B check"
    main(["ab", "--endpoint-a", server(), "--endpoint-b", server(),
          "--model", "mock", "--config", str(cfg), "--comment", comment])
    d = _run_dir(home)
    prov = json.loads((d / "provenance.json").read_text())
    md = (d / "report.md").read_text()
    assert prov["comment"] == comment
    assert prov["comment_keys"] == {"repo": "org/repo", "commit": "abc1234"}
    assert f"- **comment**: {comment}" in md
    events, _ = storage.read_index(home / "results")
    started = next(e for e in events if e["event"] == "started")
    assert started["comment"] == comment
    assert started["comment_keys"] == prov["comment_keys"]


def test_foreign_top_level_schema_version_is_rejected():
    from betterbench.report import render_markdown
    with pytest.raises(ValueError, match="unsupported measurement schema_version"):
        render_markdown({"schema_version": 999, "schema": 3, "env": {},
                         "config": {}, "single_stream": {}})

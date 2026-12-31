"""B2: guest server-meta generator, provenance server.* wiring, concurrency gate."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from betterbench import storage
from betterbench.cli import main
from betterbench.cli import _load_server_meta
from betterbench.machine import (SERVER_FIELDS, collect_machine,
                                 concurrency_gate_issues, server_block)

REPO = Path(__file__).resolve().parents[1]
GENERATOR = REPO / "tools" / "g2" / "emit_guest_server_meta.py"
FIXTURE = REPO / "tests" / "data" / "guest_server_meta_fixture.json"
CHECKER = Path("/srv/luni-repos/luni-base/scripts/bench/check_cell_provenance.py")

FAST_PREFILL = {
    "warmup": 0, "runs_per_category": 1,
    "run_single_stream": False, "run_concurrency": False,
    "prefill_depths": [200], "prefill_runs": 1, "prefill_warmup": 0,
    "system_sampling": False,
}


def _emit(tmp_path: Path, fixture: Path = FIXTURE,
          tsv_name: str = "cell.meta.tsv"):
    out = tmp_path / "server-meta.json"
    tsv = tmp_path / tsv_name
    proc = subprocess.run(
        [sys.executable, str(GENERATOR), "--from-fixture", str(fixture),
         "--out", str(out), "--meta-tsv", str(tsv)],
        capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    return out, tsv, json.loads(out.read_text())


def _run_dir(home: Path) -> Path:
    return next(p for p in (home / "results").iterdir() if p.is_dir())


def test_generator_fixture_fields_and_config_gate(tmp_path):
    out, tsv, doc = _emit(tmp_path)
    assert doc["meta_schema"] == "guest-server-meta/1"
    assert doc["gpu_uuid"] == [
        "GPU-780d3589-9811-40ec-db66-93a9146697f3",
        "GPU-0b9d76fe-7b25-d7af-6165-babbeb1ef35b"]
    assert doc["gpu_bdf"][0] == "00000000:08:00.0"
    assert doc["gpu_power_limit_w"][0] == 450.0
    assert doc["gpu_power_draw_w"][0] == 212.0
    assert doc["gpu_vram_used_mib"][0] == 21234.0
    assert doc["gpu_vram_total_mib"][0] == 97887.0
    assert doc["gpu_sm_clock_mhz"][0] == 1800.0
    assert doc["cpu_model"] == "Intel(R) Xeon(R) w9-3595X"
    assert "loadavg_1m=0.42" in doc["cpu_load"]
    assert doc["ram_total_gib"] == 137.9
    assert doc["binary_path"].endswith("/basalt")
    assert doc["pack_size_bytes"] == 34359738368
    assert doc["quant"] == "NVFP4"
    assert doc["filesystem"] == "ext4"
    assert doc["storage_medium"] == "ext4 on ssd (/dev/nvme0n1p2)"
    assert doc["max_running"] == 4
    assert doc["max_queue"] == 8
    assert doc["kv_cache_caps"]["kv_pool"] == "on"
    assert doc["kv_cache_caps"]["max_context"] == "262144"
    assert doc["spec_flags"] == "--spec 8"
    assert doc["cuda_graphs"] is None
    assert "cuda_graphs" in doc["missing"]
    assert doc["ssd_read_gbps"] is None
    assert doc["tier_hits"] is None
    assert "ssd_read_gbps" in doc["not_derivable"]
    assert "tier_hits" in doc["not_derivable"]

    lines = tsv.read_text().splitlines()
    assert lines[0] == "key\tvalue"
    keys = {ln.split("\t", 1)[0]: ln.split("\t", 1)[1]
            for ln in lines[1:] if "\t" in ln}
    required = (
        "timestamp", "tag", "warm_cold", "cpu_model", "guest_kernel",
        "gpu_inventory", "driver_cuda", "sm_clock_mhz",
        "power_limit_w_nvidia_smi", "power_draw_w", "binary_path",
        "binary_sha256", "binary_version", "build_commit", "pack_path",
        "pack_sha256", "command", "decode512_definition", "corpus",
        "runs_jsonl", "raw_manifest_sha256")
    assert set(required) <= set(keys)
    assert all(keys[k] for k in required)
    assert "nvidia-smi" in keys["power_limit_w_nvidia_smi"]
    assert "nvidia-smi" in keys["power_draw_w"]

    if CHECKER.exists():
        check = subprocess.run(
            [sys.executable, str(CHECKER), str(tsv)],
            capture_output=True, text=True)
        assert check.returncode == 0, check.stdout + check.stderr
        assert "checked=1 failed=0" in check.stdout


def test_generator_extracts_peer_and_graph_flags_only_when_present(tmp_path):
    fixture = json.loads(FIXTURE.read_text())
    fixture["engine_args"] = (
        "--gpu 0,1 --gpu-mode peer --kv int8 --kv-pool on --max-context 262144 "
        "--max-running 4 --max-queue 8 --spec 8 --cuda-graphs on")
    path = tmp_path / "peer-fixture.json"
    path.write_text(json.dumps(fixture))
    _, _, doc = _emit(tmp_path, path)
    assert doc["gpu_devices"] == "0,1"
    assert doc["gpu_mode"] == "peer"
    assert doc["max_running"] == 4
    assert doc["spec_flags"] == "--spec 8"
    assert doc["cuda_graphs"] == "--cuda-graphs"
    assert "cuda_graphs" not in doc["missing"]


def test_server_meta_wired_into_report_and_provenance(server, tmp_path,
                                                       monkeypatch):
    meta_path, _, doc = _emit(tmp_path)
    # Simulate a live-generated document: the fixture marker is stripped so
    # this test still covers genuine server metadata wiring.
    doc["synthetic"] = False
    doc["source"] = "live"
    meta_path.write_text(json.dumps(doc))
    home = tmp_path / "bb"
    monkeypatch.setenv("BETTERBENCH_HOME", str(home))
    cfg = tmp_path / "cfg.json"
    cfg.write_text(json.dumps(FAST_PREFILL))
    main(["run", "--endpoint", server(), "--model", "mock",
          "--config", str(cfg), "--prefill", "--no-html",
          "--server-meta", str(meta_path), "--comment", "b2 wiring"])
    d = _run_dir(home)
    report = json.loads((d / "report.json").read_text())
    prov = json.loads((d / "provenance.json").read_text())
    for field in ("gpu_uuid", "gpu_bdf", "gpu_power_limit_w", "cpu_model",
                  "cpu_load", "ram_total_gib", "pack_path", "pack_size_bytes",
                  "filesystem", "storage_medium", "max_running", "max_queue",
                  "kv_cache_caps", "spec_flags"):
        assert field in SERVER_FIELDS
        assert prov["server"]["values"][field] == doc[field]
        assert report["machine"]["server"]["values"][field] == doc[field]
        assert prov["server"]["fields"][field]["source"] == "--server-meta"
    assert prov["server"]["meta_supplied"] is True
    assert prov["server"]["meta_schema"] == "guest-server-meta/1"
    assert prov["server"]["values"]["cuda_graphs"] == "not supplied"
    assert "cuda_graphs" in prov["server"]["missing_fields"]
    assert "pack_sha256" in prov["server"]["supplied_fields"]
    assert storage.validate_provenance(prov) == []


def test_no_server_meta_keeps_honest_not_supplied(server, tmp_path,
                                                  monkeypatch):
    home = tmp_path / "bb"
    monkeypatch.setenv("BETTERBENCH_HOME", str(home))
    cfg = tmp_path / "cfg.json"
    cfg.write_text(json.dumps(FAST_PREFILL))
    main(["run", "--endpoint", server(), "--model", "mock",
          "--config", str(cfg), "--prefill", "--no-html",
          "--comment", "b2 no meta"])
    d = _run_dir(home)
    prov = json.loads((d / "provenance.json").read_text())
    report = json.loads((d / "report.json").read_text())
    for field in ("gpu_inventory", "cpu_model", "pack_path", "max_running",
                  "kv_cache_caps", "cuda_graphs", "ssd_read_gbps"):
        assert prov["server"]["values"][field] == "not supplied"
        assert report["machine"]["server"]["values"][field] == "not supplied"
    assert prov["server"]["meta_supplied"] is False
    assert "max_running" in prov["server"]["missing_fields"]
    assert storage.validate_provenance(prov) == []


def test_concurrency_gate_pure_and_cli_fail_closed(server, tmp_path):
    assert concurrency_gate_issues({"max_running": 4}, 4) == []
    issues = concurrency_gate_issues({"max_running": 1}, 2)
    assert issues and "max_running=1" in issues[0] and "concurrency 2" in issues[0]
    assert concurrency_gate_issues({"max_running": None}, 8)
    assert concurrency_gate_issues({}, 8)
    block = collect_machine({}, {"max_running": 1})
    assert block["server"]["values"]["max_running"] == 1

    meta = tmp_path / "meta.json"
    meta.write_text(json.dumps({"max_running": 1, "max_queue": 2}))
    cfg = tmp_path / "cfg.json"
    cfg.write_text(json.dumps({
        "run_single_stream": False, "run_prefill": False,
        "run_concurrency": True, "concurrency_multiturn": True,
        "concurrency_levels": [1, 2], "concurrency_sessions": [1],
        "concurrency_requests": 1, "system_sampling": False,
    }))
    out = tmp_path / "out.json"
    with pytest.raises(SystemExit) as exc:
        main(["run", "--endpoint", server(), "--model", "mock",
              "--config", str(cfg), "--server-meta", str(meta),
              "--out", str(out), "--no-html", "--comment", "gate fail"])
    assert "config gate" in str(exc.value)
    assert not out.exists()


def test_generator_fixture_marks_document_synthetic(tmp_path):
    _, _, doc = _emit(tmp_path)
    assert doc["synthetic"] is True
    assert doc["source"] == "fixture"
    assert doc["meta_schema"] == "guest-server-meta/1"


def test_generator_live_source_is_not_synthetic():
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "emit_guest_server_meta", GENERATOR)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    live = mod._build_document({
        "source": "live", "synthetic": False, "timestamp": "2026-01-01T00:00:00+00:00",
        "gpu_inventory": [], "cpu": {}, "ram": {}, "binary": {},
        "storage": {}, "raw": {},
    })
    assert live["synthetic"] is False
    assert live["source"] == "live"


def test_synthetic_fixture_meta_is_rejected(server, tmp_path):
    meta_path, _, doc = _emit(tmp_path)
    with pytest.raises(SystemExit) as excinfo:
        _load_server_meta(meta_path)
    assert "synthetic fixture metadata" in str(excinfo.value.code)

    # Defensive consumer path: synthetic metadata resolves as not supplied.
    block = server_block({}, doc)
    assert block["meta_supplied"] is False
    assert block["synthetic_rejected"] is True
    assert block["values"]["gpu_uuid"] == "not supplied"
    assert block["values"]["max_running"] == "not supplied"
    assert "max_running" in block["missing_fields"]

    # Live-marked copy stays supplied.
    live = dict(doc, synthetic=False, source="live")
    live_block = server_block({}, live)
    assert live_block["meta_supplied"] is True
    assert live_block["synthetic_rejected"] is False
    assert live_block["values"]["gpu_uuid"] == doc["gpu_uuid"]

    # CLI run with synthetic fixture meta exits before writing output.
    home = tmp_path / "bb"
    cfg = tmp_path / "cfg.json"
    cfg.write_text(json.dumps(FAST_PREFILL))
    out = tmp_path / "out.json"
    import os
    old_home = os.environ.get("BETTERBENCH_HOME")
    os.environ["BETTERBENCH_HOME"] = str(home)
    try:
        with pytest.raises(SystemExit) as excinfo:
            main(["run", "--endpoint", server(), "--model", "mock",
                  "--config", str(cfg), "--prefill", "--no-html",
                  "--server-meta", str(meta_path), "--out", str(out),
                  "--comment", "reject synthetic"])
    finally:
        if old_home is None:
            os.environ.pop("BETTERBENCH_HOME", None)
        else:
            os.environ["BETTERBENCH_HOME"] = old_home
    assert "synthetic fixture metadata" in str(excinfo.value.code)
    assert not out.exists()

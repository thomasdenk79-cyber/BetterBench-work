"""G2 M0 sidecar meta emitter: fixture -> server-adapter/1 -> validator PASS."""
from __future__ import annotations

import copy
import importlib.util
import json
import re
import shlex
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from betterbench import storage
from betterbench.g2_spec import (
    DECODE_CATEGORIES, OPTIONAL_TIMING_KEYS, PREFILL_DEPTHS,
    REQUIRED_TIMING_KEYS, SERVER_COLD_MESSAGE, build_comment,
)
from betterbench.g2_window import render_sidecar_unit
from betterbench.g2_validator import validate_cells
from betterbench.server_adapter import validate_server_adapter

REPO = Path(__file__).resolve().parents[1]
EMITTER = REPO / "tools" / "g2" / "emit_server_meta.py"
UNIT_TEMPLATE = REPO / "tools" / "g2" / "basalt-qwen4-bench.service.template"
ENV_TEMPLATE = REPO / "tools" / "g2" / "basalt-qwen4-bench.env.template"

BIN_SHA = "d087ee01b82e7401c2395cd1df32add66d5318daa4a641138d519d1e9958a4af"
PACK_SHA = "e8b3afdd3494e4b6230fe15e627bda6fdac972787de7110701f55f3fce307052"


def _log_text(load_s: float = 146.0) -> str:
    return (
        "2026-12-31T01:00:00Z [server] starting qwen4-bench on 192.168.250.100:8082\n"
        "2026-12-31T01:00:01Z [server] loading pack (34.4 GiB) via virtiofs\n"
        f"2026-12-31T01:02:26Z [server] loaded   33.5GiB {load_s:.1f}s  "
        "cuda1=5.9GiB ram=16.8GiB n-gram table=10.8GiB\n"
        "2026-12-31T01:02:27Z [server] weights loaded, ctx=1048576\n"
        "2026-12-31T01:02:28Z [server] ready http://192.168.250.100:8082\n"
    )


def _fixture(tmp_path: Path, *, cell="run-1", engine_pid=2002, load_s=146.0,
             health=None, log_text=None) -> Path:
    log = tmp_path / f"serve-{cell}-{engine_pid}.log"
    log.write_text(log_text if log_text is not None else _log_text(load_s),
                   encoding="utf-8")
    fixture = {
        "captured_at": "2026-12-31T01:02:30Z",
        "unit": "basalt-qwen4-bench.service",
        "unit_start_ts": "2026-12-31T01:00:00Z",
        "main_pid": 2001,
        "engine_pid": engine_pid,
        "engine_starttime": str(900000 + engine_pid),
        "log_file": str(log),
        "log_mtime": "2026-12-31T01:02:28Z",
        "health": health if health is not None else {
            "status": "ok", "loaded": True, "loading": False,
            "model": "qwen4-bench"},
        "models": {"data": [{"id": "qwen4-bench",
                              "status": {"value": "loaded"}}]},
        "cell": {"id": f"m0-g2-{cell}", "arm": "G2-M0", "tool": "betterbench"},
        "host": {"name": "p16-ubuntu2604", "bdf_host": ["0000:09:00.0"]},
        "guest": {"os": "Linux", "kernel": "7.0.0-48-generic",
                  "cpu": "16 vCPU", "ram_gib": 137.9},
        "gpus": [{
            "index": 1, "name": "NVIDIA RTX 3500 Ada Generation Laptop GPU",
            "uuid": "GPU-0b9d76fe-7b25-d7af-6165-babbeb1ef35b",
            "bdf_guest": "0000:09:00.0", "bdf_host": "0000:09:00.0",
            "vram_gib": 12.0, "driver": "620.70.06", "cuda": "13.5",
            "power_limit_w": 60, "power_limit_source": "nvidia-smi",
            "pcie": None, "sampler": None,
        }],
        "missing": ["gpus[0].pcie", "gpus[0].sampler"],
        "binary_path": "/srv/llm-tools/basalt-qwen4-ada/bin/basalt",
        "binary_sha256": BIN_SHA,
        "binary_version": "v0.10.0 (728e697488-dirty)",
        "build_commit": "728e697488",
        "pack_path": ("/srv/llm-models/qwen4-ple-ab/"
                      "Swift-Qwen4-35B-A3B-Basalt/"
                      "Swift-Qwen4-35B-A3B-NVFP4.basalt"),
        "pack_sha256": PACK_SHA,
        "quant": "NVFP4", "kv": "int8",
        "engine_args": "--gpu 1 --kv int8 --kv-pool on --prompt-cache 0",
        "arc_gib_pre": 2.1,
        "pagecache_gib_pre": 1.2,
    }
    path = tmp_path / f"fixture-{cell}-{engine_pid}.json"
    path.write_text(json.dumps(fixture, indent=2), encoding="utf-8")
    return path


def _emit(tmp_path: Path, fixture: Path, out_name: str = "meta.json"):
    out = tmp_path / out_name
    rc = subprocess.run(
        [sys.executable, str(EMITTER), "--from-fixture", str(fixture),
         "--out", str(out)], capture_output=True, text=True)
    return rc, out


def test_emitter_fixture_is_valid_server_adapter_and_has_dual_emit(tmp_path):
    fixture = _fixture(tmp_path)
    rc, out = _emit(tmp_path, fixture)
    assert rc.returncode == 0, rc.stderr
    doc = json.loads(out.read_text(encoding="utf-8"))
    assert validate_server_adapter(doc) == []
    # Dual-emit flat mirrors consumed by hardening and g2_validator.
    assert doc["load_s"] == doc["engine"]["load_s"] == 146.0
    assert doc["warm"]["verified"] is False
    assert doc["warm_verified"] is False
    assert doc["arc_state"] == "cold"
    assert doc["engine_instance_id"] == "pid:2002@902002"
    assert doc["engine_instance_id_source"] == "fixture_engine_pid"
    # Log timing evidence: first line and loaded-line timestamps, no guessing.
    assert doc["log_first_line_ts"] == "2026-12-31T01:00:00+00:00"
    assert doc["log_first_line_ts_source"] == "line"
    assert doc["log_loaded_ts"] == "2026-12-31T01:02:26+00:00"
    assert doc["log_loaded_line_index"] == 2
    assert "loaded   33.5GiB 146.0s" in doc["log_loaded_line"]
    assert doc["log_mtime"] == "2026-12-31T01:02:28Z"
    # Placement parsed 1:1 from the load line.
    assert doc["engine"]["placement"] == {
        "gpu0_gib": 5.9, "ram_gib": 16.8, "file_gib": 33.5,
        "source": "serve-log-loaded-line",
    }
    # 7 required + 6 optional timing keys are the validator contract (no drift).
    tc = doc["timings_contract"]
    assert tc["required"] == list(REQUIRED_TIMING_KEYS)
    assert tc["optional"] == list(OPTIONAL_TIMING_KEYS)
    assert set(tc["all_allowed"]) == (set(REQUIRED_TIMING_KEYS)
                                      | set(OPTIONAL_TIMING_KEYS))
    assert tc["schema_version"] == 4
    assert doc["warm"]["arc_gib"]["pre"] == 2.1
    assert doc["warm"]["pagecache_gib"]["pre"] == 1.2
    assert "warm.arc_gib.post_warmup" in doc["missing"]
    assert "warm.pagecache_gib.post_warmup" in doc["missing"]


def test_emitter_fails_loudly_without_load_line_or_not_loaded(tmp_path):
    bad_log = _fixture(tmp_path, cell="badlog", log_text="boot only\n")
    rc, out = _emit(tmp_path, bad_log, "bad-meta.json")
    assert rc.returncode == 1
    assert "no '[server] loaded" in rc.stderr
    assert not out.exists()

    unhealthy = _fixture(
        tmp_path, cell="badhealth",
        health={"status": "ok", "loaded": False, "loading": True,
                "model": "qwen4-bench"})
    rc, out = _emit(tmp_path, unhealthy, "bad-health.json")
    assert rc.returncode == 1
    assert "health not loaded" in rc.stderr
    assert not out.exists()


def test_emitter_fixture_output_passes_g2_validator_full_cells(tmp_path):
    """Synthetic serve-log fixture -> emitter meta -> four run dirs -> validator PASS."""
    cells = {}
    base = _fixture(tmp_path, cell="run-0", engine_pid=3000, load_s=146.0)
    base_doc = json.loads(_emit(tmp_path, base, "base-meta.json")[1].read_text())
    for n in range(4):
        cell = f"run-{n}"
        fixture = _fixture(tmp_path, cell=cell, engine_pid=3000 + n,
                           load_s=146.0 + n)
        rc, meta_path = _emit(tmp_path, fixture, f"{cell}-meta.json")
        assert rc.returncode == 0, rc.stderr
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        assert validate_server_adapter(meta) == []
        runs = 1 if n == 0 else 3
        report = _report_with_meta(cell, runs, meta, n)
        cells[cell] = _write_run_dir(tmp_path, cell, report, meta, n)
    verdict = validate_cells(cells)
    assert verdict["overall"] == "PASS", json.dumps(verdict, indent=2)
    assert all(c["status"] == "PASS" for c in verdict["cells"])
    # Meta fields actually carried the validator server-cold proof.
    assert base_doc["load_s"] > 0


def _timings(prompt_tokens: int, offset: float) -> dict:
    return {
        "cache_n": 0, "prompt_n": prompt_tokens,
        "prompt_ms": 100.0 + offset, "prompt_per_second": 1000.0 + offset,
        "predicted_n": 64, "predicted_ms": 500.0 + offset,
        "predicted_per_second": 128.0 + offset,
        "decode_windows": [10, 10], "decode_window_tokens": [8, 8],
        "draft_n": 0, "draft_n_accepted": 0,
        "read_ms": 1.0 + offset, "read_per_second": 1.0 + offset,
    }


def _decode_record(idx: int, prompt_tokens: int = 120) -> dict:
    return {
        "schema_version": 4, "ok": True, "completed": True,
        "validation_issues": [], "prompt_tokens": prompt_tokens,
        "completion_tokens": 64, "ttft_ms": 50.0 + idx,
        "wall_ms": 600.0 + idx, "decode_wall_ms": 520.0 + idx,
        "first_bundle_tokens": 1, "incremental_decode_tps": 121.0 + idx,
        "decode_tps": 121.15, "clock_id": "perf_counter_ns:synthetic",
        "origin_ns": 1_000_000,
        "timings": _timings(prompt_tokens, float(idx)),
    }


def _report_with_meta(cell: str, runs: int, meta: dict, n: int) -> dict:
    cold_single = {cat: _decode_record(i + n * 10)
                   for i, cat in enumerate(DECODE_CATEGORIES)}
    warm_single = {
        cat: [_decode_record(100 + i + n * 10, prompt_tokens=130 + i)
              for i in range(runs)]
        for cat in DECODE_CATEGORIES
    }
    prefill = []
    for depth in PREFILL_DEPTHS:
        prefill.append({
            "target_depth": depth,
            "cold_first": {
                "prompt_tokens": depth, "ttft_ms": 900.0 + n,
                "pp_tps": depth / 0.9, "cached_share": 0.0,
                "timings": _timings(depth, float(n)),
            },
            "ttft_ms": [800.0 + i + n for i in range(runs)],
            "pp_tps": [12000.0 + i + n for i in range(runs)],
            "prompt_tokens": [depth] * runs,
        })
    comment = build_comment(run_index=n, total=3, commit="a3019f8",
                            binary_sha256=BIN_SHA, pack_sha256=PACK_SHA)
    report = {
        "schema_version": 4, "status": "complete", "partial_reason": None,
        "model": "qwen4-bench",
        "config": {
            "runs_per_category": runs, "warmup": 2, "prefill_warmup": 2,
            "prefill_runs": runs, "prefill_depths": list(PREFILL_DEPTHS),
            "prefill_max_tokens": 128, "unique_nonce": True, "greedy": True,
            "seed": 42, "run_single_stream": True, "run_prefill": True,
            "run_concurrency": False, "run_cache": False,
            "system_sampling": True, "system_sample_interval_s": 1.0,
        },
        "cold": {"load_s": meta["load_s"], "single_stream": cold_single},
        "cold_warm": {
            "prefix_cache_hits": {"single_stream": 0, "prefill": 0,
                                  "concurrency": 0, "cache": 0},
            "warm_verification": {
                "status": "server_reports_cold", "source": "server_adapter",
                "arc_state": "cold"},
            "cold_contaminated": True,
            "contaminated_reasons": [SERVER_COLD_MESSAGE],
            "reasons": [SERVER_COLD_MESSAGE],
            "preconditions": {
                "single_stream": {"warmup": 2, "required_warmup": 2, "met": True},
                "prefill": {"prefill_warmup": 2, "required_warmup": 2, "met": True},
            },
        },
        "single_stream": warm_single, "prefill": prefill,
        # The emitter document is used verbatim as server_adapter.
        "server_adapter": copy.deepcopy(meta),
        "comment": comment,
        "comment_keys": storage.parse_comment_keys(comment),
        "baseline_ref": None if n == 0 else "run-0",
    }
    return report


def _write_run_dir(tmp_path: Path, cell: str, report: dict, meta: dict,
                   n: int) -> Path:
    now = datetime(2026, 12, 31, 12, 0, tzinfo=timezone.utc)
    run_id = storage.make_run_id("qwen4-bench", name=cell, now=now,
                                 endpoint="http://192.168.250.100:8082/v1",
                                 argv=["run", cell], comment=report["comment"],
                                 nonce=cell)
    run_dir = tmp_path / "results" / run_id
    run_dir.mkdir(parents=True)
    power = tmp_path / f"{cell}-power.csv"
    power.write_text(
        "2026-12-31T12:00:00Z, 1, GPU-0b9d76fe-7b25-d7af-6165-babbeb1ef35b, "
        "95, 1800, 240.0, 60, 9000\n", encoding="utf-8")
    prov = storage.build_provenance(
        run_id, model="qwen4-bench",
        endpoint="http://192.168.250.100:8082/v1",
        argv=["run", "--comment", report["comment"], cell],
        comment=report["comment"], binary_sha256=BIN_SHA,
        pack_sha256=PACK_SHA, baseline_ref=report["baseline_ref"],
        server_meta=meta, note={},
        gpu_snapshot_start={"available": False, "reason": "synthetic fixture",
                            "label": "alle GPUs des Clients, ungepinnt"},
        gpu_snapshot_end={"available": False, "reason": "synthetic fixture",
                          "label": "alle GPUs des Clients, ungepinnt"},
        results=report, status="complete", reason=None, now=now)
    storage.write_run_bundle(
        run_dir, report=report, markdown=f"# {cell}\n", provenance=prov,
        html_text=f"<html><body>{cell}</body></html>",
        power_log_source=power)
    return run_dir


def test_unit_template_has_blocking_sidecar_and_cache_off_flags():
    text = UNIT_TEMPLATE.read_text()
    assert "Type=simple" in text
    assert "Restart=no" in text and "TimeoutStartSec=1200" in text
    assert "ExecStartPre=/bin/rm -f /run/basalt-qwen4-bench/server-meta.json" in text
    assert ("ExecStartPost=/srv/llm-tools/betterbench-benchserve/"
            "emit_server_meta.py") in text
    assert "--max-wait 900" in text
    assert "basalt-qwen4-bench-meta.service" not in text  # Amendment A1: none
    # P7 stays a template parameter; no Option-A binary hardwired.
    assert "@ENGINE_BIN@" in text and "@BINARY_SHA256@" in text
    assert "/srv/llm-tools/basalt-qwen4-ada/bin/basalt" not in text
    # Bench flags: kv-pool on + all cache budgets 0, no conversation-cache-dir.
    assert "--kv-pool on" in text
    for needle in ("--prompt-cache 0", "--prompt-cache-root 0",
                   "--conversation-cache-mib 0",
                   "--conversation-cache-disk-mib 0"):
        assert needle in text, needle
    assert "--conversation-cache-dir" not in text
    assert ENV_TEMPLATE.exists()
    assert "QWEN_GPU_INDEX=1" in ENV_TEMPLATE.read_text()


def test_render_sidecar_unit_quotes_version_and_removes_all_placeholders(tmp_path):
    values = {
        "ENGINE_BIN": "/srv/llm-tools/basalt-qwen4-ada/bin/basalt",
        "BINARY_SHA256": BIN_SHA,
        "BINARY_VERSION": "v0.10.0 (728e697488-dirty)",
        "BUILD_COMMIT": "728e697488",
        "PACK_PATH": "/srv/pack-ext4/qwen4-test/model.basalt",
        "PACK_SHA256": PACK_SHA,
    }
    pins = {
        "binary_path": values["ENGINE_BIN"],
        "binary_sha256": values["BINARY_SHA256"],
        "binary_version": values["BINARY_VERSION"],
        "build_commit": values["BUILD_COMMIT"],
        "pack_path": values["PACK_PATH"],
        "pack_sha256": values["PACK_SHA256"],
    }
    text = render_sidecar_unit(values, pins=pins)
    assert not re.search(r"@[A-Z0-9_]+@", text)
    line = next(l for l in text.splitlines() if l.startswith("ExecStartPost="))
    assert "--binary-version 'v0.10.0 (728e697488-dirty)'" in line
    argv = shlex.split(line.split("=", 1)[1])
    assert argv[argv.index("--binary-version") + 1] == "v0.10.0 (728e697488-dirty)"
    assert argv[argv.index("--build-commit") + 1] == "728e697488"
    # Defaults stay unchanged and render as single values.
    assert argv[argv.index("--cell-id") + 1] == "g2-m0-bench"
    assert argv[argv.index("--arm") + 1] == "G2-M0"
    # The rendered ExecStartPost argv parses in the emitter CLI.
    spec = importlib.util.spec_from_file_location("emit_server_meta_test", EMITTER)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    parsed = mod.build_parser().parse_args(argv[1:])
    assert parsed.binary_version == "v0.10.0 (728e697488-dirty)"
    assert parsed.build_commit == "728e697488"
    assert (parsed.cell_id, parsed.arm) == ("g2-m0-bench", "G2-M0")
    # Unknown/leftover placeholders fail closed.
    bad = tmp_path / "bad.service"
    bad.write_text(UNIT_TEMPLATE.read_text() + "\nX=@UNKNOWN@\n", encoding="utf-8")
    try:
        render_sidecar_unit(values, pins=pins, template_path=bad)
    except ValueError as exc:
        assert "@UNKNOWN@" in str(exc)
    else:
        raise AssertionError("unrendered placeholder was not rejected")


def test_render_sidecar_unit_fails_closed_on_missing_or_mismatched_manifest_pin():
    from betterbench.g2_emitter import build_manifest
    from betterbench.g2_spec import P7Selection

    p7 = P7Selection(
        owner_decision="A", binary_sha256=BIN_SHA, pack_sha256=PACK_SHA,
        binary_path="/srv/llm-tools/basalt-qwen4-ada/bin/basalt",
        binary_version="v0.10.0 (728e697488-dirty)",
        build_commit="728e697488")
    pins = build_manifest(p7=p7)["pins"]
    assert pins["binary_version"] == "v0.10.0 (728e697488-dirty)"
    assert pins["build_commit"] == "728e697488"
    values = {
        "ENGINE_BIN": pins["binary_path"],
        "BINARY_SHA256": pins["binary_sha256"],
        "BINARY_VERSION": pins["binary_version"],
        "BUILD_COMMIT": pins["build_commit"],
        "PACK_PATH": pins["pack_path"],
        "PACK_SHA256": pins["pack_sha256"],
    }
    text = render_sidecar_unit(values, pins=pins)
    assert "--binary-version 'v0.10.0 (728e697488-dirty)'" in text
    for key, bad in (("BINARY_VERSION", "v0.11.0 (deadbeef-dirty)"),
                     ("BUILD_COMMIT", "deadbeef")):
        try:
            render_sidecar_unit({**values, key: bad}, pins=pins)
        except ValueError as exc:
            assert key in str(exc)
        else:
            raise AssertionError(f"mismatching {key} was not rejected")
    for pin_key in ("binary_version", "build_commit"):
        open_pins = dict(pins)
        open_pins[pin_key] = None
        try:
            render_sidecar_unit(values, pins=open_pins)
        except ValueError as exc:
            assert pin_key in str(exc)
        else:
            raise AssertionError(f"missing pin {pin_key} was not rejected")

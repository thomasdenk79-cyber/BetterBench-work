"""G2 M0 validator: synthetic good run PASS, broken fixtures FAIL loudly."""
from __future__ import annotations

import copy
import json
from datetime import datetime, timezone
from pathlib import Path

from betterbench import storage
from betterbench.g2_spec import (
    DECODE_CATEGORIES, OPTIONAL_TIMING_KEYS, PREFILL_DEPTHS,
    REQUIRED_TIMING_KEYS, SERVER_COLD_MESSAGE, build_comment,
)
from betterbench.g2_validator import main as validator_main
from betterbench.g2_validator import validate_cells, validate_run_dir

BIN_SHA = "a" * 64
PACK_SHA = "b" * 64


def _timings(prompt_tokens: int, *, offset: float = 0.0) -> dict:
    t = {
        "cache_n": 0,
        "prompt_n": prompt_tokens,
        "prompt_ms": 100.0 + offset,
        "prompt_per_second": 1000.0 + offset,
        "predicted_n": 64,
        "predicted_ms": 500.0 + offset,
        "predicted_per_second": 128.0 + offset,
        "decode_windows": [10, 10],
        "decode_window_tokens": [8, 8],
        "draft_n": 0,
        "draft_n_accepted": 0,
        "read_ms": 1.0 + offset,
        "read_per_second": 1.0 + offset,
    }
    assert set(t) == set(REQUIRED_TIMING_KEYS) | set(OPTIONAL_TIMING_KEYS)
    return t


def _decode_record(cat: str, idx: int, prompt_tokens: int = 120) -> dict:
    return {
        "schema_version": 4,
        "ok": True,
        "completed": True,
        "validation_issues": [],
        "prompt_tokens": prompt_tokens,
        "completion_tokens": 64,
        "ttft_ms": 50.0 + idx,
        "wall_ms": 600.0 + idx,
        "decode_wall_ms": 520.0 + idx,
        "first_bundle_tokens": 1,
        "incremental_decode_tps": 121.0 + idx,
        "decode_tps": 121.15,
        "clock_id": "perf_counter_ns:synthetic",
        "origin_ns": 1_000_000,
        "timings": _timings(prompt_tokens, offset=float(idx)),
    }


def _make_report(cell: str, runs: int, inst: str) -> dict:
    n = int(cell.rsplit("-", 1)[1])
    cold_single = {cat: _decode_record(cat, i + n * 10)
                   for i, cat in enumerate(DECODE_CATEGORIES)}
    warm_single = {
        cat: [_decode_record(cat, 100 + i + n * 10, prompt_tokens=130 + i)
              for i in range(runs)]
        for cat in DECODE_CATEGORIES
    }
    prefill = []
    for depth in PREFILL_DEPTHS:
        pt = depth
        cold_first = {
            "prompt_tokens": pt,
            "ttft_ms": 900.0 + n,
            "pp_tps": pt / 0.9,
            "cached_share": 0.0,
            "timings": _timings(pt, offset=float(n)),
        }
        prefill.append({
            "target_depth": depth,
            "cold_first": cold_first,
            "ttft_ms": [800.0 + i + n for i in range(runs)],
            "pp_tps": [12000.0 + i + n for i in range(runs)],
            "prompt_tokens": [pt] * runs,
        })
    load_s = 150.0 + n
    sa = {
        "schema": "server-adapter/1",
        "load_s": load_s,
        "warm_verified": False,
        "arc_state": "cold",
        "engine_instance_id": inst,
        "engine": {"load_s": load_s},
        "warm": {"verified": False},
    }
    report = {
        "schema_version": 4,
        "status": "complete",
        "partial_reason": None,
        "model": "qwen4-bench",
        "config": {
            "runs_per_category": runs,
            "warmup": 2,
            "prefill_warmup": 2,
            "prefill_runs": runs,
            "prefill_depths": list(PREFILL_DEPTHS),
            "prefill_max_tokens": 128,
            "unique_nonce": True,
            "greedy": True,
            "seed": 42,
            "run_single_stream": True,
            "run_prefill": True,
            "run_concurrency": False,
            "run_cache": False,
            "system_sampling": True,
            "system_sample_interval_s": 1.0,
        },
        "cold": {
            "load_s": load_s,
            "single_stream": cold_single,
        },
        "cold_warm": {
            "prefix_cache_hits": {
                "single_stream": 0, "prefill": 0,
                "concurrency": 0, "cache": 0,
            },
            "warm_verification": {
                "status": "server_reports_cold",
                "source": "server_adapter",
                "arc_state": "cold",
            },
            "cold_contaminated": True,
            "contaminated_reasons": [SERVER_COLD_MESSAGE],
            "reasons": [SERVER_COLD_MESSAGE],
            "preconditions": {
                "single_stream": {"warmup": 2, "required_warmup": 2, "met": True},
                "prefill": {"prefill_warmup": 2, "required_warmup": 2, "met": True},
            },
        },
        "single_stream": warm_single,
        "prefill": prefill,
        "server_adapter": sa,
    }
    comment = build_comment(
        run_index=n, total=3, commit="a3019f8",
        binary_sha256=BIN_SHA, pack_sha256=PACK_SHA)
    report["comment"] = comment
    report["comment_keys"] = storage.parse_comment_keys(comment)
    report["baseline_ref"] = None if n == 0 else "run-0"
    return report


def _write_fixture_cell(root: Path, cell: str, *, mutate=None) -> Path:
    n = int(cell.rsplit("-", 1)[1])
    runs = 1 if cell == "run-0" else 3
    now = datetime(2026, 12, 31, 12, 0, tzinfo=timezone.utc)
    report = _make_report(cell, runs, inst=f"pid:{1000 + n}@1700000{n}")
    if mutate is not None:
        mutate(report)
    run_id = storage.make_run_id("qwen4-bench", name=cell, now=now,
                                 endpoint="http://192.168.250.100:8082/v1",
                                 argv=["run", cell], comment=report.get("comment"),
                                 nonce=cell)
    run_dir = root / "results" / run_id
    run_dir.mkdir(parents=True)
    power_log = root / f"{cell}-power.csv"
    power_log.write_text(
        "2026-12-31T12:00:00Z, 1, GPU-0b9d76fe-7b25-d7af-6165-babbeb1ef35b, "
        "95, 1800, 240.0, 60, 9000\n" * 3, encoding="utf-8")
    prov = storage.build_provenance(
        run_id, model="qwen4-bench",
        endpoint="http://192.168.250.100:8082/v1",
        argv=["run", "--model", "qwen4-bench",
              "--comment", report.get("comment", ""), cell],
        comment=report.get("comment"),
        binary_sha256=BIN_SHA, pack_sha256=PACK_SHA,
        baseline_ref=report.get("baseline_ref"),
        server_meta=report.get("server_adapter"),
        note={},
        gpu_snapshot_start={
            "available": False, "reason": "synthetic fixture",
            "label": "alle GPUs des Clients, ungepinnt"},
        gpu_snapshot_end={
            "available": False, "reason": "synthetic fixture",
            "label": "alle GPUs des Clients, ungepinnt"},
        results=report, status="complete", reason=None, now=now)
    storage.write_run_bundle(
        run_dir, report=report, markdown=f"# {cell}\n", provenance=prov,
        html_text=f"<html><body>{cell}</body></html>",
        power_log_source=power_log)
    return run_dir


def _fixture(tmp_path: Path, mutations: dict | None = None) -> dict[str, Path]:
    mutations = mutations or {}
    return {
        cell: _write_fixture_cell(tmp_path, cell, mutate=mutations.get(cell))
        for cell in ("run-0", "run-1", "run-2", "run-3")
    }


def test_good_synthetic_fixture_passes_per_cell_and_overall(tmp_path):
    cells = _fixture(tmp_path)
    verdict = validate_cells(cells)
    assert verdict["overall"] == "PASS", json.dumps(verdict, indent=2)
    assert [c["cell"] for c in verdict["cells"]] == ["run-0", "run-1", "run-2", "run-3"]
    assert all(c["status"] == "PASS" for c in verdict["cells"])
    assert all(c["issues"] == [] for c in verdict["cells"])
    keys = set(REQUIRED_TIMING_KEYS) | set(OPTIONAL_TIMING_KEYS)
    assert all(set(c["cold_key_set"]) == keys for c in verdict["cells"])
    assert len({c["instance_id"] for c in verdict["cells"]}) == 4
    # Single cell validation also works standalone.
    assert validate_run_dir(cells["run-0"], cell="run-0")["status"] == "PASS"


def test_missing_cache_n_fails_with_field_name(tmp_path):
    def break_cache_n(report):
        del report["cold"]["single_stream"]["prose"]["timings"]["cache_n"]

    cells = _fixture(tmp_path, {"run-2": break_cache_n})
    verdict = validate_cells(cells)
    assert verdict["overall"] == "FAIL"
    run2 = next(c for c in verdict["cells"] if c["cell"] == "run-2")
    assert run2["status"] == "FAIL"
    fields = {i["field"] for i in run2["issues"]}
    assert "report.cold.single_stream.prose.timings.cache_n" in fields
    # Missing cache_n also breaks the 7+6 key set, never silently accepted.
    assert any("key_set" in f for f in fields)


def test_warm_mixing_fails_with_field_name(tmp_path):
    def mix_warm(report):
        report["single_stream"]["prose"][0] = copy.deepcopy(
            report["cold"]["single_stream"]["prose"])

    cells = _fixture(tmp_path, {"run-1": mix_warm})
    verdict = validate_cells(cells)
    assert verdict["overall"] == "FAIL"
    run1 = next(c for c in verdict["cells"] if c["cell"] == "run-1")
    assert run1["status"] == "FAIL"
    mix_issues = [i for i in run1["issues"]
                  if i["field"].startswith("report.single_stream.prose[0]")]
    assert mix_issues and any("warm_mixing" in i["message"] for i in mix_issues)


def test_warm_prefill_series_mixing_or_count_fails(tmp_path):
    def mix_prefill(report):
        report["prefill"][0]["ttft_ms"].append(
            report["prefill"][0]["cold_first"]["ttft_ms"])

    cells = _fixture(tmp_path, {"run-3": mix_prefill})
    verdict = validate_cells(cells)
    assert verdict["overall"] == "FAIL"
    run3 = next(c for c in verdict["cells"] if c["cell"] == "run-3")
    fields = {i["field"] for i in run3["issues"]}
    assert "report.prefill[16000].ttft_ms" in fields


def test_wrong_cache_n_prompt_n_and_missing_comment_fail(tmp_path):
    def break_fields(report):
        report["cold"]["single_stream"]["conv"]["timings"]["cache_n"] = 7
        report["prefill"][0]["cold_first"]["timings"]["prompt_n"] += 1
        report["comment"] = ""
        report["comment_keys"] = {}

    cells = _fixture(tmp_path, {"run-1": break_fields})
    verdict = validate_cells(cells)
    assert verdict["overall"] == "FAIL"
    run1 = next(c for c in verdict["cells"] if c["cell"] == "run-1")
    fields = {i["field"] for i in run1["issues"]}
    assert "report.cold.single_stream.conv.timings.cache_n" in fields
    assert "report.prefill[16000].cold_first.timings.prompt_n" in fields
    assert "provenance.comment" in fields


def test_validator_cli_exit_codes(tmp_path, capsys):
    cells = _fixture(tmp_path)
    args = []
    for cell, path in cells.items():
        args += ["--run", f"{cell}={path}"]
    assert validator_main(args) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["overall"] == "PASS"
    # Broken directory -> nonzero exit + overall FAIL.
    broken = tmp_path / "broken"
    broken.mkdir()
    assert validator_main(["--run", f"run-0={broken}"]) == 1
    out = json.loads(capsys.readouterr().out)
    assert out["overall"] == "FAIL"

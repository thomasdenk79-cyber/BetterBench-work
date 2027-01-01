"""B1: fail-closed power-log copy, 1-Hz parsing, trapezoid energy/token."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import pytest

from betterbench import power, storage
from betterbench.cli import main

FAST = {"warmup": 0, "runs_per_category": 1,
        "concurrency_levels": [1], "concurrency_requests": 1,
        "prefill_depths": [200], "prefill_runs": 1, "prefill_warmup": 0,
        "run_single_stream": False}


def _csv_1hz(now: float | None = None, *, power_w: float = 240.0) -> str:
    """Synthetic nvidia-smi 1-Hz CSV spanning the current time window."""
    now = now if now is not None else datetime.now(timezone.utc).timestamp()
    rows = []
    for i in range(-5, 40):
        ts = datetime.fromtimestamp(now + i, timezone.utc).strftime(
            "%Y-%m-%dT%H:%M:%SZ")
        rows.append(f"{ts}, 0, GPU-00000000-0000-0000-0000-000000000000, "
                    f"95, 1800, {power_w}, 60, 9000")
    return "\n".join(rows) + "\n"


def test_parse_power_csv_relative_timestamps_and_watts():
    text = (
        "2026-12-31T12:00:00Z, 0, GPU-abc, 95, 1800, 240.0, 60, 9000\n"
        "2026-12-31T12:00:01Z, 0, GPU-abc, 95, 1800, 260.0, 61, 9000\n"
        "2026-12-31T12:00:02Z, 0, GPU-abc, 95, 1800, 250.0, 62, 9000\n"
    )
    series = power.parse_power_csv(text)
    assert series["schema"] == "power-series/1"
    assert series["available"] is True
    assert series["n"] == 3
    assert series["unit"] == "W"
    assert series["interval_s"] == pytest.approx(1.0)
    assert [s["t_rel_s"] for s in series["samples"]] == [0.0, 1.0, 2.0]
    assert [s["power_w"] for s in series["samples"]] == [240.0, 260.0, 250.0]
    assert series["mean_w"] == pytest.approx(250.0)
    assert series["gpu_uuid"] == "GPU-abc"


def test_parse_power_csv_unparseable_is_honest_unavailable():
    series = power.parse_power_csv("W,12.3\nW,14.5\n")
    assert series["available"] is False
    assert series["samples"] == []
    assert "no parseable" in series["reason"]


def test_energy_windows_unavailable_gap_fields_are_zero_and_none():
    """eea9672 unavailable semantics: no samples => zero gap overlap, no note."""
    series = power.parse_power_csv("W,12.3\nW,14.5\n")
    assert series["available"] is False
    assert series["samples"] == []
    result = power.energy_windows(series, {
        "prefill": {"start": 1.0, "end": 2.0, "tokens": 10},
    })
    phase = result["prefill"]
    assert phase["gap_s"] == 0.0
    assert phase["gap_detected"] is False
    assert phase["gap_coverage_note"] is None
    assert phase["energy_j"] is None
    assert phase["all_gpus_covered"] is None
    assert phase["reason"] == series["reason"]


def test_rectangular_curve_energy_exact_and_per_token():
    samples = [(1000.0, 200.0), (1010.0, 200.0)]
    energy = power.integrate_energy_j(samples, 1000.0, 1010.0)
    assert energy == pytest.approx(2000.0, abs=1e-9)
    assert power.integrate_energy_j(samples, 1002.0, 1007.0) == pytest.approx(
        1000.0, abs=1e-9)

    series = power.parse_power_csv(
        "1970-01-01T00:16:40+00:00, 0, GPU-x, 1, 1, 200, 1, 1\n"
        "1970-01-01T00:16:50+00:00, 0, GPU-x, 1, 1, 200, 1, 1\n")
    result = power.energy_windows(series, {
        "stage_a": {"start": 1000.0, "end": 1010.0,
                    "tokens": 200, "token_basis": "completion_tokens"},
        "outside": {"start": 2000.0, "end": 2010.0, "tokens": 10},
    })
    assert result["stage_a"]["energy_j"] == pytest.approx(2000.0, abs=1e-9)
    assert result["stage_a"]["energy_per_token_j"] == pytest.approx(10.0)
    assert result["outside"]["energy_j"] is None
    assert result["outside"]["energy_per_token_j"] is None
    assert "overlap" in result["outside"]["reason"]


def test_oc_q04_energy_per_useful_task_null_rules():
    """OC-Q-04: null + reason for n_useful=0, missing power and gap windows."""
    from betterbench import fairness
    series = power.parse_power_csv(_csv_1hz())
    doc = {"run": {"duration_s": 10.0},
           "events": [{"event": "run_started", "t_ns": 0},
                      {"event": "run_ended", "t_ns": int(10e9)}]}
    # power log present, no verified useful completions
    e0 = fairness._energy_summary(doc, series, 0)
    assert e0["energy_per_useful_task_j"] is None
    assert "no useful completions" in (e0["energy_reason"] or "")
    # useful completions > 0, no power log
    e_no_power = fairness._energy_summary(
        doc, {"available": False, "reason": "no power log supplied"}, 2)
    assert e_no_power["energy_per_useful_task_j"] is None
    assert "no power log" in (e_no_power["energy_reason"] or "")
    # unavailable / gapped power window keeps gap_overlap_s defaults (0/None)
    bad = power.parse_power_csv("W,12.3\nW,14.5\n")
    win = power.energy_windows(bad, {"full_run": {"start": 0.0, "end": 10.0,
                                                  "tokens": 2}})
    assert win["full_run"]["gap_s"] == 0.0
    assert win["full_run"]["gap_detected"] is False
    e_bad = fairness._energy_summary(doc, bad, 2)
    assert e_bad["energy_per_useful_task_j"] is None and e_bad["energy_reason"]
    # A gap in the middle of the power window -> incomplete coverage -> None
    gap_lines = [
        "1970-01-01T00:16:40+00:00, 0, GPU-gap, 1, 1, 200, 1, 1",
        "1970-01-01T00:16:41+00:00, 0, GPU-gap, 1, 1, 200, 1, 1",
        "1970-01-01T00:16:45+00:00, 0, GPU-gap, 1, 1, 200, 1, 1",
        "1970-01-01T00:16:46+00:00, 0, GPU-gap, 1, 1, 200, 1, 1",
    ]
    gap_series = power.parse_power_csv("\n".join(gap_lines) + "\n")
    gap_series["power_gaps"] = [{"t_epoch_s": 1005.0, "gap_s": 4.0}]
    gap_doc = dict(doc, power_energy={"total": {"start": 1000.0, "end": 1006.0}})
    e_gap = fairness._energy_summary(gap_doc, gap_series, 2)
    assert e_gap["energy_per_useful_task_j"] is None
    assert e_gap["energy_reason"]
    assert "coverage" in e_gap["energy_reason"]


def test_run_out_power_log_copied_parsed_and_referenced(server, tmp_path):
    out = tmp_path / "out" / "results.json"
    log = tmp_path / "power-1hz.csv"
    log.write_text(_csv_1hz(), encoding="utf-8")
    cfg = tmp_path / "cfg.json"
    cfg.write_text(json.dumps(FAST))
    main(["run", "--endpoint", server(), "--model", "mock",
          "--config", str(cfg), "--prefill", "--out", str(out),
          "--no-html", "--no-system-sampling", "--power-log", str(log),
          "--comment", "b1 test"])
    report = json.loads(out.read_text())
    series = report["power_series"]
    assert series["available"] is True
    assert series["n"] == 45
    assert series["samples"][0]["t_rel_s"] == 0.0
    assert series["source_sha256"] == hashlib.sha256(
        log.read_bytes()).hexdigest()
    energy = report["power_energy"]
    assert energy["available"] is True
    assert energy["phases"]["prefill"]["energy_j"] is not None
    assert energy["phases"]["prefill"]["tokens"] is not None
    assert energy["phases"]["prefill"]["energy_per_token_j"] is not None
    assert energy["total"]["energy_j"] is not None

    ref = json.loads((out.parent / "power-log-ref.json").read_text())
    assert ref["status"] == "copied"
    assert ref["copy"] == "raw/power-1hz.csv"
    assert ref["sha256"] == hashlib.sha256(log.read_bytes()).hexdigest()
    assert ref["bytes"] == log.stat().st_size
    assert (out.parent / "raw" / "power-1hz.csv").read_bytes() == log.read_bytes()


def test_peer_run_out_power_log_copied_and_parsed(server, tmp_path):
    base = server(ttft_ms=1.0, itl_ms=1.0, tokens=8, timings_tokens=True)
    targets = tmp_path / "out" / "targets.json"
    targets.parent.mkdir(parents=True)
    targets.write_text(json.dumps([
        {"id": "only", "endpoint": base, "model": "mock",
         "gpu_uuids": ["GPU-X"], "slots": 1, "weight": 1.0},
    ]))
    out = targets.parent / "peer.json"
    log = tmp_path / "power-1hz.csv"
    log.write_text(_csv_1hz(), encoding="utf-8")
    main(["peer-run", "--targets", str(targets), "--arm", "B_Test",
          "--pair-id", "b1-pair", "--client-count", "1",
          "--context", "1k", "--output-tokens", "8",
          "--requests-per-client", "1", "--out", str(out),
          "--power-log", str(log)])
    doc = json.loads(out.read_text())
    assert doc["power_series"]["available"] is True
    assert doc["power_energy"]["phases"]["peer_run"]["energy_j"] is not None
    ref = json.loads((out.parent / "power-log-ref.json").read_text())
    assert ref["status"] == "copied"
    assert (out.parent / "raw" / "power-1hz.csv").read_bytes() == log.read_bytes()


def test_missing_power_log_fails_closed_before_measuring(server, tmp_path):
    out = tmp_path / "out" / "results.json"
    cfg = tmp_path / "cfg.json"
    cfg.write_text(json.dumps(FAST))
    missing = tmp_path / "does-not-exist.csv"
    with pytest.raises(SystemExit) as exc:
        main(["run", "--endpoint", server(), "--model", "mock",
              "--config", str(cfg), "--prefill", "--out", str(out),
              "--no-html", "--no-system-sampling",
              "--power-log", str(missing)])
    assert "power log unreadable" in str(exc.value)
    assert not out.exists()
    assert not (out.parent / "power-log-ref.json").exists()


def test_write_run_bundle_missing_power_log_raises(tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    prov = {"schema_version": 4}
    with pytest.raises(power.PowerLogError):
        storage.write_run_bundle(
            run_dir, report={}, markdown="# x\n", provenance=prov,
            power_log_source=tmp_path / "nope.csv")
    assert not (run_dir / "report.json").exists()
    assert not (run_dir / "power-log-ref.json").exists()


def test_attach_power_without_log_is_honest_unavailable(tmp_path):
    class Args:
        power_log = None
        note = []

    report: dict = {}
    from betterbench import cli
    cli._attach_power(report, Args(), {"phases": {
        "prefill": {"start": 1.0, "end": 2.0, "tokens": 10}}})
    assert report["power_series"]["available"] is False
    assert "no power log supplied" in report["power_series"]["reason"]
    assert report["power_energy"]["available"] is False
    assert report["power_energy"]["phases"]["prefill"]["energy_j"] is None


def test_multi_gpu_same_timestamp_keeps_series_and_sums_energy():
    """400 W GPU-A + 80 W GPU-B at the same timestamps x 1 s -> 480 J total."""
    text = (
        "2026-12-31T12:00:00Z, 0, GPU-A, 95, 1800, 400.0, 60, 9000\n"
        "2026-12-31T12:00:00Z, 1, GPU-B, 95, 1800, 80.0, 60, 9000\n"
        "2026-12-31T12:00:01Z, 0, GPU-A, 95, 1800, 400.0, 60, 9000\n"
        "2026-12-31T12:00:01Z, 1, GPU-B, 95, 1800, 80.0, 60, 9000\n"
    )
    series = power.parse_power_csv(text)
    assert series["available"] is True
    assert series["gpu_count"] == 2
    assert set(series["gpus"]) == {"GPU-A", "GPU-B"}
    assert series["gpus"]["GPU-A"]["gpu_index"] == 0
    assert series["gpus"]["GPU-B"]["gpu_index"] == 1
    assert series["gpus"]["GPU-A"]["mean_w"] == pytest.approx(400.0)
    assert series["gpus"]["GPU-B"]["mean_w"] == pytest.approx(80.0)
    assert series["duplicate_rows"] == 0
    assert series["samples"][0]["missing_gpus"] == []

    start = series["t0_epoch_s"]
    result = power.energy_windows(series, {
        "phase": {"start": start, "end": start + 1.0, "tokens": 10},
    })["phase"]
    assert result["per_gpu"]["GPU-A"]["energy_j"] == pytest.approx(
        400.0, abs=1e-9)
    assert result["per_gpu"]["GPU-B"]["energy_j"] == pytest.approx(
        80.0, abs=1e-9)
    assert result["energy_j"] == pytest.approx(480.0, abs=1e-9)
    assert result["energy_per_token_j"] == pytest.approx(48.0)
    assert result["gpus_missing"] == []
    assert result["all_gpus_covered"] is True


def test_mixed_intervals_phase_coverage_per_gpu_none_not_zero():
    """GPU-B is sparse: missing samples and uncovered phases are explicit."""
    text = (
        "2026-12-31T12:00:00Z, 0, GPU-A, 95, 1800, 400.0, 60, 9000\n"
        "2026-12-31T12:00:00Z, 1, GPU-B, 95, 1800, 80.0, 60, 9000\n"
        "2026-12-31T12:00:01Z, 0, GPU-A, 95, 1800, 400.0, 60, 9000\n"
        "2026-12-31T12:00:02Z, 0, GPU-A, 95, 1800, 400.0, 60, 9000\n"
        "2026-12-31T12:00:02Z, 1, GPU-B, 95, 1800, 80.0, 60, 9000\n"
        "2026-12-31T12:00:03Z, 0, GPU-A, 95, 1800, 400.0, 60, 9000\n"
    )
    series = power.parse_power_csv(text)
    assert series["gpus"]["GPU-A"]["missing_samples"] == 0
    assert series["gpus"]["GPU-B"]["missing_samples"] == 2
    assert series["gpus"]["GPU-B"]["sample_coverage"] == pytest.approx(0.5)
    assert series["samples"][1]["missing_gpus"] == ["GPU-B"]

    start = series["t0_epoch_s"]
    result = power.energy_windows(series, {
        "full": {"start": start, "end": start + 3.0, "tokens": 10},
        "tail": {"start": start + 2.0, "end": start + 3.0, "tokens": 10},
    })
    full = result["full"]
    assert full["per_gpu"]["GPU-A"]["energy_j"] == pytest.approx(
        1200.0, abs=1e-9)
    assert full["per_gpu"]["GPU-B"]["energy_j"] == pytest.approx(
        160.0, abs=1e-9)
    assert full["per_gpu"]["GPU-B"]["covered_s"] == pytest.approx(2.0)
    assert full["per_gpu"]["GPU-B"]["coverage_fraction"] == pytest.approx(
        2.0 / 3.0)
    assert full["energy_j"] == pytest.approx(1360.0, abs=1e-9)

    tail = result["tail"]
    assert tail["per_gpu"]["GPU-A"]["energy_j"] == pytest.approx(
        400.0, abs=1e-9)
    assert tail["per_gpu"]["GPU-A"]["covered_s"] == pytest.approx(1.0)
    assert tail["per_gpu"]["GPU-A"]["coverage_fraction"] == pytest.approx(1.0)
    assert tail["per_gpu"]["GPU-B"]["energy_j"] is None
    assert tail["per_gpu"]["GPU-B"]["covered_s"] is None
    assert tail["per_gpu"]["GPU-B"]["coverage_fraction"] is None
    assert tail["energy_j"] == pytest.approx(400.0, abs=1e-9)
    assert tail["gpus_missing"] == ["GPU-B"]
    assert tail["all_gpus_covered"] is False


def test_duplicate_gpu_timestamp_is_counted_not_silent():
    text = (
        "2026-12-31T12:00:00Z, 0, GPU-A, 95, 1800, 400.0, 60, 9000\n"
        "2026-12-31T12:00:00Z, 0, GPU-A, 95, 1800, 410.0, 60, 9000\n"
        "2026-12-31T12:00:01Z, 0, GPU-A, 95, 1800, 400.0, 60, 9000\n"
    )
    series = power.parse_power_csv(text)
    assert series["duplicate_rows"] == 1
    assert series["gpus"]["GPU-A"]["n"] == 2

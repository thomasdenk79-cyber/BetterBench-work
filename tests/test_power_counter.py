"""Additive NVML cumulative-energy-counter path tests (P0-2 follow-up)."""
from __future__ import annotations

import json
from datetime import datetime, timezone

import pytest

from betterbench import cli, power_counter


def _counter_csv(start: float, rates_w: dict[str, float], seconds: int = 10,
                 *, header: bool = True) -> str:
    """Synthetic cumulative mJ counters with constant watt rates."""
    lines = []
    if header:
        lines.append("timestamp,uuid,energy_mJ_total")
    accum = {uuid: 100_000.0 for uuid in rates_w}
    for i in range(seconds):
        ts = datetime.fromtimestamp(start + i, timezone.utc).strftime(
            "%Y-%m-%dT%H:%M:%S.000Z")
        for uuid, watt in rates_w.items():
            lines.append(f"{ts},{uuid},{accum[uuid]:.0f}")
            accum[uuid] += watt * 1000.0
    return "\n".join(lines) + "\n"


def _simple_doc(*, total_window=(1001.0, 1011.0)) -> dict:
    return {
        "schema": "smart-run/1", "status": "complete",
        "run": {
            "model": "m-test", "endpoint": "http://127.0.0.1:18088/v1",
            "duration_s": 10.0, "wall_offset_s": 1000.0,
            "wall_start": 1.0, "wall_end": 11.0,
        },
        "events": [
            {"event": "run_started", "t_ns": 0},
            {"event": "run_ended", "t_ns": 10_000_000_000},
        ],
        "measurements": [],
        "sessions": [],
        "power_energy": {
            "total": {"start": total_window[0], "end": total_window[1],
                      "tokens": None, "token_basis": None},
            "stages": {"prose": {"start": total_window[0],
                                 "end": total_window[1],
                                 "tokens": None, "token_basis": None}},
        },
    }


def _power_csv(start: float, watt: float = 400.0, seconds: int = 12) -> str:
    lines = []
    for i in range(seconds):
        ts = datetime.fromtimestamp(start + i, timezone.utc).strftime(
            "%Y-%m-%dT%H:%M:%S.000Z")
        lines.append(f"{ts}, 0, GPU-A, 95, 1800, {watt}, 60, 9000")
    return "\n".join(lines) + "\n"


def test_parse_counter_csv_basic_and_gap_duplicate_counts():
    text = (
        "timestamp,uuid,energy_mJ_total\n"
        "2026-12-31T12:00:00.000Z,GPU-A,1000\n"
        "2026-12-31T12:00:00.000Z,GPU-A,9999\n"  # duplicate keeps first
        "INVALID_COUNTER_GAP, 2026-12-31T12:00:01.000Z, gap_s=1.000\n"
        "2026-12-31T12:00:02.000Z,GPU-A,3000\n"
        "bad,GPC-A,1\n"
    )
    parsed = power_counter.parse_counter_csv(text)
    assert parsed["available"] is True
    assert parsed["gpu_uuids"] == ["GPU-A"]
    assert parsed["duplicate_rows"] == 1
    assert parsed["rows_skipped"] == 1
    assert parsed["invalid_counter_gap_count"] == 1
    gpu = parsed["gpus"]["GPU-A"]
    assert [s["energy_mj_total"] for s in gpu["samples"]] == [1000.0, 3000.0]
    assert gpu["delta_mj"] == 2000.0
    assert parsed["reset_detected"] is False


def test_parse_counter_csv_requires_header_columns():
    parsed = power_counter.parse_counter_csv("a,b,c\n1,2,3\n")
    assert parsed["available"] is False
    assert "header must name" in parsed["reason"]
    empty = power_counter.parse_counter_csv("")
    assert empty["reason"] == power_counter.EMPTY_COUNTER_REASON


def test_counter_delta_constant_power_window():
    start = 1000.0
    series = power_counter.parse_counter_csv(
        _counter_csv(start, {"GPU-A": 400.0}, seconds=12))
    win = power_counter.energy_windows(series, {
        "total": {"start": 1001.0, "end": 1011.0, "tokens": 5}})
    total = win["total"]
    assert total["method"] == "counter_delta"
    assert total["energy_j"] == pytest.approx(400.0 * 10.0, rel=1e-9)
    assert total["coverage_fraction"] == pytest.approx(1.0)
    assert total["all_gpus_covered"] is True
    assert total["reset_detected"] is False
    assert total["energy_per_token_j"] == pytest.approx(800.0)


def test_counter_window_outside_samples_is_clipped_with_coverage():
    start = 1000.0
    series = power_counter.parse_counter_csv(
        _counter_csv(start, {"GPU-A": 200.0}, seconds=6))
    win = power_counter.energy_windows(series, {
        "total": {"start": 998.0, "end": 1008.0}})["total"]
    assert win["energy_j"] == pytest.approx(200.0 * 5.0, rel=1e-9)
    assert win["covered_s"] == pytest.approx(5.0)
    assert win["coverage_fraction"] == pytest.approx(0.5)
    assert win["reason"] is None


def test_counter_reset_in_window_is_null_with_reason():
    series = power_counter.parse_counter_csv(
        "timestamp,uuid,energy_mJ_total\n"
        "1970-01-01T00:16:40.000Z,GPU-A,500000\n"
        "1970-01-01T00:16:41.000Z,GPU-A,900000\n"
        "1970-01-01T00:16:42.000Z,GPU-A,100000\n"
        "1970-01-01T00:16:43.000Z,GPU-A,500000\n")
    assert series["reset_detected"] is True
    assert len(series["resets"]) == 1
    win = power_counter.energy_windows(series, {
        "total": {"start": 1000.0, "end": 1003.0}})["total"]
    assert win["energy_j"] is None
    assert win["reset_detected"] is True
    assert win["reason"] == "counter reset/wrap in window"
    assert win["per_gpu"]["GPU-A"]["reason"] == "counter reset/wrap in window"


def test_counter_reset_before_window_does_not_poison_later_window():
    series = power_counter.parse_counter_csv(
        "timestamp,uuid,energy_mJ_total\n"
        "1970-01-01T00:16:40.000Z,GPU-A,500000\n"
        "1970-01-01T00:16:41.000Z,GPU-A,100000\n"
        "1970-01-01T00:16:42.000Z,GPU-A,500000\n"
        "1970-01-01T00:16:43.000Z,GPU-A,900000\n")
    win = power_counter.energy_windows(series, {
        "total": {"start": 1001.5, "end": 1003.0}})["total"]
    assert win["reset_detected"] is False
    assert win["energy_j"] == pytest.approx(400.0 * 1.5, rel=1e-9)


def test_counter_multi_gpu_partial_coverage_is_null_not_hidden():
    text = (
        "timestamp,uuid,energy_mJ_total\n"
        "1970-01-01T00:16:40.000Z,GPU-A,100000\n"
        "1970-01-01T00:16:40.000Z,GPU-B,5000\n"
        "1970-01-01T00:16:41.000Z,GPU-A,500000\n"
        "1970-01-01T00:16:42.000Z,GPU-A,900000\n"
    )
    series = power_counter.parse_counter_csv(text)
    win = power_counter.energy_windows(series, {
        "total": {"start": 1000.0, "end": 1002.0}})["total"]
    assert win["energy_j"] is None
    assert win["gpus_missing"] == ["GPU-B"]
    assert "gpus_missing" in (win["reason"] or "")
    assert win["per_gpu"]["GPU-A"]["energy_j"] == pytest.approx(800.0)
    # Missing GPU contributes zero coverage (worst-GPU rule), never 1.0.
    assert win["coverage_fraction"] == pytest.approx(0.0)
    assert win["covered_s"] == pytest.approx(0.0)


def test_counter_reset_boundary_at_start_or_after_window_not_poisoned():
    # Reset segment ends exactly at the window start: window begins on the
    # post-reset sample and is fully valid.
    series = power_counter.parse_counter_csv(
        "timestamp,uuid,energy_mJ_total\n"
        "1970-01-01T00:16:40.000Z,GPU-A,500000\n"
        "1970-01-01T00:16:41.000Z,GPU-A,100000\n"
        "1970-01-01T00:16:42.000Z,GPU-A,500000\n"
        "1970-01-01T00:16:43.000Z,GPU-A,900000\n")
    win = power_counter.energy_windows(series, {
        "total": {"start": 1001.0, "end": 1003.0}})["total"]
    assert win["reset_detected"] is False
    assert win["reason"] is None
    assert win["energy_j"] == pytest.approx(800.0, rel=1e-9)
    # Reset segment starts exactly at window end (reset strictly after it).
    series2 = power_counter.parse_counter_csv(
        "timestamp,uuid,energy_mJ_total\n"
        "1970-01-01T00:16:40.000Z,GPU-A,100000\n"
        "1970-01-01T00:16:41.000Z,GPU-A,500000\n"
        "1970-01-01T00:16:42.000Z,GPU-A,900000\n"
        "1970-01-01T00:16:43.000Z,GPU-A,100000\n")
    win2 = power_counter.energy_windows(series2, {
        "total": {"start": 1000.0, "end": 1002.0}})["total"]
    assert win2["reset_detected"] is False
    assert win2["energy_j"] == pytest.approx(800.0, rel=1e-9)


def test_crosscheck_trapezoid_reports_diff_without_mutating():
    counter_win = {"energy_j": 4000.0, "coverage_fraction": 1.0,
                   "duration_s": 10.0}
    power_win = {"energy_j": 3900.0, "coverage_fraction": 1.0,
                 "duration_s": 10.0}
    check = power_counter.crosscheck_trapezoid(counter_win, power_win)
    assert check["comparable"] is True
    assert check["absolute_diff_j"] == pytest.approx(100.0)
    assert check["relative_diff_pct"] == pytest.approx(100.0 * 100.0 / 3900.0)
    assert counter_win["energy_j"] == 4000.0
    missing = power_counter.crosscheck_trapezoid({"energy_j": None},
                                                 power_win)
    assert missing["comparable"] is False
    assert missing["reason"] == "counter or trapezoid energy unavailable"
    # Partial coverage is not comparable with a full-coverage window.
    partial = power_counter.crosscheck_trapezoid(
        {"energy_j": 2000.0, "coverage_fraction": 0.5, "duration_s": 10.0},
        power_win)
    assert partial["comparable"] is False
    assert "incomplete coverage" in partial["reason"]
    # Different window durations are not comparable even at full coverage.
    duration = power_counter.crosscheck_trapezoid(
        {"energy_j": 2000.0, "coverage_fraction": 1.0, "duration_s": 5.0},
        power_win)
    assert duration["comparable"] is False
    assert "durations differ" in duration["reason"]
    # Missing coverage metadata is honestly not comparable.
    no_cov = power_counter.crosscheck_trapezoid({"energy_j": 4000.0},
                                                power_win)
    assert no_cov["comparable"] is False
    assert "coverage_fraction unavailable" in no_cov["reason"]


def test_power_attach_counter_log_is_additive_and_does_not_change_trapezoid(
        tmp_path):
    doc_path = tmp_path / "report.json"
    doc_path.write_text(json.dumps(_simple_doc()), encoding="utf-8")
    prov_path = doc_path.with_suffix(".provenance.json")
    prov_path.write_text(json.dumps({"model": "m-test"}), encoding="utf-8")
    power_csv = tmp_path / "power.csv"
    power_csv.write_text(_power_csv(1000.0, seconds=14), encoding="utf-8")
    counter_csv = tmp_path / "counter.csv"
    counter_csv.write_text(_counter_csv(1000.0, {"GPU-A": 420.0}, seconds=14),
                           encoding="utf-8")
    cli.main(["power-attach", str(doc_path), "--power-log", str(power_csv),
              "--counter-log", str(counter_csv), "--no-update-check"])
    out = json.loads(doc_path.read_text(encoding="utf-8"))
    # Existing 1-Hz trapezoid energy is unchanged by the counter attachment.
    assert out["power_energy"]["total"]["energy_j"] == pytest.approx(
        400.0 * 10.0, rel=1e-6)
    counter = out["power_counter"]
    assert counter["series"]["available"] is True
    assert counter["energy"]["total"]["method"] == "counter_delta"
    assert counter["energy"]["total"]["energy_j"] == pytest.approx(
        420.0 * 10.0, rel=1e-9)
    assert counter["energy"]["stages"]["prose"]["energy_j"] == pytest.approx(
        420.0 * 10.0, rel=1e-9)
    check = counter["crosscheck_vs_trapezoid"]["total"]
    assert check["comparable"] is True
    assert check["relative_diff_pct"] == pytest.approx(5.0, rel=1e-3)
    assert json.loads(prov_path.read_text(encoding="utf-8"))[
        "counter_log_path"] == str(counter_csv)
    # Same normalized model feeds HTML and Markdown renderers.
    md = doc_path.with_suffix(".md").read_text(encoding="utf-8")
    html = doc_path.with_suffix(".html").read_text(encoding="utf-8")
    for needle in ("NVML Counter-Delta Energie J", "4,200.000",
                   "NVML Counter Crosscheck vs 1-Hz Trapez",
                   "comparable=True", "5.000 %"):
        assert needle in md, needle
        assert needle in html, needle


def test_power_attach_bad_counter_log_fails_closed(tmp_path):
    doc_path = tmp_path / "report.json"
    original = _simple_doc()
    doc_path.write_text(json.dumps(original), encoding="utf-8")
    power_csv = tmp_path / "power.csv"
    power_csv.write_text(_power_csv(999.0), encoding="utf-8")
    with pytest.raises(SystemExit):
        cli.main(["power-attach", str(doc_path), "--power-log", str(power_csv),
                  "--counter-log", str(tmp_path / "missing.csv"),
                  "--no-update-check"])
    assert json.loads(doc_path.read_text(encoding="utf-8")) == original

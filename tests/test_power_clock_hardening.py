"""Architect hardening: power-gap no interpolation, coverage min, clock domains,
power-attach CLI and report model/render reconciliation."""
from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path

import pytest

from betterbench import cli, fairness, power, trajectory
from betterbench.report import render_markdown
from betterbench.html_report import render_html


def _csv_covering(start: float, seconds: int = 14, *, two_gpus: bool = True) -> str:
    lines = []
    for i in range(seconds):
        ts = datetime.fromtimestamp(start + i, timezone.utc).strftime(
            "%Y-%m-%dT%H:%M:%S.000Z")
        lines.append(f"{ts}, 0, GPU-A, 95, 1800, 400.0, 60, 9000")
        if two_gpus:
            lines.append(f"{ts}, 1, GPU-B, 10, 1200, 80.0, 55, 100")
    return "\n".join(lines) + "\n"


def _doc(*, offset=1000.0, total_window=(1001.0, 1011.0),
         with_wall_offset=True) -> dict:
    run = {
        "model": "m-test", "endpoint": "http://127.0.0.1:18088/v1",
        "duration_s": 10.0, "cx": 1, "admitted_agents": ["A1"],
        "corpus_hash": "a" * 64, "clock_id": "monotonic_ns:seam",
        "wall_origin_monotonic_s": 50.0, "wall_start": 1.0, "wall_end": 11.0,
    }
    if with_wall_offset:
        run["wall_offset_s"] = offset
    events = [
        {"seq": 0, "event": "run_started", "t_ns": 0, "clock_id": "monotonic_ns:seam"},
        {"seq": 1, "event": "session_admitted", "agent_id": "A1",
         "t_ns": 1_000_000_000, "clock_id": "monotonic_ns:seam"},
        {"seq": 2, "event": "session_ended", "agent_id": "A1",
         "t_ns": 10_000_000_000, "clock_id": "monotonic_ns:seam"},
        {"seq": 3, "event": "run_ended", "t_ns": 10_000_000_000,
         "clock_id": "monotonic_ns:seam"},
    ]
    measurement = {
        "agent_id": "A1", "session_id": "S-A1", "replicate": 1,
        "category": "prose", "stage": "prose", "kind": "productive",
        "turn_kind": "productive", "turn": 1, "cycle": 1, "block": 1,
        "block_id": "prose", "generation": 0, "spec_mode": "default",
        "prompt_tokens": 10, "completion_tokens": 20, "wall_ms": 1000.0,
        "ttft_ms": 100.0, "start_monotonic_ms": 1001.0,
        "end_monotonic_ms": 2002.0,
        "finish_reason": "stop", "terminal_status": "stop",
        "context_off_target": False, "postflight_headroom_ok": True,
        "status": "ok", "client_count": 1, "quality_verified": True,
        "quality_verified_source": "captured_model_text",
        "quality_reason": None, "useful_turn": True,
        "excluded_from_aggregates": False,
    }
    return {
        "schema": "smart-run/1", "status": "complete", "run": run,
        "events": events, "measurements": [measurement], "sessions": [],
        "power_energy": {
            "total": {"start": total_window[0], "end": total_window[1],
                      "tokens": None, "token_basis": None},
            "stages": {"prose": {"start": total_window[0], "end": total_window[1],
                                 "tokens": None, "token_basis": None}},
        },
    }


def test_energy_gap_is_not_interpolated(tmp_path):
    text = (
        "1970-01-01T00:16:40Z, 0, GPU-A, 1, 1, 200, 1, 1\n"
        "1970-01-01T00:16:41Z, 0, GPU-A, 1, 1, 200, 1, 1\n"
        "1970-01-01T00:16:45Z, 0, GPU-A, 1, 1, 200, 1, 1\n"
        "1970-01-01T00:16:46Z, 0, GPU-A, 1, 1, 200, 1, 1\n"
    )
    series = power.parse_power_csv(text)
    assert series["available"] is True
    series["power_gaps"] = [{"t_epoch_s": 1005.0, "gap_s": 4.0}]
    win = power.energy_windows(series, {
        "full": {"start": 1000.0, "end": 1006.0, "tokens": 2}})
    full = win["full"]
    # Only the two measured 1-second intervals contribute: 2 x 200 J.
    assert full["energy_j"] == pytest.approx(400.0, abs=1e-6)
    assert full["gap_detected"] is True
    assert full["coverage_fraction"] == pytest.approx(2.0 / 6.0)
    assert full["energy_per_token_j"] == pytest.approx(200.0)


def test_energy_coverage_uses_worst_gpu_not_best():
    text = (
        "2026-12-31T12:00:00Z, 0, GPU-A, 95, 1800, 400.0, 60, 9000\n"
        "2026-12-31T12:00:00Z, 1, GPU-B, 95, 1800, 80.0, 60, 9000\n"
        "2026-12-31T12:00:01Z, 0, GPU-A, 95, 1800, 400.0, 60, 9000\n"
        "2026-12-31T12:00:02Z, 0, GPU-A, 95, 1800, 400.0, 60, 9000\n"
        "2026-12-31T12:00:02Z, 1, GPU-B, 95, 1800, 80.0, 60, 9000\n"
        "2026-12-31T12:00:03Z, 0, GPU-A, 95, 1800, 400.0, 60, 9000\n"
    )
    series = power.parse_power_csv(text)
    t0 = series["t0_epoch_s"]
    full = power.energy_windows(series, {
        "full": {"start": t0, "end": t0 + 3.0}})["full"]
    assert full["per_gpu"]["GPU-A"]["coverage_fraction"] == pytest.approx(1.0)
    assert full["per_gpu"]["GPU-B"]["coverage_fraction"] == pytest.approx(2.0 / 3.0)
    assert full["coverage_fraction"] == pytest.approx(2.0 / 3.0)
    assert full["covered_s"] == pytest.approx(2.0)


def test_clock_domains_are_distinct_for_recorder_and_telemetry():
    rec = trajectory._Recorder(clock=lambda: 100.0)
    assert rec.clock_id == "monotonic_ns:seam"
    assert rec.telemetry_clock_id() == "monotonic_ns:absolute"
    assert rec.telemetry_clock_id() != rec.clock_id
    rec.clock_id = "monotonic_ns:test"
    assert rec.telemetry_clock_id() == "monotonic_ns:test"


def test_wall_epoch_offset_refuses_missing_origin_and_groups_stay_null():
    groups = cli._smart_power_groups(_doc(), 1000.0, 1010.0, None)
    assert groups["stages"]["prose"]["start"] is None
    assert groups["stages"]["prose"]["end"] is None
    assert groups["total"]["start"] == 1000.0
    assert cli._wall_epoch_offset(1000.0, 50.0, None) is None


def test_power_attach_recomputes_energy_fairness_and_renders_one_model(tmp_path):
    doc_path = tmp_path / "report.json"
    doc_path.write_text(json.dumps(_doc()), encoding="utf-8")
    prov = {"schema_version": 4, "model": "m-test",
            "endpoint": "http://127.0.0.1:18088/v1",
            "corpus_hash": "a" * 64, "git_commit": "deadbeef",
            "power_log_path": None}
    doc_path.with_suffix(".provenance.json").write_text(
        json.dumps(prov), encoding="utf-8")
    csv = tmp_path / "power.csv"
    csv.write_text(_csv_covering(1000.0), encoding="utf-8")
    cli.main(["power-attach", str(doc_path), "--power-log", str(csv),
              "--no-update-check"])
    out = json.loads(doc_path.read_text(encoding="utf-8"))
    assert out["power_series"]["available"] is True
    assert out["power_series"]["gpu_count"] == 2
    assert out["power_energy"]["total"]["energy_j"] == pytest.approx(
        480.0 * 10.0, rel=1e-6)
    assert out["power_energy"]["total"]["coverage_fraction"] == pytest.approx(1.0)
    assert out["power_energy"]["stages"]["prose"]["energy_j"] == pytest.approx(
        480.0 * 10.0, rel=1e-6)
    assert out["fairness"]["energy_per_useful_task_j"] == pytest.approx(
        4800.0, rel=1e-6)
    md = doc_path.with_suffix(".md").read_text(encoding="utf-8")
    html = doc_path.with_suffix(".html").read_text(encoding="utf-8")
    assert "m-test" in md and "m-test" in html
    assert "not supplied (no power" not in md
    assert not re.search(r'(?:src|href)=["\']https?://|url\(https?://', html)
    prov_out = json.loads(
        doc_path.with_suffix(".provenance.json").read_text(encoding="utf-8"))
    assert prov_out["power_log_path"] == str(csv)


def test_power_attach_out_of_window_is_honest_null_with_reason(tmp_path):
    doc_path = tmp_path / "report.json"
    doc_path.write_text(json.dumps(_doc(total_window=(5000.0, 5010.0))),
                        encoding="utf-8")
    csv = tmp_path / "power.csv"
    csv.write_text(_csv_covering(1000.0), encoding="utf-8")
    cli.main(["power-attach", str(doc_path), "--power-log", str(csv),
              "--no-update-check"])
    out = json.loads(doc_path.read_text(encoding="utf-8"))
    total = out["power_energy"]["total"]
    assert total["energy_j"] is None
    assert total["reason"] == "no power samples overlap window"
    assert out["fairness"]["energy_per_useful_task_j"] is None
    assert "no power samples overlap window" in (
        out["fairness"]["energy_reason"] or "")
    md = doc_path.with_suffix(".md").read_text(encoding="utf-8")
    assert "not supplied (no power samples overlap window)" in md


def test_power_attach_without_epoch_offset_never_invents_wall_mapping(tmp_path):
    doc = _doc(with_wall_offset=False)
    doc["power_energy"] = {"total": {"start": None, "end": None,
                                     "tokens": None, "token_basis": None}}
    doc_path = tmp_path / "report.json"
    doc_path.write_text(json.dumps(doc), encoding="utf-8")
    csv = tmp_path / "power.csv"
    csv.write_text(_csv_covering(1000.0), encoding="utf-8")
    cli.main(["power-attach", str(doc_path), "--power-log", str(csv),
              "--no-update-check"])
    out = json.loads(doc_path.read_text(encoding="utf-8"))
    assert "wall_offset_s" not in out["run"]
    assert out["power_energy"]["total"]["energy_j"] is None
    assert "window needs numeric start < end" in (
        out["power_energy"]["total"]["reason"] or "")


def test_report_loads_out_sidecar_provenance_and_fixes_per_c_table(tmp_path):
    doc = _doc()
    doc["run"]["model"] = None
    doc["run"]["endpoint"] = None
    for m in doc["measurements"]:
        m["quality_verified"] = None
        m["quality_verified_source"] = None
        m["useful_turn"] = False
    doc_path = tmp_path / "report.json"
    doc_path.write_text(json.dumps(doc), encoding="utf-8")
    doc_path.with_suffix(".provenance.json").write_text(json.dumps({
        "model": "from-provenance", "endpoint": "http://example.invalid/v1",
        "corpus_hash": "b" * 64, "git_commit": "abc123"}), encoding="utf-8")
    md = render_markdown(doc, detail="full", source_path=str(doc_path))
    html = render_html(doc, detail="full", source_path=str(doc_path))
    assert "from-provenance" in md and "from-provenance" in html
    assert "corpus hash is not a full SHA-256" not in md
    # Exactly one per-C row, no duplicated C1/1 split or bogus missing reason.
    assert md.count("| C1 |") == 1
    assert "fairness.scaling_by_concurrency entry missing" not in md
    assert "Useful completions/s (N_useful / wall_s) | not supplied (" in md


def test_scaling_useful_rate_is_null_with_reason_when_unverified():
    doc = _doc()
    for m in doc["measurements"]:
        m["quality_verified"] = None
        m["quality_verified_source"] = None
        m["useful_turn"] = False
    fair = fairness.fairness_summary(doc)
    entry = fair["scaling_by_concurrency"]["1"]
    assert entry["useful_rate_c"] is None
    assert entry["useful_rate_c_reason"]


def test_load_provenance_prefers_stem_specific_sidecar(tmp_path):
    from betterbench import b4_report
    doc_path = tmp_path / "report.json"
    doc_path.write_text("{}", encoding="utf-8")
    doc_path.with_suffix(".provenance.json").write_text(
        json.dumps({"model": "specific"}), encoding="utf-8")
    (tmp_path / "provenance.json").write_text(
        json.dumps({"model": "generic"}), encoding="utf-8")
    loaded = b4_report.load_provenance(str(doc_path))
    assert loaded["model"] == "specific"
    # power-attach must update/read the stem-specific sidecar, not generic.
    csv = tmp_path / "power.csv"
    csv.write_text(_csv_covering(1000.0), encoding="utf-8")
    cli.main(["power-attach", str(doc_path), "--power-log", str(csv),
              "--no-update-check"])
    specific = json.loads(
        doc_path.with_suffix(".provenance.json").read_text(encoding="utf-8"))
    generic = json.loads((tmp_path / "provenance.json").read_text(encoding="utf-8"))
    assert specific["power_log_path"] == str(csv)
    assert generic == {"model": "generic"}


def test_wall_offset_rejects_non_finite_and_saved_windows_reject_nan():
    assert cli._wall_epoch_offset(1000.0, 50.0, float("nan")) is None
    assert cli._wall_epoch_offset(1000.0, 50.0, float("inf")) is None
    doc = _doc()
    doc["run"]["wall_offset_s"] = float("nan")
    doc["power_energy"]["total"]["start"] = float("nan")
    groups = cli._saved_power_groups(doc)
    assert groups["total"]["start"] is None
    assert groups["total"]["end"] is None


def test_null_offset_stage_windows_carry_local_reason():
    groups = cli._smart_power_groups(_doc(), 1000.0, 1010.0, None)
    stage = groups["stages"]["prose"]
    assert stage["start"] is None and stage["end"] is None
    assert stage["stage_windows_reason"]
    assert stage["start_reason"] == stage["stage_windows_reason"]
    assert stage["end_reason"] == stage["stage_windows_reason"]


def test_power_attach_no_html_warns_when_stale_html_exists(tmp_path, capsys):
    doc_path = tmp_path / "report.json"
    doc_path.write_text(json.dumps(_doc()), encoding="utf-8")
    stale = doc_path.with_suffix(".html")
    stale.write_text("<html>stale numbers</html>", encoding="utf-8")
    csv = tmp_path / "power.csv"
    csv.write_text(_csv_covering(1000.0), encoding="utf-8")
    cli.main(["power-attach", str(doc_path), "--power-log", str(csv),
              "--no-html", "--no-update-check"])
    out = capsys.readouterr().out
    assert "warning: --no-html left stale HTML unchanged:" in out
    assert stale.read_text(encoding="utf-8") == "<html>stale numbers</html>"


def test_power_attach_preserves_specific_quality_useful_reason(tmp_path):
    doc = _doc()
    m = doc["measurements"][0]
    m["quality_verified"] = False
    m["quality_verified_source"] = None
    m["quality_reason"] = "probe failure or unknown result"
    m["useful_turn"] = False
    doc_path = tmp_path / "report.json"
    doc_path.write_text(json.dumps(doc), encoding="utf-8")
    csv = tmp_path / "power.csv"
    csv.write_text(_csv_covering(1000.0), encoding="utf-8")
    cli.main(["power-attach", str(doc_path), "--power-log", str(csv),
              "--no-update-check"])
    out = json.loads(doc_path.read_text(encoding="utf-8"))
    reason = (out["fairness"]["useful_completions_per_s_reason"] or "")
    assert "quality_verified true=0 of 1 present" in reason
    assert "source absent" not in reason

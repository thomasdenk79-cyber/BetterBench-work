"""Standalone NVML counter producer tests (injected reader, no GPU needed)."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from betterbench import power_counter

_PATH = Path(__file__).resolve().parents[1] / "tools" / "g2" / \
    "power_counter_sidecar.py"
_SPEC = importlib.util.spec_from_file_location("power_counter_sidecar", _PATH)
sidecar = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(sidecar)


class _SeqReader:
    def __init__(self, values, error_at=None):
        self.values = list(values)
        self.calls = 0
        self.error_at = set(error_at or ())

    def read(self):
        self.calls += 1
        if self.calls in self.error_at:
            raise sidecar.CounterQueryError("mock NVML failure")
        return {uuid: value for uuid, value in self.values[
            min(self.calls - 1, len(self.values) - 1)].items()}


def test_producer_writes_parseable_counter_csv(tmp_path):
    out = tmp_path / "power_counter.csv"
    values = [{"GPU-A": 1000.0 + 400 * i} for i in range(100)]
    reader = _SeqReader(values)
    summary = sidecar.run_counter_sidecar(
        uuids=["GPU-A"], out=out, interval=0.05, duration=0.12,
        counter_reader=reader)
    assert summary["samples"] >= 2
    assert summary["gaps"] == 0
    assert summary["failed_queries"] == 0
    lines = out.read_text(encoding="utf-8").splitlines()
    assert lines[0] == "timestamp,uuid,energy_mJ_total"
    parsed = power_counter.parse_counter_csv(out.read_text(encoding="utf-8"))
    assert parsed["available"] is True
    assert parsed["gpu_uuids"] == ["GPU-A"]
    assert parsed["reset_detected"] is False
    gpu = parsed["gpus"]["GPU-A"]
    assert gpu["samples"][0]["energy_mj_total"] == 1000.0
    assert all(int(line.split(",")[2]) >= 1000 for line in lines[1:])


def test_producer_records_gap_marker_on_failed_query(tmp_path):
    out = tmp_path / "power_counter.csv"
    values = [{"GPU-A": 1000.0 + 1000 * i} for i in range(100)]
    reader = _SeqReader(values, error_at={2})
    summary = sidecar.run_counter_sidecar(
        uuids=["GPU-A"], out=out, interval=0.05, duration=0.2,
        counter_reader=reader)
    assert summary["failed_queries"] >= 1
    text = out.read_text(encoding="utf-8")
    assert "INVALID_COUNTER_GAP" in text
    parsed = power_counter.parse_counter_csv(text)
    assert parsed["available"] is True
    assert parsed["invalid_counter_gap_count"] >= 1
    assert parsed["rows_skipped"] == 0


def test_producer_initial_failure_is_fail_closed(tmp_path):
    out = tmp_path / "power_counter.csv"
    reader = _SeqReader([{"GPU-A": 1000.0}], error_at={1})
    with pytest.raises(sidecar.SidecarError):
        sidecar.run_counter_sidecar(
            uuids=["GPU-A"], out=out, interval=0.05, duration=0.1,
            counter_reader=reader)
    assert not out.exists()
    assert list(tmp_path.iterdir()) == []


def test_producer_never_overwrites_existing_output(tmp_path):
    out = tmp_path / "power_counter.csv"
    out.write_text("keep\n", encoding="utf-8")
    with pytest.raises(sidecar.SidecarError):
        sidecar.run_counter_sidecar(
            uuids=["GPU-A"], out=out, interval=0.05, duration=0.1,
            counter_reader=_SeqReader([{"GPU-A": 1000.0}]))
    assert out.read_text(encoding="utf-8") == "keep\n"


def test_producer_rejects_bad_args(tmp_path):
    out = tmp_path / "power_counter.csv"
    with pytest.raises(sidecar.SidecarError):
        sidecar.run_counter_sidecar(
            uuids=["GPU-A", "GPU-A"], out=out,
            counter_reader=_SeqReader([{"GPU-A": 1.0}]))
    with pytest.raises(sidecar.SidecarError):
        sidecar.run_counter_sidecar(
            uuids=["GPU-A"], out=out, interval=0.0,
            counter_reader=_SeqReader([{"GPU-A": 1.0}]))
    with pytest.raises(sidecar.SidecarError):
        sidecar.run_counter_sidecar(
            uuids=["GPU-A"], out=out, duration=1.0, until_file="/tmp/x",
            counter_reader=_SeqReader([{"GPU-A": 1.0}]))

"""P0-4 S-step tests: server KV/expert telemetry collector against mock."""
from __future__ import annotations

import asyncio
import time

import pytest

from betterbench import growing, server_kv, trajectory
from betterbench.smart_schema import validate_smart_run

MINI = dict(
    cx=1, blocks=["prose"], block_increment_tokens=24,
    initial_context_tokens=16, hard_limit_tokens=96,
    reserve_output_tokens=16, reserve_summary_tokens=12,
    requested_trigger_tokens=80, compact_to_tokens=16,
    max_cycles_per_agent=1, max_running=1, seed=7,
)


class Result:
    def __init__(self, *, ok=True, error=None, text="answer",
                 prompt_tokens=32, completion_tokens=8):
        self.ok = ok
        self.error = error
        self.text = text
        self.timings = {"cache_n": 0, "prompt_n": 16,
                        "prompt_per_second": 1000.0,
                        "predicted_n": 8, "predicted_ms": 80.0}
        self.prompt_tokens = prompt_tokens
        self.completion_tokens = completion_tokens
        self.ttft_ms = 10.0
        self.wall_ms = 90.0
        self.finish_reason = "stop"


class _Recorder:
    def __init__(self, now_ns):
        self.now_ns = now_ns

    def abs_now_ns(self):
        return self.now_ns


def _run(coro, timeout=20):
    return asyncio.run(asyncio.wait_for(coro, timeout))


def _fake_stream(monkeypatch):
    calls = []

    async def fake(endpoint, model, messages, **kw):
        calls.append(kw.get("prompt_id"))
        if "-compact-" in (kw.get("prompt_id") or ""):
            return Result(text="summary", completion_tokens=4,
                          prompt_tokens=max(
                              1, sum(len(str(m.get("content", "")))
                                     for m in messages) // 4))
        return Result(prompt_tokens=max(
            1, sum(len(str(m.get("content", "")))
                   for m in messages) // 4))

    monkeypatch.setattr(growing, "stream_chat", fake)
    return calls


def _full_mock(server):
    return server(
        ttft_ms=1.0, itl_ms=1.0, tokens=4, max_ctx=4096,
        kv_used_tokens=120, kv_capacity_tokens=200,
        kv_refused={"admit": 1, "grow": 2}, preempted=1, preemptions=3,
        expert_total=64, expert_resident_bytes=3 * 1024 * 1024,
        expert_lookups={"vram": 10, "ram": 5}, expert_slots=8,
        vram_parts={"experts": 1048576, "kv": 2097152, "other": 524288},
        context_limited=True, elastic_kv_ceiling=200, health_200=True)


def test_collector_maps_full_fields_from_mock_and_seam(server):
    url = _full_mock(server)
    provider = server_kv.BasaltTelemetryProvider(url, model="mock", timeout_s=2.0)
    sample = provider.poll_once(now_ns=10_000_000_000)
    assert sample["status"] == "ok" and sample["validity"] == "ok"
    assert sample["source"] == "metrics-json:/metrics"
    assert sample["unit"] == "tokens" and sample["scope"] == "model:mock"
    assert sample["t_ns"] == 10_000_000_000
    assert sample["kv_used_tokens"] == 120
    assert sample["kv_capacity_tokens"] == 200
    assert sample["ratio"] == pytest.approx(0.6)
    assert sample["kv_free_tokens"] == 80
    assert sample["kv_free_derived"] is True
    assert "derived" in sample["kv_free_source"]
    assert sample["kv_refused"] == 3
    assert sample["kv_refused_by_reason"] == {"admit": 1, "grow": 2}
    assert sample["preempted"] == 1
    assert sample["preemptions"] == 3
    assert sample["expert_total"] == 64
    assert sample["expert_resident_bytes"] == 3 * 1024 * 1024
    assert sample["expert_lookups"] == {"vram": 10, "ram": 5}
    assert sample["expert_counts"]["total"] == 64
    assert sample["vram_parts"][0]["name"] == "mock-gpu"
    assert sample["vram_parts"][0]["vram_parts"] == {
        "experts": 1048576, "kv": 2097152, "other": 524288}
    assert sample["vram_parts"][0]["expert_slots"] == 8
    assert sample["context_limited"] is True
    assert sample["context_limited_source"] == "health:/health"
    assert sample["elastic_kv_ceiling"] == 200
    assert sample["missing"] == []
    # /health + /v1/status probed at start
    assert len(provider._probes) == 1
    event = provider._probes[0]
    assert event["health"]["source"] == "health:/health"
    assert event["status"]["source"] == "v1-status:/v1/status"
    assert event["status"]["elastic_kv_ceiling"] == 200
    # trajectory telemetry_provider seam normalizes the same sample
    tele = trajectory._observe_telemetry(provider, _Recorder(10_000_000_000))
    assert tele["status"] == "ok"
    assert tele["kv_used"] == 120 and tele["kv_capacity"] == 200
    assert tele["ratio"] == pytest.approx(0.6)
    assert tele["scope"] == "model:mock"
    assert tele["source"] == "metrics-json:/metrics"
    # exported document carries timestamp + source series
    doc = provider.export_document()
    assert doc["schema"] == server_kv.SCHEMA
    assert doc["available"] is True
    assert doc["samples"] and all(
        isinstance(s["t_ns"], int) and s["source"] for s in doc["samples"])
    assert doc["summary"]["status"]["ok"] >= 1


def test_anomaly_over_capacity_is_preserved_not_clamped(server):
    url = server(ttft_ms=1.0, itl_ms=1.0, tokens=4, max_ctx=4096,
                 kv_used_tokens=250, kv_capacity_tokens=200,
                 elastic_kv_ceiling=200, context_limited=True, health_200=True)
    provider = server_kv.BasaltTelemetryProvider(url, model="mock", timeout_s=2.0)
    sample = provider.poll_once(now_ns=5_000_000_000)
    assert sample["status"] == "anomaly"
    assert sample["validity"] == "anomaly"
    assert sample["kv_used_tokens"] == 250
    assert sample["kv_capacity_tokens"] == 200
    assert sample["ratio"] == pytest.approx(1.25)
    assert sample["ratio"] > 1 and sample["kv_used_tokens"] > sample["kv_capacity_tokens"]
    assert "not clamped" in sample["reason"]
    tele = trajectory._observe_telemetry(provider, _Recorder(5_000_000_000))
    assert tele["status"] == "anomaly" and tele["ratio"] > 1


def test_missing_capacity_is_none_with_reason_no_proxy_from_max_context(server):
    url = server(ttft_ms=1.0, itl_ms=1.0, tokens=4, max_ctx=4096,
                 kv_used_tokens=120, kv_capacity_tokens=None,
                 elastic_kv_ceiling=None, context_limited=None, health_200=True)
    provider = server_kv.BasaltTelemetryProvider(url, model="mock", timeout_s=2.0)
    sample = provider.poll_once(now_ns=6_000_000_000)
    assert sample["status"] == "unknown"
    assert sample["kv_used_tokens"] == 120
    assert sample["kv_capacity_tokens"] is None
    assert sample["elastic_kv_ceiling"] is None
    assert sample["context_limited"] is None
    assert sample["max_context"] == 4096          # reported, never used as capacity
    assert sample["ratio"] is None
    assert sample["kv_free_tokens"] is None
    assert sample["kv_free_derived"] is False
    miss = {m["field"]: m["reason"] for m in sample["missing"]}
    assert "kv_capacity_tokens" in miss
    assert server_kv.CAPACITY_MISSING_REASON in miss["kv_capacity_tokens"]
    assert "kv_ceiling" in miss["elastic_kv_ceiling"]
    assert "kv_free_tokens" in miss
    assert sample["reason"] == server_kv.CAPACITY_MISSING_REASON
    tele = trajectory._observe_telemetry(provider, _Recorder(6_000_000_000))
    assert tele["status"] == "unknown"
    assert tele["kv_capacity"] is None
    assert "engine does not implement kv_ceiling()" in tele["reason"]
    # no max_context-derived capacity anywhere in the exported document
    doc = provider.export_document()
    assert all(s["kv_capacity_tokens"] is None for s in doc["samples"])
    assert doc["available"] is True  # used tokens present, capacity honestly null


def test_prometheus_text_fallback_when_metrics_json_unavailable(server):
    url = server(ttft_ms=1.0, itl_ms=1.0, tokens=4, max_ctx=4096,
                 kv_used_tokens=120, kv_capacity_tokens=200,
                 kv_refused={"admit": 1, "grow": 2}, preempted=2, preemptions=4,
                 expert_total=32, expert_resident_bytes=2 * 1024 * 1024,
                 expert_lookups={"vram": 10, "ram": 5},
                 vram_parts={"experts": 100, "kv": 200}, expert_slots=4,
                 elastic_kv_ceiling=200, context_limited=True, health_200=True,
                 metrics_json_unavailable=True)
    provider = server_kv.BasaltTelemetryProvider(url, model="mock", timeout_s=2.0)
    sample = provider.poll_once(now_ns=7_000_000_000)
    assert sample["source"] == "prometheus:/metrics?format=prometheus"
    assert sample["status"] == "ok"
    assert sample["kv_used_tokens"] == 120
    assert sample["kv_capacity_tokens"] == 200
    assert sample["kv_refused"] == 3
    assert sample["preempted"] == 2 and sample["preemptions"] == 4
    assert sample["expert_total"] == 32
    assert sample["expert_resident_bytes"] == 2 * 1024 * 1024
    assert sample["expert_lookups"]["vram"] == 10
    parts = sample["vram_parts"][0]["vram_parts"]
    assert parts == {"experts": 100, "kv": 200}
    assert sample["vram_parts"][0]["expert_slots"] == 4
    assert sample["context_limited"] is True
    assert sample["elastic_kv_ceiling"] == 200
    assert sample["elastic_kv_ceiling_source"] == "v1-status:/v1/status"


def test_endpoint_down_is_unknown_with_reason_and_trajectory_finishes(monkeypatch):
    provider = server_kv.BasaltTelemetryProvider(
        "http://127.0.0.1:1/v1", model="m", timeout_s=0.05)
    sample = provider.poll_once(now_ns=8_000_000_000)
    assert sample["status"] == "unknown"
    assert sample["kv_used_tokens"] is None
    assert sample["kv_capacity_tokens"] is None
    assert "metrics scrape failed" in sample["reason"]
    assert sample["missing"] and all(
        m["reason"] == sample["reason"] for m in sample["missing"])
    doc_series = provider.export_document()
    assert doc_series["available"] is False
    assert doc_series["reason"]
    assert doc_series["samples"][0]["source"] == "metrics-json:/metrics"
    assert doc_series["samples"][0]["t_ns"] == 8_000_000_000

    # Endpoint error inside the trajectory seam: run ends normally, telemetry
    # stays unknown with a reason and the sample series is persisted in doc.
    _fake_stream(monkeypatch)
    provider2 = server_kv.BasaltTelemetryProvider(
        "http://127.0.0.1:1/v1", model="m", timeout_s=0.05)
    doc = _run(trajectory.run_trajectory(
        "http://x", "m", **MINI, telemetry_provider=provider2))
    assert doc["status"] == "complete"
    assert validate_smart_run(doc) == []
    assert doc["measurements"]
    tele = doc["measurements"][0]["telemetry"]
    assert tele["status"] == "unknown" and tele["reason"]
    assert tele["kv_used"] is None and tele["kv_capacity"] is None
    assert "telemetry" in doc
    assert doc["telemetry"]["available"] is False
    assert doc["telemetry"]["samples"]
    assert all(s["source"] and isinstance(s["t_ns"], int)
               for s in doc["telemetry"]["samples"])
    assert doc["telemetry"]["summary"]["status"]["unknown"] >= 1


def test_trajectory_with_mock_provider_records_samples_and_seam_values(
        server, monkeypatch):
    url = _full_mock(server)
    provider = server_kv.BasaltTelemetryProvider(url, model="mock", timeout_s=2.0)
    _fake_stream(monkeypatch)
    doc = _run(trajectory.run_trajectory(
        url, "mock", **MINI, telemetry_provider=provider))
    assert doc["status"] == "complete"
    assert validate_smart_run(doc) == []
    assert doc["measurements"]
    first = doc["measurements"][0]["telemetry"]
    assert first["status"] == "ok"
    assert first["kv_used"] == 120 and first["kv_capacity"] == 200
    assert first["scope"] == "model:mock"
    assert doc["telemetry"]["schema"] == server_kv.SCHEMA
    assert doc["telemetry"]["available"] is True
    assert doc["telemetry"]["samples"]
    assert doc["telemetry"]["probes"]
    assert doc["telemetry"]["provider"]["poll_interval_s"] == 1.0
    assert "start/end" in doc["telemetry"]["provider"]["probe_policy"]


def test_background_poller_start_stop_probes_and_series(server):
    url = _full_mock(server)
    provider = server_kv.BasaltTelemetryProvider(
        url, model="mock", timeout_s=2.0, poll_interval_s=0.02)
    provider.start(time.time_ns())
    deadline = time.monotonic() + 2.0
    while len(provider.export_document()["samples"]) < 2 and \
            time.monotonic() < deadline:
        time.sleep(0.01)
    provider.stop(time.time_ns())
    doc = provider.export_document()
    assert len(doc["samples"]) >= 2
    # start probe + end probe (stop) present
    assert len(doc["probes"]) >= 2
    for probe in doc["probes"]:
        assert probe["health"]["source"] == "health:/health"
        assert probe["status"]["source"] == "v1-status:/v1/status"
    assert doc["provider"]["poll_interval_s"] == 0.02
    assert doc["available"] is True
    times = [s["t_ns"] for s in doc["samples"]]
    assert all(isinstance(t, int) for t in times)

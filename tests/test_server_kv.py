"""P0-4 S-step tests: server KV/expert telemetry collector against mock."""
from __future__ import annotations

import asyncio
import hashlib
import json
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


def _full_mock(server, **extra):
    kw = dict(
        ttft_ms=1.0, itl_ms=1.0, tokens=4, max_ctx=4096,
        kv_used_tokens=120, kv_capacity_tokens=200,
        kv_refused={"admit": 1, "grow": 2}, preempted=1, preemptions=3,
        expert_total=64, expert_resident_bytes=3 * 1024 * 1024,
        expert_lookups={"vram": 10, "ram": 5}, expert_slots=8,
        vram_parts={"experts": 1048576, "kv": 2097152, "other": 524288},
        context_limited=True, elastic_kv_ceiling=200, health_200=True)
    kw.update(extra)
    return server(**kw)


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
    # Taxonomy fields not emitted by the mock carry explicit missing reasons;
    # no core KV or expert field may be silently missing.
    assert all(isinstance(entry, dict) and entry.get("field") and entry.get("reason")
               for entry in sample["missing"])
    core = {entry["field"] for entry in sample["missing"]} & {
        "kv_used_tokens", "kv_capacity_tokens", "kv_free_tokens",
        "expert_lookups_total", "expert_resident_bytes"}
    assert core == set(), core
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
    assert tele["kv_free"] == 80 and tele["kv_free_derived"] is True
    assert "derived" in tele["kv_free_source"]
    assert tele["kv_free_reason"] is None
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
    assert first["kv_free"] == 80 and first["kv_free_derived"] is True
    assert "derived" in first["kv_free_source"]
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



def test_stale_sample_is_marked_unknown_and_not_recycled(server):
    url = _full_mock(server)
    t0 = 1_000_000_000_000
    p = server_kv.BasaltTelemetryProvider(
        url, model="mock", timeout_s=2.0, stale_after_s=3.0,
        poll_interval_s=60.0, clock_ns=lambda: t0,
        clock_id="monotonic_ns:test")
    p.start(t0)
    try:
        fresh = p.sample(t0 + 2_000_000_000)
        assert fresh["telemetry_status"] == "ok"
        assert fresh["stale"] is False
        stale = p.sample(t0 + 4_000_000_000)
        assert stale["stale"] is True
        assert stale["available"] is False
        assert stale["telemetry_status"] == "unknown"
        assert "stale" in stale["reason"] and "1-Hz" in stale["reason"]
        assert stale["stale_age_s"] == pytest.approx(4.0)
        # the trajectory seam marks the stale sample unknown too
        rec = _Recorder(t0 + 4_000_000_000)
        rec.clock_id = "monotonic_ns:test"
        tele = trajectory._observe_telemetry(p, rec)
        assert tele["status"] == "unknown"
        assert "stale" in tele["reason"] and tele["stale"] is True
        export = p.export_document()
        assert export["summary"]["stale_count"] >= 1
        assert any(s.get("stale") is True and "stale" in s["reason"]
                   for s in export["samples"])
    finally:
        p.stop(t0 + 4_000_000_000)


def test_replica_pool_capacity_is_unknown_with_reason(server):
    url = _full_mock(server, replica=True)
    p = server_kv.BasaltTelemetryProvider(url, model="mock", timeout_s=2.0)
    s = p.poll_once(now_ns=10_000_000_000)
    assert s["replica"] is True
    assert s["status"] == "unknown"
    assert s["reason"] == server_kv.REPLICA_REASON
    assert s["kv_capacity_tokens"] is None
    assert s["elastic_kv_ceiling"] is None
    assert s["kv_free_tokens"] is None and s["kv_free_derived"] is False
    assert s["ratio"] is None
    assert s["kv_used_tokens"] == 120  # measured used is kept; pool capacity is not
    miss = {m["field"]: m["reason"] for m in s["missing"]}
    assert miss["kv_capacity_tokens"] == server_kv.REPLICA_REASON
    assert miss["elastic_kv_ceiling"] == server_kv.REPLICA_REASON


@pytest.mark.parametrize("knob,state,word", [
    ({"engine_asleep": True}, "asleep", "asleep"),
    ({"engine_loading": True}, "loading", "loading"),
    ({"engine_loaded": False}, "unloaded", "not loaded"),
])
def test_asleep_loading_unloaded_gates_values(server, knob, state, word):
    url = _full_mock(server, **knob)
    p = server_kv.BasaltTelemetryProvider(url, model="mock", timeout_s=2.0)
    s = p.poll_once(now_ns=10_000_000_000)
    assert s["engine_state"] == state
    assert s["status"] == "unknown"
    assert word in s["reason"]
    assert s["kv_used_tokens"] is None
    assert s["kv_capacity_tokens"] is None
    assert s["kv_free_tokens"] is None and s["kv_free_derived"] is False
    assert s["ratio"] is None
    miss = {m["field"]: m["reason"] for m in s["missing"]}
    assert word in miss["kv_used_tokens"]
    assert word in miss["kv_capacity_tokens"]


@pytest.mark.parametrize("capacity", [0, -1])
def test_nonpositive_capacity_is_none_with_reason_no_free(server, capacity):
    url = _full_mock(server, kv_capacity_tokens=capacity,
                     elastic_kv_ceiling=capacity)
    p = server_kv.BasaltTelemetryProvider(url, model="mock", timeout_s=2.0)
    s = p.poll_once(now_ns=10_000_000_000)
    assert s["status"] == "unknown"
    assert s["kv_capacity_tokens"] is None
    assert s["reported_kv_capacity_tokens"] == capacity
    assert "non-positive" in s["reason"]
    assert s["kv_free_tokens"] is None and s["kv_free_derived"] is False
    assert s["ratio"] is None
    miss = {m["field"]: m["reason"] for m in s["missing"]}
    assert "non-positive" in miss["kv_capacity_tokens"]
    assert s["elastic_kv_ceiling"] is None
    assert s["reported_elastic_kv_ceiling"] == capacity


def test_free_scope_and_unit_mismatch_and_seam_contract(server):
    url = _full_mock(server)
    p_scope = server_kv.BasaltTelemetryProvider(
        url, model="mock", timeout_s=2.0, expected_scope="model:other")
    s = p_scope.poll_once(now_ns=10_000_000_000)
    assert s["scope"] == "model:mock"
    assert s["status"] == "unknown"
    assert "unit/scope mismatch" in s["reason"]
    assert s["kv_free_tokens"] is None and s["kv_free_derived"] is False
    miss = {m["field"]: m["reason"] for m in s["missing"]}
    assert "unit/scope mismatch" in miss["kv_free_tokens"]
    # real seam contract checks the configured expectation, not a mirror of
    # the sample's own scope
    payload = p_scope.sample(10_000_000_000)
    assert payload["expected_scope"] == "model:other"
    rec = _Recorder(10_000_000_000)
    rec.clock_id = "monotonic_ns:test"
    tele = trajectory._observe_telemetry(p_scope, rec)
    assert tele["status"] == "unknown"
    assert "unit/scope mismatch" in tele["reason"]
    assert tele["kv_free"] is None and tele["kv_free_derived"] is False
    assert "unit/scope mismatch" in tele["kv_free_reason"]
    assert payload["kv_free_tokens"] is None and payload["kv_free"] is None
    assert payload["kv_free_derived"] is False
    assert "unit/scope mismatch" in payload["kv_free_reason"]

    p_unit = server_kv.BasaltTelemetryProvider(
        url, model="mock", timeout_s=2.0, expected_unit="bytes")
    s2 = p_unit.poll_once(now_ns=10_000_000_000)
    assert s2["status"] == "unknown"
    assert "unit mismatch" in s2["reason"]
    assert s2["kv_free_tokens"] is None and s2["kv_free_derived"] is False


def test_http_500_and_timeout_are_unknown_with_reason(server):
    url500 = server(ttft_ms=1.0, itl_ms=1.0, tokens=4,
                    metrics_error_status=500)
    p500 = server_kv.BasaltTelemetryProvider(url500, model="mock",
                                             timeout_s=1.0)
    s500 = p500.poll_once(now_ns=10_000_000_000)
    assert s500["status"] == "unknown"
    assert s500["kv_used_tokens"] is None
    assert s500["kv_capacity_tokens"] is None
    assert "HTTP 500" in s500["reason"]

    url_slow = server(ttft_ms=1.0, itl_ms=1.0, tokens=4,
                      metrics_delay_ms=250.0, health_200=True)
    p_slow = server_kv.BasaltTelemetryProvider(url_slow, model="mock",
                                               timeout_s=0.05)
    t0 = time.monotonic()
    s_slow = p_slow.poll_once(now_ns=10_000_000_000)
    elapsed = time.monotonic() - t0
    assert s_slow["status"] == "unknown"
    assert s_slow["kv_used_tokens"] is None
    assert s_slow["kv_capacity_tokens"] is None
    assert "timed out" in s_slow["reason"].lower()
    assert elapsed < 2.0


def test_provenance_fields_clock_epoch_and_mock_time_spacing(
        server, tmp_path):
    url = _full_mock(server, server_id="mock-server-1",
                     process_start=1700000000)
    p = server_kv.BasaltTelemetryProvider(url, model="mock", timeout_s=2.0)
    s1 = p.poll_once(now_ns=10**18, clock_id="monotonic_ns:test")
    s2 = p.poll_once(now_ns=10**18 + 10**9, clock_id="monotonic_ns:test")
    assert s1["clock_id"] == "monotonic_ns:test"
    assert s1["server_id"] == "mock-server-1"
    assert s1["server_id_source"] == "v1-status:/v1/status"
    assert s1["epoch"] == 1700000000 and s1["process_start"] == 1700000000
    assert s1["interval_ns"] == 1_000_000_000
    assert s1["interval_ns_kind"] == "configured"
    assert s1["t_ns_domain"] == "monotonic"
    assert s1["epoch_domain"] == server_kv.EPOCH_DOMAIN
    assert s2["t_ns"] - s1["t_ns"] == 1_000_000_000
    assert s2["measured_gap_ns"] == 1_000_000_000
    assert p.describe()["clock_domains"]["epoch_process_start"] == "server_unix_epoch_s"
    assert p.describe()["poll_interval_s"] == 1.0
    assert p.describe()["stale_after_s"] == server_kv.DEFAULT_STALE_AFTER_S

    # when /v1/status has no explicit server_id, it is derived from
    # endpoint_base + started and marked as derived
    url2 = _full_mock(server)
    p2 = server_kv.BasaltTelemetryProvider(url2, model="mock", timeout_s=2.0)
    s3 = p2.poll_once(now_ns=10**18)
    assert s3["server_id"].startswith(p2.base_url + "#started=")
    assert "derived" in s3["server_id_source"]
    assert isinstance(s3["epoch"], int)

    doc = p.export_document()
    path = tmp_path / "telemetry.jsonl"
    art = server_kv.append_telemetry_jsonl(path, doc)
    lines = [json.loads(x) for x in path.read_text().splitlines()]
    assert lines
    assert all("epoch" in rec and "t_ns" in rec and "source" in rec
               and "clock_id" in rec for rec in lines)
    assert art["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert art["bytes"] == path.stat().st_size
    assert art["append_only"] is True
    assert art["lines"] == len(lines)


def test_cli_trajectory_writes_telemetry_jsonl_with_hash_ref(
        server, tmp_path, monkeypatch):
    from betterbench.cli import main
    base = _full_mock(server)
    profile = tmp_path / "traj.json"
    profile.write_text(json.dumps({
        **MINI, "profile": "trajectory-mini", "output_tokens": 4}))
    meta = tmp_path / "meta.json"
    meta.write_text(json.dumps({"max_running": 1}))
    home = tmp_path / "bb"
    monkeypatch.setenv("BETTERBENCH_HOME", str(home))
    main(["smart-run", "--endpoint", base, "--model", "mock",
          "--trajectory", str(profile), "--server-meta", str(meta),
          "--no-update-check"])
    runs = [x for x in (home / "results").iterdir() if x.is_dir()]
    assert len(runs) == 1
    d = runs[0]
    tel_file = d / "telemetry.jsonl"
    assert tel_file.is_file()
    report = json.loads((d / "report.json").read_text())
    prov = json.loads((d / "provenance.json").read_text())
    art = report["telemetry"]["artifact"]
    raw = tel_file.read_bytes()
    assert art["file"] == "telemetry.jsonl"
    assert art["sha256"] == hashlib.sha256(raw).hexdigest()
    assert art["bytes"] == len(raw)
    assert prov["telemetry"]["sha256"] == art["sha256"]
    assert prov["telemetry"]["bytes"] == len(raw)
    lines = [json.loads(x) for x in raw.decode().splitlines()]
    assert lines
    assert all("epoch" in rec and "t_ns" in rec and "source" in rec
               and "clock_id" in rec for rec in lines)
    assert report["telemetry"]["samples"]
    assert report["telemetry"]["provider"]["clock_id"] == "monotonic_ns:absolute"
    meas = report["measurements"][0]["telemetry"]
    assert meas["status"] == "ok"
    assert meas["kv_used"] == 120 and meas["kv_capacity"] == 200
    assert meas["kv_free"] == 80 and meas["kv_free_derived"] is True
    assert "derived" in meas["kv_free_source"]
    # Default run-dir trajectory bundles render full HTML+MD with fairness and
    # the renderer is covered by provenance artifact hashes.
    assert (d / "report.html").is_file()
    md = (d / "report.md").read_text()
    html = (d / "report.html").read_text()
    assert "Fairness, useful completions und Energie" in md
    assert "Fairness, useful completions und Energie" in html
    assert "Verified-Quelle (quality_verified)" in md
    assert "Verified-Quelle (quality_verified)" in html
    assert report["fairness"]["provenance"]["usefulness"]["verified_source"] == "none"
    assert (prov["artifacts"]["report.html"]["sha256"]
            == hashlib.sha256((d / "report.html").read_bytes()).hexdigest())



def test_explicit_replica_marker_provenance(server):
    url = _full_mock(server)
    p = server_kv.BasaltTelemetryProvider(url, model="mock", timeout_s=2.0)
    s = p.poll_once(now_ns=10_000_000_000)
    assert s["replica_marker"] == "present_false"
    assert s["capacity_trust"] == "verified_primary_marker"
    assert s["kv_capacity_tokens"] == 200

    url_r = _full_mock(server, replica=True)
    pr = server_kv.BasaltTelemetryProvider(url_r, model="mock", timeout_s=2.0)
    sr = pr.poll_once(now_ns=10_000_000_000)
    assert sr["replica_marker"] == "present_true"
    assert sr["capacity_trust"] == "replica_pool_unknown"
    assert sr["kv_capacity_tokens"] is None


def test_absent_replica_marker_does_not_silently_trust_capacity(server):
    url = _full_mock(server, omit_replica_marker=True)
    p = server_kv.BasaltTelemetryProvider(url, model="mock", timeout_s=2.0)
    s = p.poll_once(now_ns=10_000_000_000)
    assert s["replica_marker"] == "absent"
    assert s["capacity_trust"] == "marker_absent_unknown"
    assert s["status"] == "unknown"
    assert "replica marker absent" in s["reason"]
    assert s["kv_capacity_tokens"] is None
    assert s["reported_kv_capacity_tokens"] == 200
    assert s["elastic_kv_ceiling"] is None
    assert s["reported_elastic_kv_ceiling"] == 200
    assert s["kv_free_tokens"] is None and s["kv_free_derived"] is False
    assert s["ratio"] is None
    miss = {m["field"]: m["reason"] for m in s["missing"]}
    assert "replica marker absent" in miss["kv_capacity_tokens"]
    assert "replica marker absent" in miss["kv_free_tokens"]


def test_background_poller_real_wallclock_spacing(server):
    """Real wall-clock test (small 0.05 s interval, no injected now_ns)."""
    url = _full_mock(server)
    interval_s = 0.05
    p = server_kv.BasaltTelemetryProvider(
        url, model="mock", timeout_s=2.0, poll_interval_s=interval_s)
    started = time.monotonic()
    p.start()
    try:
        deadline = time.monotonic() + 3.0
        while len(p.export_document()["samples"]) < 4 \
                and time.monotonic() < deadline:
            time.sleep(0.01)
    finally:
        p.stop()
    elapsed = time.monotonic() - started
    doc = p.export_document()
    samples = doc["samples"]
    assert len(samples) >= 4
    gaps = [s["measured_gap_ns"] for s in samples
            if isinstance(s.get("measured_gap_ns"), int)]
    assert len(gaps) >= 3
    assert all(g > 0 for g in gaps)
    mean_gap_s = sum(gaps) / len(gaps) / 1e9
    assert 0.02 <= mean_gap_s <= max(0.5, interval_s * 10)
    assert elapsed >= mean_gap_s
    assert all(s["interval_ns"] == int(interval_s * 1e9)
               and s["interval_ns_kind"] == "configured" for s in samples)
    spacing = doc["summary"]["measured_spacing_by_clock_id"]
    assert spacing
    detail = next(iter(spacing.values()))
    assert detail["count"] == len(gaps)
    assert detail["mean_ns"] == pytest.approx(sum(gaps) / len(gaps))
    assert detail["min_ns"] > 0 and detail["max_ns"] >= detail["min_ns"]
    assert "measured" in detail["basis"]


def test_clock_domain_mismatch_is_unknown_not_mixed(server):
    url = _full_mock(server)
    t0 = 1_000_000_000_000
    p = server_kv.BasaltTelemetryProvider(
        url, model="mock", timeout_s=2.0, poll_interval_s=60.0,
        clock_ns=lambda: t0, clock_id="unix_epoch_ns:test")
    p.start(t0)
    try:
        fresh = p.sample(t0 + 1_000_000_000)  # same clock domain via provider
        assert fresh["telemetry_status"] == "ok"
        mism = p.sample(t0 + 2_000_000_000, clock_id="monotonic_ns:other")
        assert mism["telemetry_status"] == "unknown"
        assert "clock domain mismatch" in mism["reason"]
        assert mism["t_ns_domain"] == "monotonic"
        assert mism["stale"] is False
    finally:
        p.stop(t0 + 2_000_000_000)


# ---------------------------------------------------------------------------
# OWNER CONTRACT gap extensions (OC-T-01..03)
# ---------------------------------------------------------------------------

def _prom_metrics(lookups, *, used=120, cap=200, extra=""):
    lines = [
        f'basalt_kv_cache_used_tokens{{model_name="mock"}} {used}',
        f'basalt_kv_cache_capacity_tokens{{model_name="mock"}} {cap}',
    ]
    for tier, val in lookups.items():
        lines.append(
            f'basalt_expert_lookups_total{{model_name="mock",tier="{tier}"}} {val}')
    if extra:
        lines.append(extra)
    parsed = server_kv.parse_prometheus_text("\n".join(lines), model="mock")
    parsed["replica_marker"] = False  # mock seam declares verified primary marker
    return parsed


def _demand_provider(monkeypatch, server, sequence):
    url = _full_mock(server)
    p = server_kv.BasaltTelemetryProvider(url, model="mock", timeout_s=2.0)
    it = iter(_prom_metrics(item) if isinstance(item, dict)
              and set(item) <= {"gpu", "vram", "peer", "ram", "ssd"} else item
              for item in sequence)

    def fetch():
        return next(it), None, server_kv.SOURCE_PROM

    monkeypatch.setattr(p, "_fetch_metrics", fetch)
    return p


def test_oc_t01_demand_hit_rate_counter_delta_flow_and_adversarial(monkeypatch, server):
    """OC-T-01: flow from counter deltas; reset/zero/stale -> unknown, never 1.0."""
    first = {"vram": 100, "ram": 90, "ssd": 80}
    second = {"vram": 140, "ram": 100, "ssd": 80}  # +40 gpu, +10 ram, +0 ssd
    p = _demand_provider(monkeypatch, server, [first, second])
    s0 = p.poll_once(now_ns=10_000_000_000)
    assert s0["expert_demand_hit_rate"] is None
    assert "no previous counter sample" in (s0["expert_demand_reason"] or "")
    s1 = p.poll_once(now_ns=11_000_000_000)
    assert s1["expert_lookups_delta"] == {"gpu": 40.0, "ram": 10.0, "ssd": 0.0}
    assert s1["expert_eligible_lookups_delta"] == 50
    assert s1["expert_demand_n_known"] == 50 and s1["expert_demand_n_unknown"] == 0
    assert s1["expert_demand_hit_rate"] == pytest.approx(0.8)
    payload = p._provider_payload(s1)
    assert payload["expert_demand_hit_rate"] == pytest.approx(0.8)
    assert 0 <= payload["expert_demand_hit_rate"] < 1.0

    # Counter reset/wrap (delta < 0) -> None + reason
    p_reset = _demand_provider(monkeypatch, server, [first, {"vram": 5, "ram": 90}])
    p_reset.poll_once(now_ns=10_000_000_000)
    sr = p_reset.poll_once(now_ns=11_000_000_000)
    assert sr["expert_demand_hit_rate"] is None
    assert "counter reset" in (sr["expert_demand_reason"] or "")

    # Zero eligible delta -> None + reason (never 1.0)
    p_zero = _demand_provider(monkeypatch, server, [first, first])
    p_zero.poll_once(now_ns=10_000_000_000)
    sz = p_zero.poll_once(now_ns=11_000_000_000)
    assert sz["expert_demand_hit_rate"] is None
    assert "zero eligible delta" in (sz["expert_demand_reason"] or "")

    # Stale sample -> None + reason
    stale = p._stale_view(s1, 10_000_000_000 + int((p.stale_after_s + 5) * 1e9),
                          s1.get("clock_id"))
    assert stale is not None and stale["expert_demand_hit_rate"] is None
    assert stale["expert_demand_reason"]


def test_oc_t01_demand_hit_rate_propagates_to_measurement_telemetry(monkeypatch, server):
    """OC-T-01: propagated through _provider_payload -> _observe_telemetry -> doc."""
    first = {"vram": 100, "ram": 90, "ssd": 80}
    second = {"vram": 140, "ram": 100, "ssd": 80}
    provider = _demand_provider(
        monkeypatch, server, [first] + [second] * 40)
    _fake_stream(monkeypatch)
    doc = _run(trajectory.run_trajectory(
        _full_mock(server), "mock", **MINI,
        telemetry_provider=provider, clock=lambda: 10.0))
    assert doc["measurements"]
    tel = next(m["telemetry"] for m in doc["measurements"]
               if (m["telemetry"].get("raw") or {}).get("expert_demand_hit_rate")
               is not None)
    assert tel["status"] == "ok"
    assert tel["raw"]["expert_demand_hit_rate"] == pytest.approx(0.8)
    assert tel["demand_hit_rate"] == pytest.approx(0.8)


def test_oc_t02_normalize_sample_tiers_vram_parts_ple_and_no_proxy(server, monkeypatch):
    """OC-T-02: KV/expert/PLE taxonomy; mapped != resident; no client proxy."""
    raw = {
        "replica_marker": False,
        "kv_used_tokens": 120, "kv_capacity_tokens": 200,
        "kv_allocated_tokens": 180, "kv_reserved_tokens": 160,
        "kv_active_tokens": 90, "kv_retained_tokens": 30,
        "kv_pinned_tokens": 10, "kv_reclaimable_tokens": 20,
        "kv_active_blocks": 45, "kv_retained_blocks": 15,
        "kv_pinned_blocks": 5, "kv_reclaimable_blocks": 10,
        "vram_parts": {"experts": 1048576, "kv": 2097152, "other": 524366},
        "expert_resident_bytes": 3 * 1024 * 1024,
        "expert_resident_gpu_bytes": 1024 * 1024,
        "expert_resident_peer_bytes": 512 * 1024,
        "expert_resident_ram_bytes": 3 * 1024 * 1024,
        "expert_resident_ssd_bytes": 256 * 1024,
        "ple_logical_bytes": 8 * 1024 * 1024,
        "ple_allocated_bytes": 9 * 1024 * 1024,
        "ple_mapped_bytes": 10 * 1024 * 1024,
        "ple_resident_unique_bytes": 7 * 1024 * 1024,
        "ple_ssd_only_bytes": 1 * 1024 * 1024,
    }
    import time as _time
    t_ns = int(_time.time() * 1e9)
    s = server_kv.normalize_sample(raw, t_ns=t_ns, model="mock")
    for key, val in raw.items():
        if key == "replica_marker":
            continue
        assert s[key] == val, key
    assert s["replica_marker"] == "present_false"
    assert s["ple_mapped_bytes"] != s["ple_resident_unique_bytes"]
    assert s["kv_free_tokens"] == 80 and s["kv_free_derived"] is True
    # Replica marker -> capacity unknown (not trusted)
    rep = server_kv.normalize_sample(
        {**raw, "replica": True, "replica_marker": True}, t_ns=t_ns, model="mock")
    assert rep["replica"] is True
    assert rep["kv_capacity_tokens"] is None
    assert rep["capacity_trust"] != "verified"
    # Changing client context/VRAM leaves server telemetry unchanged
    url = _full_mock(server)
    provider = server_kv.BasaltTelemetryProvider(url, model="mock", timeout_s=2.0)
    before = provider.poll_once(now_ns=10_000_000_000)
    for inc in (16, 128, 1024):
        _fake_stream(monkeypatch)
        _run(trajectory.run_trajectory(
            url, "mock", **dict(MINI, initial_context_tokens=inc)))
    after = provider.poll_once(now_ns=11_000_000_000)
    assert before["kv_used_tokens"] == after["kv_used_tokens"] == 120
    assert before["kv_capacity_tokens"] == after["kv_capacity_tokens"] == 200
    assert before["expert_resident_bytes"] == after["expert_resident_bytes"]


def test_oc_t03_html_md_parity_for_same_normalized_telemetry(monkeypatch, server):
    """OC-T-03: HTML/MD surface identical normalized values and missing reasons."""
    from betterbench import b4_report
    from betterbench.html_report import render_html
    from betterbench.report import render_markdown
    raw = {
        "kv_used_tokens": 120, "kv_capacity_tokens": 200,
        "kv_allocated_tokens": 180, "expert_lookups_total": {"vram": 140, "ram": 100},
        "ple_mapped_bytes": 10 * 1024 * 1024,
        "ple_resident_unique_bytes": 7 * 1024 * 1024,
    }
    t_ns = int(10 * 1e9)
    sample = server_kv.normalize_sample(raw, t_ns=t_ns, model="mock")
    sample["expert_demand_hit_rate"] = 0.8
    _fake_stream(monkeypatch)
    doc = _run(trajectory.run_trajectory(
        "http://x", "m", **MINI,
        telemetry_provider=lambda now: {
            "kv_used": 120.0, "kv_capacity": 200.0,
            "kv_used_tokens": 120, "kv_capacity_tokens": 200,
            "kv_allocated_tokens": 180,
            "ple_mapped_bytes": 10 * 1024 * 1024,
            "ple_resident_unique_bytes": 7 * 1024 * 1024,
            "expert_demand_hit_rate": 0.8, "replica_marker": False,
            "source": "mock-prometheus", "unit": "tokens",
            "scope": "model:m", "t_ns": int(now), "status": "ok"},
        clock=lambda: 10.0))
    doc["telemetry"] = {
        "schema": server_kv.SCHEMA, "available": True,
        "samples": [sample], "probes": []}
    for m in doc["measurements"]:
        m["telemetry"].update({
            "kv_used_tokens": 120, "kv_capacity_tokens": 200,
            "kv_allocated_tokens": 180, "expert_demand_hit_rate": 0.8,
            "ple_mapped_bytes": 10 * 1024 * 1024,
            "ple_resident_unique_bytes": 7 * 1024 * 1024})
    model = b4_report.build_run_b4(doc)
    assert model["telemetry"]["kv_used_tokens"] == 120
    assert model["telemetry"]["expert_demand_hit_rate"] == 0.8
    html = render_html(doc)
    md = render_markdown(doc)
    for needle in ("120", "200", "0.8000", "not supplied"):
        assert needle in html and needle in md, needle
    # Provider exception -> both formats unknown with the same reason
    def broken(now):
        raise RuntimeError("mock scrape unavailable")

    d_err = _run(trajectory.run_trajectory(
        "http://x", "m", **MINI,
        telemetry_provider=broken, clock=lambda: 10.0))
    reason = d_err["measurements"][0]["telemetry"]["reason"]
    assert "mock scrape unavailable" in reason
    assert reason in render_html(d_err) and reason in render_markdown(d_err)

"""I3 integration: attempt_index, nonce cascade and instance-change guard."""
from __future__ import annotations

import asyncio
import random

import pytest

from betterbench import growing
from betterbench.client import RunResult
from betterbench.growing import run_growing
from betterbench.smart_schema import validate_smart_run


def _ok_result(prompt_tokens=1024, cache_n=0):
    r = RunResult(
        ok=True,
        prompt_tokens=prompt_tokens,
        completion_tokens=16,
        finish_reason="stop",
        ttft_ms=1.0,
        wall_ms=2.0,
        timings={
            "cache_n": cache_n,
            "prompt_n": prompt_tokens - cache_n,
            "prompt_per_second": 1000.0,
            "predicted_n": 16,
            "predicted_ms": 160.0,
        },
    )
    r.text = "x"
    return r


def test_first_failure_retries_with_new_nonce_and_attempt_index_one(monkeypatch):
    calls = {"n": 0}

    async def fake(endpoint, model, messages, **kw):
        calls["n"] += 1
        if calls["n"] == 1:
            r = RunResult(ok=False, error="transient failure")
            r.text = ""
            return r
        return _ok_result()

    monkeypatch.setattr(growing, "stream_chat", fake)
    doc = asyncio.run(run_growing(
        "http://unused/v1", "mock", [1024], ["prose"], replicates=1,
        output_tokens=16, rng=random.Random(7)))
    assert validate_smart_run(doc) == []
    assert calls["n"] == 2
    assert len(doc["sessions"]) == 2
    first, second = doc["sessions"]
    assert first["attempt_index"] == 0
    assert second["attempt_index"] == 1
    assert first["nonce"] != second["nonce"]
    assert first["stopped"]["cascade_reasons"] == ["stage_failed", "repeat_session_from_s1"]
    assert first["stopped"]["cascade_status"] == "not_attempted_upstream_invalid"
    assert second["measurements"][0]["session_id"] == second["session_id"]
    cell = doc["cells"][0]
    assert cell["attempt_index"] == 1
    assert cell["attempt_nonces"] == [first["nonce"], second["nonce"]]
    assert cell["gate"]["attempt_index"] == 1
    assert cell["gate"]["attempt_nonces"] == [first["nonce"], second["nonce"]]
    assert cell["statuses"] == ["ok"]


def test_retry_from_s1_has_cold_cache_with_fresh_nonce(server, monkeypatch):
    base = server(ttft_ms=1.0, itl_ms=1.0, tokens=16, timings_tokens=True,
                  prefix_cache=True)
    real_stream = growing.stream_chat
    state = {"failed_s2": False}

    async def fail_first_s2(endpoint, model, messages, **kw):
        if kw.get("prompt_id") == "r1-prose-2k" and not state["failed_s2"]:
            state["failed_s2"] = True
            r = RunResult(ok=False, error="transient s2 failure")
            r.text = ""
            return r
        return await real_stream(endpoint, model, messages, **kw)

    monkeypatch.setattr(growing, "stream_chat", fail_first_s2)
    doc = asyncio.run(run_growing(
        base, "mock", [1024, 2048], ["prose"], replicates=1,
        output_tokens=16, rng=random.Random(7)))
    assert validate_smart_run(doc) == []
    first, retry = doc["sessions"]
    assert first["attempt_index"] == 0 and retry["attempt_index"] == 1
    assert first["nonce"] != retry["nonce"]
    # Attempt 0 warmed the mock prefix cache at 2k but stopped there; the
    # retry starts again at S1 with the fresh nonce => cache_n must be 0 and
    # S1 must stay cold (no cache reuse from the old session).
    assert first["measurements"][0]["stage"] == "1k"
    retry_s1 = retry["measurements"][0]
    assert retry_s1["stage"] == "1k"
    assert retry_s1["cache_n"] == 0
    assert retry_s1["missing"] == []
    assert retry_s1["prefix_state"] == "cold"
    assert retry_s1["status"] == "ok"
    assert retry_s1["session_id"] == retry["session_id"]
    cell_s1 = next(c for c in doc["cells"] if c["stage"] == "1k")
    assert cell_s1["attempt_index"] == 1
    assert cell_s1["attempt_nonces"] == [first["nonce"], retry["nonce"]]
    assert cell_s1["cache_n"].count(0) == 2
    assert cell_s1["statuses"] == ["ok", "ok"]


def test_retry_budget_is_bounded_and_cascade_cell_is_emitted(monkeypatch):
    calls = {"n": 0}

    async def always_fail(endpoint, model, messages, **kw):
        calls["n"] += 1
        r = RunResult(ok=False, error="boom")
        r.text = ""
        return r

    monkeypatch.setattr(growing, "stream_chat", always_fail)
    doc = asyncio.run(run_growing(
        "http://unused/v1", "mock", [1024, 2048], ["prose"], replicates=1,
        output_tokens=16, rng=random.Random(7)))
    assert validate_smart_run(doc) == []
    # MAX_SESSION_RESTARTS == 1 => exactly two attempts, no endless loop.
    assert calls["n"] == 2
    assert [s["attempt_index"] for s in doc["sessions"]] == [0, 1]
    assert len({s["nonce"] for s in doc["sessions"]}) == 2
    assert doc["sessions"][1]["stopped"]["cascade_status"] == "incomplete"
    assert "retry_budget_exhausted" in doc["sessions"][1]["stopped"]["cascade_reasons"]
    # Higher stage is not attempted and is visible as a cascade cell.
    by_stage = {c["stage"]: c for c in doc["cells"]}
    assert "1k" not in by_stage  # no measurement for the failed stage itself
    cascade = by_stage["2k"]
    assert cascade["status"] == "not_attempted_upstream_invalid"
    assert cascade["statuses"] == ["not_attempted_upstream_invalid"] * 2
    assert cascade["attempt_index"] == 1
    assert len(cascade["attempt_nonces"]) == 2


def test_mid_cell_engine_instance_change_is_not_acceptance(monkeypatch):
    provider_calls = {"n": 0}

    def evidence_provider():
        provider_calls["n"] += 1
        # initial + session-start stay on pid 100; mid-session stage check
        # flips to pid 200.
        if provider_calls["n"] <= 2:
            return {
                "pid": 100,
                "start_time": "2026-12-30T10:00:00Z",
                "warmup_passes": 2,
                "warmup_decode_rates": [100.0, 101.0],
            }
        return {
            "pid": 200,
            "start_time": "2026-12-30T11:00:00Z",
            "warmup_passes": 2,
            "warmup_decode_rates": [100.0, 101.0],
        }

    async def fake(endpoint, model, messages, **kw):
        return _ok_result(prompt_tokens=1024, cache_n=0)

    monkeypatch.setattr(growing, "stream_chat", fake)
    doc = asyncio.run(run_growing(
        "http://unused/v1", "mock", [1024, 2048], ["prose"], replicates=1,
        output_tokens=16, rng=random.Random(7),
        adapter_evidence=evidence_provider))
    assert validate_smart_run(doc) == []
    assert any(s.get("stopped", {}).get("reason") == "engine_instance_change"
               for s in doc["sessions"])
    assert doc["run"]["instance_changes"]
    for cell in doc["cells"]:
        assert cell["instance_change_detected"] is True
        assert cell["status"] not in ("pass", "screening_pass")
        assert cell["headline_eligible"] is False
        assert cell["gate"]["acceptance_eligible"] is False
        assert "engine_instance_change_detected" in cell["gate_reasons"]
    assert all(len(c["attempt_nonces"]) == 2 for c in doc["cells"])


def test_stable_cell_without_retry_stays_attempt_index_zero(server):
    base = server(ttft_ms=1.0, itl_ms=1.0, tokens=16, timings_tokens=True,
                  prefix_cache=True)
    doc = asyncio.run(run_growing(
        base, "mock", [1024], ["prose"], replicates=1,
        output_tokens=16, rng=random.Random(7)))
    assert validate_smart_run(doc) == []
    assert len(doc["sessions"]) == 1
    assert doc["sessions"][0]["attempt_index"] == 0
    cell = doc["cells"][0]
    assert cell["attempt_index"] == 0
    assert cell["attempt_nonces"] == [doc["sessions"][0]["nonce"]]
    assert "stopped" not in doc["sessions"][0]

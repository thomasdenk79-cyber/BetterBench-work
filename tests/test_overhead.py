"""Acceptance tests for BBA-7 client-side overhead measurement."""
from __future__ import annotations

import asyncio
import random
import socket

from betterbench import client, growing
from betterbench.client import (
    CLIENT_OVERHEAD_FIELDS,
    RunResult,
    _elapsed_ms,
    stream_chat_sync,
)
from betterbench.growing import run_growing
from betterbench.smart_schema import validate_smart_run


def _request(base, **kw):
    return stream_chat_sync(
        base, "mock", [{"role": "user", "content": "hello"}],
        max_tokens=4, temperature=0.0, top_p=0.95, top_k=20,
        seed=1, category="prose", prompt_id="p1", timeout=5.0, **kw)


def test_no_request_keeps_client_overhead_none_and_ttft_unchanged(server):
    base = server(ttft_ms=5.0, itl_ms=0.0, tokens=4,
                  timings_tokens=True, prefix_cache=True)
    res = _request(base)
    assert res.ok is True
    assert res.client_overhead is None
    assert RunResult(ok=True).client_overhead is None
    # Unchanged TTFT definition: first content chunk minus t0 (>= configured
    # mock TTFT, measured wall covers at least TTFT).
    assert res.ttft_ms is not None and res.ttft_ms >= 5.0
    assert res.wall_ms is not None and res.wall_ms >= res.ttft_ms


def test_requested_overhead_populates_client_fields(server):
    base = server(ttft_ms=5.0, itl_ms=0.0, tokens=4,
                  timings_tokens=True, prefix_cache=True)
    res = _request(base, measure_overhead=True)
    assert res.ok is True
    ov = res.client_overhead
    assert isinstance(ov, dict)
    assert set(ov) == set(CLIENT_OVERHEAD_FIELDS)
    for key in ("serialize_ms", "connect_ms", "response_headers_ms"):
        assert isinstance(ov[key], float) and ov[key] >= 0.0
    # t0 must not move: TTFT still includes the measured client phases.
    assert res.ttft_ms is not None and res.ttft_ms >= 5.0
    assert (ov["serialize_ms"] + ov["connect_ms"]
            + ov["response_headers_ms"]) >= 0.0


def test_elapsed_ms_clamps_negative_clock_jitter():
    assert _elapsed_ms(1.0, 0.999) == 0.0
    assert _elapsed_ms(2.0, 2.0) == 0.0
    assert _elapsed_ms(1.0, 1.001) > 0.0


def test_error_path_keeps_overhead_values_measured_before_failure():
    # Unused local port: connect fails after serialize was measured.
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    base = f"http://127.0.0.1:{port}/v1"
    res = _request(base, measure_overhead=True)
    assert res.ok is False
    assert res.error
    ov = res.client_overhead
    assert isinstance(ov, dict)
    assert isinstance(ov["serialize_ms"], float) and ov["serialize_ms"] >= 0.0
    # The failing connect phase leaves not-yet-measured fields as None, but
    # keeps every earlier value (never drops the dict).
    assert ov["connect_ms"] is None or ov["connect_ms"] >= 0.0
    assert ov["response_headers_ms"] is None


def test_sse_error_keeps_all_client_overhead_phases(server):
    base = server(ttft_ms=1.0, itl_ms=0.0, tokens=8,
                  sse_error_after_chunks=1)
    res = _request(base, measure_overhead=True)
    assert res.ok is False
    ov = res.client_overhead
    assert isinstance(ov, dict)
    for key in ("serialize_ms", "connect_ms", "response_headers_ms"):
        assert isinstance(ov[key], float) and ov[key] >= 0.0


def test_growing_records_overhead_only_on_request(server, tmp_path):
    base = server(ttft_ms=1.0, itl_ms=0.0, tokens=8,
                  timings_tokens=True, prefix_cache=True)
    common = dict(stages=[1024, 2048], categories=["prose"], replicates=1,
                  output_tokens=8, profile={"name": "overhead"},
                  binary_sha256="a" * 64, pack_sha256="b" * 64,
                  rng=random.Random(7))
    plain = asyncio.run(run_growing(base, "mock", **common))
    ms_plain = plain["sessions"][0]["measurements"]
    assert all("client_overhead" not in m for m in ms_plain)
    assert "client_overhead" not in plain["run"]
    assert "client_overhead" not in plain["sessions"][0]
    assert validate_smart_run(plain) == []

    cp = tmp_path / "measurements.jsonl"
    timed = asyncio.run(run_growing(
        base, "mock", checkpoint_path=cp,
        measure_client_overhead=True, **common))
    assert validate_smart_run(timed) == []
    ms = timed["sessions"][0]["measurements"]
    assert len(ms) == 2
    assert ms[0]["client_overhead"]["between_requests_ms"] is None
    for m in ms:
        ov = m["client_overhead"]
        for key in ("serialize_ms", "connect_ms", "response_headers_ms"):
            assert isinstance(ov[key], float) and ov[key] >= 0.0
        assert "render_ms" in ov and ov["render_ms"] is None
        assert ov["sampler_overhead"] is None
    second = ms[1]["client_overhead"]["between_requests_ms"]
    assert isinstance(second, float) and second >= 0.0
    persist = timed["sessions"][0]["client_overhead"]
    assert isinstance(persist["persist_ms"], float)
    assert persist["persist_ms"] >= 0.0
    assert timed["run"]["client_overhead"]["render_ms"] is None
    assert timed["run"]["client_overhead"]["sampler_overhead"] is None


def test_growing_reuses_existing_sampler_overhead_when_supplied(server):
    base = server(ttft_ms=1.0, itl_ms=0.0, tokens=8,
                  timings_tokens=True, prefix_cache=True)

    class FakeSampler:
        def summary(self):
            return {"overhead": {"polls": 3, "poll_ms_max": 1.5}}

    doc = asyncio.run(run_growing(
        base, "mock", [1024], ["prose"], replicates=1, output_tokens=8,
        measure_client_overhead=True, sampler=FakeSampler(),
        rng=random.Random(7)))
    assert doc["run"]["client_overhead"]["sampler_overhead"] == {
        "polls": 3, "poll_ms_max": 1.5}
    assert validate_smart_run(doc) == []

"""Acceptance tests for the BBA-3 growing loop (``smart-run/1``)."""
from __future__ import annotations

import asyncio
import hashlib
import json
import random

import pytest

from betterbench import growing
from betterbench.growing import (
    CATEGORY_TASKS,
    category_templates_descriptor,
    parse_stage_tokens,
    rotated_categories,
    run_growing,
    stage_label,
)
from betterbench.smart_schema import validate_smart_run


def _run(server, **kw):
    base = server(ttft_ms=1.0, itl_ms=0.0, tokens=16,
                  timings_tokens=True, prefix_cache=True)
    opts = dict(stages=[1024, 2048], categories=["prose"],
                replicates=1, output_tokens=16,
                rng=random.Random(7))
    opts.update(kw)
    return asyncio.run(run_growing(base, "mock", **opts))


def _measurements(doc):
    return [m for s in doc["sessions"] for m in s["measurements"]]


def test_loop_order_is_replicate_then_rotated_category_then_ascending_stage(server):
    cats = ["prose", "conv", "struct"]
    doc = _run(server, stages=[2048, 1024], categories=cats, replicates=3)
    assert rotated_categories(cats, 1) == ["prose", "conv", "struct"]
    assert rotated_categories(cats, 2) == ["conv", "struct", "prose"]
    assert rotated_categories(cats, 3) == ["struct", "prose", "conv"]
    order = [(s["replicate"], s["category"]) for s in doc["sessions"]]
    assert order == [
        (1, "prose"), (1, "conv"), (1, "struct"),
        (2, "conv"), (2, "struct"), (2, "prose"),
        (3, "struct"), (3, "prose"), (3, "conv"),
    ]
    for s in doc["sessions"]:
        assert [m["stage"] for m in s["measurements"]] == ["1k", "2k"]
    assert validate_smart_run(doc) == []


def test_s1_is_cold_with_cache_n_zero(server):
    doc = _run(server)
    firsts = [s["measurements"][0] for s in doc["sessions"]]
    assert firsts
    for m in firsts:
        assert m["stage"] == "1k"
        assert m["cache_n"] == 0
        assert m["prefix_state"] == "cold"
    assert validate_smart_run(doc) == []


def test_s2_plus_with_reuse_is_incremental_and_uses_incremental_column(server):
    doc = _run(server)
    measurements = _measurements(doc)
    assert measurements[1]["stage"] == "2k"
    prev, cur = measurements[0], measurements[1]
    assert cur["cache_n"] >= 0.95 * prev["prompt_tokens"]
    assert cur["prefix_state"] == "incremental"
    assert cur["incremental_prefill_tps"] is not None
    assert "prefill_tps" not in cur
    assert doc["run"]["prefill_rate_columns"] == {
        "1k": "prefill_tps", "2k": "incremental_prefill_tps",
    }
    blob = json.dumps(doc)
    assert "prefill_16k_tps" not in blob
    assert "prefill_64k_tps" not in blob
    # cells[] is aggregated at the ROOT, not under run.
    assert doc["cells"] and "cells" not in doc["run"]
    assert all("incremental_prefill_tps" in c for c in doc["cells"]
               if c["stage"] == "2k")
    assert validate_smart_run(doc) == []


def test_mock_without_prefix_reuse_reports_not_reused(server):
    base = server(ttft_ms=1.0, itl_ms=0.0, tokens=16,
                  timings_tokens=True, prefix_cache=False)
    doc = asyncio.run(run_growing(
        base, "mock", [1024, 2048], ["prose"], replicates=1,
        output_tokens=16, rng=random.Random(7)))
    ms = _measurements(doc)
    assert ms[0]["cache_n"] == 0
    assert ms[0]["prefix_state"] == "cold"
    assert ms[1]["cache_n"] == 0
    assert ms[1]["prefix_state"] == "not_reused"
    assert validate_smart_run(doc) == []


def test_without_timings_state_and_rate_are_unknown_not_estimated(server):
    base = server(ttft_ms=1.0, itl_ms=0.0, tokens=16)
    doc = asyncio.run(run_growing(
        base, "mock", [1024, 2048], ["prose"], replicates=1,
        output_tokens=16, rng=random.Random(7)))
    ms = _measurements(doc)
    for m in ms:
        assert m["timings"] is None
        assert m["cache_n"] is None and "cache_n" in m["missing"]
        assert m["prompt_n"] is None and "prompt_n" in m["missing"]
        assert m["prefix_state"] == "unknown"
        assert m["ttft_ms"] is not None          # timing exists, rate still not estimated
    assert ms[1]["incremental_prefill_tps"] is None
    assert "incremental_prefill_tps" in ms[1]["missing"]
    assert doc["cells"][1]["incremental_prefill_tps"] == [None]
    assert validate_smart_run(doc) == []


def test_context_limit_ends_only_that_session(server):
    base = server(ttft_ms=1.0, itl_ms=0.0, tokens=8, max_ctx=1500,
                  timings_tokens=True, prefix_cache=True)
    doc = asyncio.run(run_growing(
        base, "mock", [1024, 4096], ["prose", "conv"], replicates=2,
        output_tokens=16, rng=random.Random(7)))
    assert len(doc["sessions"]) == 4           # every session still ran
    for s in doc["sessions"]:
        assert len(s["measurements"]) == 1
        assert s["measurements"][0]["stage"] == "1k"
        assert s["stopped"]["stage"] == "4k"
        assert s["stopped"]["reason"] == "context_limit"
    assert validate_smart_run(doc) == []


def test_answers_are_replayed_byte_exactly_via_capture_text(server, monkeypatch):
    base = server(ttft_ms=1.0, itl_ms=0.0, tokens=16,
                  timings_tokens=True, prefix_cache=True)
    calls = []
    from betterbench.client import stream_chat as real_stream_chat

    async def spy(endpoint, model, messages, **kw):
        res = await real_stream_chat(endpoint, model, messages, **kw)
        calls.append(([dict(m) for m in messages], getattr(res, "text", None),
                      kw.get("capture_text")))
        return res

    monkeypatch.setattr(growing, "stream_chat", spy)
    asyncio.run(run_growing(
        base, "mock", [1024, 2048], ["prose"], replicates=1,
        output_tokens=16, rng=random.Random(7)))
    assert len(calls) == 2
    assert all(c[2] is True for c in calls)
    answer = calls[0][1]
    assert isinstance(answer, str) and answer
    replayed = [m["content"] for m in calls[1][0] if m["role"] == "assistant"]
    assert replayed == [answer]
    assert replayed[0].encode("utf-8") == answer.encode("utf-8")


def test_category_templates_are_versioned_and_hashed_in_document(server):
    doc = _run(server)
    desc = category_templates_descriptor()
    assert desc["version"] >= 1
    assert set(CATEGORY_TASKS) == {"prose", "conv", "struct", "raw"}
    canonical = json.dumps(CATEGORY_TASKS, sort_keys=True,
                           separators=(",", ":")).encode()
    assert desc["sha256"] == hashlib.sha256(canonical).hexdigest()
    assert doc["run"]["category_templates"]["sha256"] == desc["sha256"]
    assert doc["run"]["category_templates"]["version"] == desc["version"]


def test_stage_parsing_and_labels():
    assert parse_stage_tokens("1k") == 1024
    assert parse_stage_tokens("250k") == 250 * 1024
    assert parse_stage_tokens(4096) == 4096
    assert stage_label(4096) == "4k"
    assert stage_label(1000) == "1000"


def test_happy_path_document_validates_and_cells_bind_to_measurements(server):
    doc = _run(server, categories=["prose", "conv"], replicates=2)
    assert validate_smart_run(doc) == []
    assert "cells" in doc and "cells" not in doc["run"]
    for cell in doc["cells"]:
        assert cell["rc_fill"] == "not_supplied_until_basalt_change"
        assert cell["replicate_count"] == 2


def test_context_off_target_status_when_actual_differs_over_5_percent(monkeypatch):
    from betterbench.client import RunResult

    async def fake(endpoint, model, messages, **kw):
        r = RunResult(
            ok=True, prompt_tokens=2000, completion_tokens=8,
            finish_reason="stop", ttft_ms=2.0, wall_ms=3.0,
            timings={"cache_n": 0, "prompt_n": 2000,
                     "prompt_per_second": 1000.0},
        )
        r.text = "ok"
        return r

    monkeypatch.setattr(growing, "stream_chat", fake)
    doc = asyncio.run(run_growing(
        "http://unused/v1", "mock", [1024], ["prose"], replicates=1,
        output_tokens=16, rng=random.Random(1)))
    m = _measurements(doc)[0]
    assert m["status"] == "context_off_target"
    assert validate_smart_run(doc) == []


def test_cli_smart_run_writes_valid_document(server, tmp_path):
    from betterbench.cli import main

    base = server(ttft_ms=1.0, itl_ms=0.0, tokens=16,
                  timings_tokens=True, prefix_cache=True)
    out = tmp_path / "smart.json"
    main(["smart-run", "--endpoint", base, "--model", "mock",
          "--stages", "1k", "2k", "--categories", "prose",
          "--replicates", "1", "--output-tokens", "16",
          "--out", str(out), "--no-update-check"])
    doc = json.loads(out.read_text())
    assert validate_smart_run(doc) == []
    assert doc["sessions"][0]["session_id"] == "r1-prose"

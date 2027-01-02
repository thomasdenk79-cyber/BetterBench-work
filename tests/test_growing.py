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
    assert set(CATEGORY_TASKS) == {"prose", "conv", "struct", "code", "raw"}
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

    base = server(ttft_ms=1.0, itl_ms=1.0, tokens=16,
                  timings_tokens=True, prefix_cache=True)
    out = tmp_path / "smart.json"
    main(["smart-run", "--endpoint", base, "--model", "mock",
          "--stages", "1k", "2k", "--categories", "prose",
          "--replicates", "1", "--output-tokens", "16",
          "--out", str(out), "--no-update-check"])
    doc = json.loads(out.read_text())
    assert validate_smart_run(doc) == []
    assert doc["sessions"][0]["session_id"] == "r1-prose"


def test_compact_like_filler_correction_stays_within_five_percent(server):
    """BBA-3 review (A): 256 output tokens at a small stage must not push the
    following stage beyond the 5 % context target; the observed chars/token
    ratio corrects the next filler."""
    base = server(ttft_ms=1.0, itl_ms=0.0, tokens=256,
                  timings_tokens=True, prefix_cache=True)
    doc = asyncio.run(run_growing(
        base, "mock", [1024, 2048], ["prose"], replicates=1,
        output_tokens=256, rng=random.Random(7)))
    ms = _measurements(doc)
    assert ms[0]["status"] == "ok"
    assert abs(ms[0]["prompt_tokens"] - 1024) / 1024 <= 0.05
    assert ms[1]["status"] == "ok"
    assert abs(ms[1]["prompt_tokens"] - 2048) / 2048 <= 0.05
    assert validate_smart_run(doc) == []


def test_filler_correction_still_reports_context_off_target_when_server_differs(monkeypatch):
    """BBA-3 review (A): if the server tokenizes unexpectedly, success is not
    faked; the stage keeps context_off_target."""
    from betterbench.client import RunResult

    calls = {"n": 0}

    async def fake(endpoint, model, messages, **kw):
        calls["n"] += 1
        pt = 1024 if calls["n"] == 1 else 2600
        r = RunResult(
            ok=True, prompt_tokens=pt, completion_tokens=256,
            finish_reason="stop", ttft_ms=1.0, wall_ms=2.0,
            timings={"cache_n": 0, "prompt_n": pt,
                     "prompt_per_second": 1000.0,
                     "predicted_n": 256, "predicted_ms": 0.0},
        )
        r.text = "x " * 256
        return r

    monkeypatch.setattr(growing, "stream_chat", fake)
    doc = asyncio.run(run_growing(
        "http://unused/v1", "mock", [1024, 2048], ["prose"], replicates=1,
        output_tokens=256, rng=random.Random(1)))
    ms = _measurements(doc)
    assert ms[0]["status"] == "ok"
    assert ms[1]["status"] == "context_off_target"
    assert validate_smart_run(doc) == []


def test_s1_cache_hit_is_marked_as_anomaly(server):
    """BBA-3 review (B): S1 cache_n > 0 stays prefix_state unknown AND gets an
    explicit anomaly status so a nonce/isolation defect is visible."""
    base = server(ttft_ms=1.0, itl_ms=0.0, tokens=16,
                  timings_tokens=True, prefix_cache=True, timings_cache_n=64)
    doc = asyncio.run(run_growing(
        base, "mock", [1024, 2048], ["prose"], replicates=1,
        output_tokens=16, rng=random.Random(7)))
    first = _measurements(doc)[0]
    assert first["cache_n"] == 64
    assert first["prefix_state"] == "unknown"
    assert first["status"] == growing.S1_PREFIX_ANOMALY_STATUS
    assert validate_smart_run(doc) == []


def test_adapter_evidence_is_accepted_without_signature_break(server):
    """BBA-3 review (C): BBA-4 adapter evidence can be passed as an optional
    dict; without it the states stay unknown."""
    base = server(ttft_ms=1.0, itl_ms=0.0, tokens=16,
                  timings_tokens=True, prefix_cache=True)
    doc = asyncio.run(run_growing(
        base, "mock", [1024], ["prose"], replicates=1, output_tokens=16,
        adapter_evidence={
            "engine_instance_id": "pid-4242-start-20261230T101500Z",
            "engine_state": "process_warm",
            "storage_state": "verified_warm",
        },
        rng=random.Random(7)))
    m = _measurements(doc)[0]
    assert m["engine_instance_id"] == "pid:4242@20261230T101500Z"
    assert m["engine_state"] == "process_warm"
    assert m["storage_state"] == "verified_warm"
    default_doc = _run(server)
    dm = _measurements(default_doc)[0]
    assert dm["engine_instance_id"] == "unknown"
    assert dm["engine_state"] == "unknown"
    assert dm["storage_state"] == "unknown"


def test_cascade_cell_without_measurement_validates():
    """BBA-3 review (C): a BBA-4 cascade cell marked
    not_attempted_upstream_invalid is exempt from the measurement binding."""
    doc = {
        "schema": "smart-run/1",
        "run": {"rc_fill": None},
        "sessions": [{
            "session_id": "r1-prose",
            "measurements": [{
                "session_id": "r1-prose", "replicate": 1, "category": "prose",
                "stage": "1k", "target_context_tokens": 1024,
                "peer_group": "solo", "client_count": 1,
                "prompt_tokens": 1024, "delta_context_tokens": 1024,
                "cache_n": 0, "prompt_n": 1024, "max_tokens": 16,
                "completion_tokens": 16, "finish_reason": "stop",
                "ttft_ms": 1.0, "wall_ms": 2.0,
                "timings": {"cache_n": 0, "prompt_n": 1024,
                            "prompt_per_second": 1000.0},
                "start_monotonic_ms": 1.0, "end_monotonic_ms": 2.0,
                "engine_instance_id": "unknown", "engine_state": "unknown",
                "prefix_state": "cold", "storage_state": "unknown",
                "status": "ok", "missing": [],
            }],
        }],
        "cells": [
            {"category": "prose", "stage": "1k", "target_context_tokens": 1024,
             "replicate_count": 1, "rc_fill": "not_supplied_until_basalt_change",
             "statuses": ["ok"]},
            {"category": "prose", "stage": "4k", "target_context_tokens": 4096,
             "replicate_count": 1, "rc_fill": "not_supplied_until_basalt_change",
             "statuses": ["not_attempted_upstream_invalid"]},
        ],
    }
    assert validate_smart_run(doc) == []
    doc["cells"][1]["statuses"] = ["ok"]
    assert any("has no measurement" in i for i in validate_smart_run(doc))


# --- BBA-4 integration fixes (I1 id format + cell_gate wiring) --------------

def test_adapter_evidence_pid_start_reaches_warm_verified_end_to_end():
    from betterbench.cell_gate import (
        ENGINE_PROCESS_WARM,
        THERMAL_UNKNOWN,
        THERMAL_VERIFIED,
        OsCacheEvidence,
        WarmupEvidence,
        evaluate_warm_proof,
    )

    eid, _, _ = growing.resolve_adapter_evidence({
        "pid": 4242,
        "start_time": "2026-12-30T10:00:00Z",
        "engine_state": "process_warm",
        "storage_state": "verified_warm",
    })
    assert eid == "pid:4242@2026-12-30T10:00:00Z"
    wp = evaluate_warm_proof(
        warmup=WarmupEvidence(
            warmup_passes=2,
            warmup_decode_rates=(100.0, 101.0),
            engine_instance_id=eid,
        ),
        stage_index=1,
        cache_n=960,
        prev_prompt_tokens=1000,
        os_cache=OsCacheEvidence(1.0, 2.0, 3.0, 4.0),
    )
    assert wp.engine_state == ENGINE_PROCESS_WARM
    assert wp.engine_instance_id == eid
    assert wp.thermal_label == THERMAL_VERIFIED
    assert wp.headline_eligible is True
    assert wp.issues == ()
    opaque, _, _ = growing.resolve_adapter_evidence({
        "engine_instance_id": "run-20261230-001"})
    wp2 = evaluate_warm_proof(
        warmup=WarmupEvidence(
            warmup_passes=2,
            warmup_decode_rates=(100.0, 101.0),
            engine_instance_id=opaque,
        ),
        stage_index=0,
        cache_n=0,
        os_cache=OsCacheEvidence(1.0, 2.0, 3.0, 4.0),
    )
    assert wp2.engine_state == "unknown"
    assert wp2.thermal_label == THERMAL_UNKNOWN
    assert wp2.headline_eligible is False
    assert "engine_instance_id_missing" in wp2.issues


def test_cli_rejects_opaque_engine_instance_id(tmp_path):
    from betterbench import cli

    with pytest.raises(SystemExit) as exc:
        cli.main([
            "smart-run", "--endpoint", "http://127.0.0.1:1/v1",
            "--model", "mock", "--stages", "1k",
            "--engine-instance-id", "opaque-run-id",
            "--out", str(tmp_path / "smart.json"),
        ])
    assert "engine-instance-id" in str(exc.value)


def test_three_stable_runs_yield_screening_pass_in_cells(server):
    base = server(ttft_ms=1.0, itl_ms=10.0, tokens=16,
                  timings_tokens=True)
    doc = asyncio.run(run_growing(
        base, "mock", [1024], ["prose"], replicates=3,
        output_tokens=16, rng=random.Random(7),
        adapter_evidence={
            "pid": 4242, "start_time": "2026-12-30T10:00:00Z",
            "warmup_passes": 2, "warmup_decode_rates": [100.0, 101.0],
            "os_cache": {
                "arc_pre_gib": 1.0, "arc_post_warmup_gib": 2.0,
                "pagecache_pre_gib": 3.0, "pagecache_post_warmup_gib": 4.0,
            },
        }))
    assert validate_smart_run(doc) == []
    cell = doc["cells"][0]
    assert cell["replicate_count"] == 3
    assert cell["status"] == "screening_pass"
    assert cell["gate"]["status"] == "screening_pass"
    assert "screening_pass_early_stop" in cell["gate_reasons"]
    assert cell["attempt_index"] == 0
    assert len(cell["attempt_nonces"]) == 3
    assert len(set(cell["attempt_nonces"])) == 3
    assert cell["thermal_label"] == "warm_verified"


def test_mixed_prefix_states_are_refused_in_cells(monkeypatch):
    from betterbench.client import RunResult

    calls = {"n": 0}

    async def fake(endpoint, model, messages, **kw):
        calls["n"] += 1
        cache_n = 0 if calls["n"] % 2 == 1 else 64
        r = RunResult(
            ok=True, prompt_tokens=1024, completion_tokens=16,
            finish_reason="stop", ttft_ms=1.0, wall_ms=2.0,
            timings={"cache_n": cache_n, "prompt_n": 1024 - cache_n,
                     "prompt_per_second": 1000.0,
                     "predicted_n": 16, "predicted_ms": 160.0},
        )
        r.text = "x"
        return r

    monkeypatch.setattr(growing, "stream_chat", fake)
    doc = asyncio.run(run_growing(
        "http://unused/v1", "mock", [1024], ["prose"], replicates=2,
        output_tokens=16, rng=random.Random(1)))
    assert validate_smart_run(doc) == []
    cell = doc["cells"][0]
    assert cell["prefix_state"] == "mixed"
    assert cell["prefix_states_uniform"] is False
    assert cell["status"] == "fail"
    assert "mixed_prefix_states_refused" in cell["gate_reasons"]

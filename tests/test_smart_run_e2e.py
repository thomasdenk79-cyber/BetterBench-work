"""BBA-13: through-running mock chain for ``smart-run``.

The test walks the complete mock-only chain required by the audit:

    plan -> calibration -> compact smart-run -> interrupt -> resume -> validation

It proves the integration without a GPU.  Every assertion is structural or
based on the deterministic mock engine; no wall-clock threshold is used.
"""
from __future__ import annotations

import asyncio
import json
import random
from datetime import date
from pathlib import Path

import pytest

from betterbench import calibrate, cell_plan, checkpoint, growing
from betterbench.cli import main
from betterbench.smart_profile import load_profile
from betterbench.smart_schema import validate_smart_run


REPO_ROOT = Path(__file__).resolve().parents[1]
COMPACT_PROFILE = REPO_ROOT / "config" / "smart-compact.json"
BINARY_SHA = "a" * 64
PACK_SHA = "b" * 64


def _mock_base(server):
    return server(ttft_ms=1.0, itl_ms=1.0, tokens=128,
                  timings_tokens=True, prefix_cache=True)


def _compact_plan_cells():
    """Planner-native cells for the reduced compact mock run."""
    load_key = {
        "binary_sha": BINARY_SHA,
        "pack_sha": PACK_SHA,
        "pack_path": "/srv/llm-models/qwen4.gguf",
        "filesystem": "ext4",
        "gpu_assignment": "gpu0",
        "kv_format": "q8",
        "ple_io": "direct",
        "row_cache": "off",
        "engine_flags": {"served_model": "qwen4"},
    }
    cells = []
    for category in ("prose", "conv"):
        for stage in ("1k", "2k"):
            cells.append({
                "id": f"compact-{category}-{stage}",
                "topic": "compact_reference",
                **load_key,
            })
    return cells


def test_mock_e2e_chain_plan_calibration_compact_abort_resume_validate(
        server, tmp_path, monkeypatch):
    base = _mock_base(server)

    # 1. Plan (cell_plan): compact cells share one load key; a stray buffered
    #    cell for a non-buffered topic is rejected and never silently dropped.
    cells = _compact_plan_cells()
    cells.append({
        "id": "kernel-buffered-stray",
        "topic": "kernel_patch",
        "buffered": True,
        "binary_sha": BINARY_SHA,
        "pack_sha": PACK_SHA,
    })
    plan = cell_plan.plan_cells(cells, today=date(2026, 12, 30))
    assert plan["accepted_cells"] == 4
    assert plan["rejected_count"] == 1
    assert plan["rejected_cells"][0]["id"] == "kernel-buffered-stray"
    assert "buffered not allowed" in plan["rejected_cells"][0]["reason"]
    assert plan["loads_total"] == 1
    assert len(plan["groups"]) == 1
    assert plan["groups"][0]["load_key"]["ple_io"] == "direct"

    # 2. Calibration (BBA-5): deterministic mock engine, known decode rate.
    profile = load_profile(COMPACT_PROFILE)
    cal = asyncio.run(calibrate.run_calibration(
        base, "mock",
        plan_stages=[1024, 2048], plan_output_tokens=16,
        replicates=2, categories=["prose", "conv"],
        rng=random.Random(7),
    ))
    estimate = cal["estimate"]
    assert estimate["status"] == "ok"
    assert len(cal["samples"]) == 2
    assert [e["stage"] for e in estimate["stages"]] == ["1k", "2k"]
    assert all(e["extrapolated"] is False for e in estimate["stages"])
    assert estimate["decode_tps"] == pytest.approx(1000.0, rel=0.02)
    assert calibrate.validate_request_timeout(
        profile.request_timeout_s, estimate, [1024, 2048]) == []
    assert calibrate.check_max_minutes(estimate, 60.0) == []

    # 3. Compact smart-run with a simulated interrupt after two sessions.
    out = tmp_path / "smart-run.json"
    cp = tmp_path / "measurements.jsonl"
    meta = tmp_path / "server-meta.json"
    meta.write_text(json.dumps({"max_running": 2}))
    argv = [
        "smart-run", "--endpoint", base, "--model", "mock",
        "--stages", "1k", "2k", "--categories", "prose", "conv",
        "--replicates", "2", "--output-tokens", "16",
        "--profile", str(COMPACT_PROFILE),
        "--binary-sha256", BINARY_SHA, "--pack-sha256", PACK_SHA,
        "--checkpoint", str(cp), "--out", str(out), "--no-update-check",
        "--server-meta", str(meta),
    ]
    real_stream = growing.stream_chat
    state = {"calls": 0, "interrupt_at": 5, "prompt_ids": []}

    async def interrupting_stream(endpoint, model, messages, **kw):
        state["calls"] += 1
        state["prompt_ids"].append(kw.get("prompt_id"))
        if state["calls"] == state["interrupt_at"]:
            raise KeyboardInterrupt("simulated interrupt before session 3")
        return await real_stream(endpoint, model, messages, **kw)

    monkeypatch.setattr(growing, "stream_chat", interrupting_stream)
    with pytest.raises(KeyboardInterrupt):
        main(argv)
    assert not out.exists()
    sessions, warnings, identity = checkpoint.read_checkpoint(cp)
    assert warnings == []
    assert [s["session_id"] for s in sessions] == ["r1-prose", "r1-conv"]
    assert identity["profile_hash"] is not None
    assert identity["binary_sha256"] == BINARY_SHA
    assert identity["pack_sha256"] == PACK_SHA
    assert state["calls"] == 5  # 2 sessions x 2 stages, then interrupt

    # 4. Resume (BBA-6): fresh warmup, remaining sessions, same identity.
    state["prompt_ids"].clear()
    main(argv + ["--resume"])
    assert state["prompt_ids"][0] == "resume-warmup"
    assert state["prompt_ids"][1:] == [
        "r2-conv-1k", "r2-conv-2k", "r2-prose-1k", "r2-prose-2k"]
    sessions_after, warnings_after, _ = checkpoint.read_checkpoint(cp)
    assert warnings_after == []
    assert len(sessions_after) == 4

    # 5. Validation: complete smart-run/1 document without any defect.
    doc = json.loads(out.read_text(encoding="utf-8"))
    assert validate_smart_run(doc) == []
    assert doc["run"]["resumed"] is True
    assert doc["run"]["profile"] == "smart-compact"
    assert doc["run"]["calibration"]["estimate"]["status"] == "ok"
    assert doc["server_meta"]["status"] == "supplied"
    assert doc["server_adapter"]["max_running"] == 2
    assert [s["session_id"] for s in doc["sessions"]] == [
        "r1-prose", "r1-conv", "r2-conv", "r2-prose"]
    assert len(doc["cells"]) == 4
    by_key = {(c["category"], c["stage"]): c for c in doc["cells"]}
    for category in ("prose", "conv"):
        first = by_key[(category, "1k")]
        second = by_key[(category, "2k")]
        assert first["replicate_count"] == 2
        assert second["replicate_count"] == 2
        assert first["statuses"] == ["ok", "ok"]
        assert second["statuses"] == ["ok", "ok"]
        assert first["prefix_state"] == "cold"
        assert second["prefix_state"] == "incremental"
        assert first["prefix_states_uniform"] is True
        assert second["prefix_states_uniform"] is True
        # Resume warmup ok is NOT invented into a warm claim: without adapter
        # evidence cells stay honest ("unknown" / "unknown thermal state").
        assert first["engine_state"] == "unknown"
        assert second["engine_state"] == "unknown"
        assert first["thermal_label"] == "unknown thermal state"
        assert second["thermal_label"] == "unknown thermal state"
    assert all(m["engine_state"] == "unknown"
               for s in doc["sessions"] for m in s["measurements"])


def test_mock_growing_projection_is_deterministic_with_fixed_seed(server):
    """Same fresh mock engine and seed yield the same measurements."""
    base_first = _mock_base(server)
    base_second = _mock_base(server)
    opts = dict(stages=[1024, 2048], categories=["prose", "conv"],
                replicates=2, output_tokens=16, rng=random.Random(7))
    first = asyncio.run(growing.run_growing(base_first, "mock", **opts))
    opts["rng"] = random.Random(7)
    second = asyncio.run(growing.run_growing(base_second, "mock", **opts))

    def projection(doc):
        return [
            (s["session_id"], [
                (m["stage"], m["prompt_tokens"], m["cache_n"],
                 m["prefix_state"], m["status"])
                for m in s["measurements"]
            ])
            for s in doc["sessions"]
        ]

    assert validate_smart_run(first) == []
    assert validate_smart_run(second) == []
    assert projection(first) == projection(second)

def test_resume_warmup_failure_is_fail_closed(server, tmp_path, monkeypatch):
    """A failed resume warmup aborts visibly; no resumed cell is measured."""
    base = _mock_base(server)
    out = tmp_path / "smart-run.json"
    cp = tmp_path / "measurements.jsonl"
    meta = tmp_path / "server-meta.json"
    meta.write_text(json.dumps({"max_running": 2}))
    argv = [
        "smart-run", "--endpoint", base, "--model", "mock",
        "--stages", "1k", "2k", "--categories", "prose", "conv",
        "--replicates", "2", "--output-tokens", "16",
        "--profile", str(COMPACT_PROFILE),
        "--binary-sha256", BINARY_SHA, "--pack-sha256", PACK_SHA,
        "--checkpoint", str(cp), "--out", str(out), "--no-update-check",
        "--server-meta", str(meta),
    ]
    real_stream = growing.stream_chat
    state = {"calls": 0}

    async def interrupting_stream(endpoint, model, messages, **kw):
        state["calls"] += 1
        if state["calls"] == 5:
            raise KeyboardInterrupt("simulated interrupt before session 3")
        return await real_stream(endpoint, model, messages, **kw)

    monkeypatch.setattr(growing, "stream_chat", interrupting_stream)
    with pytest.raises(KeyboardInterrupt):
        main(argv)
    sessions, warnings, _ = checkpoint.read_checkpoint(cp)
    assert warnings == []
    assert [s["session_id"] for s in sessions] == ["r1-prose", "r1-conv"]

    # Resume with a failing warmup: fail closed before rest sessions.
    calls = {"resume": 0}

    async def failing_resume_warmup(endpoint, model, messages, **kw):
        calls["resume"] += 1
        if kw.get("prompt_id") == "resume-warmup":
            class _Failed:
                ok = False
                error = "mock warmup failure"
            return _Failed()
        return await real_stream(endpoint, model, messages, **kw)

    monkeypatch.setattr(growing, "stream_chat", failing_resume_warmup)
    with pytest.raises(SystemExit) as exc:
        main(argv + ["--resume"])
    assert "resume warmup failed" in str(exc.value)
    assert calls["resume"] == 1
    assert not out.exists()
    sessions_after, warnings_after, _ = checkpoint.read_checkpoint(cp)
    assert warnings_after == []
    assert len(sessions_after) == 2

    # A later resume with a successful warmup proceeds as before.
    monkeypatch.setattr(growing, "stream_chat", real_stream)
    main(argv + ["--resume"])
    doc = json.loads(out.read_text(encoding="utf-8"))
    assert validate_smart_run(doc) == []
    assert len(doc["sessions"]) == 4


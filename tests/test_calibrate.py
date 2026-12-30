"""Acceptance tests for BBA-5 calibration and remaining-time estimate."""
from __future__ import annotations

import asyncio
import json

import pytest

from betterbench import calibrate
from betterbench.client import RunResult


def _fake_result(prompt_tokens, output_tokens, prefill_tps, decode_tps,
                 fixed_s):
    prefill_s = prompt_tokens / prefill_tps
    decode_s = output_tokens / decode_tps
    wall_ms = (fixed_s + prefill_s + decode_s) * 1000.0
    r = RunResult(
        ok=True, prompt_tokens=prompt_tokens, completion_tokens=output_tokens,
        finish_reason="stop", ttft_ms=prefill_s * 1000.0, wall_ms=wall_ms,
        timings={
            "prompt_n": prompt_tokens,
            "prompt_per_second": prefill_tps,
            "predicted_n": output_tokens,
            "predicted_ms": decode_s * 1000.0,
            "cache_n": 0,
        },
    )
    r.text = "ok"
    return r


def test_mock_known_rate_within_tolerance(server, monkeypatch):
    base = server(ttft_ms=20.0, itl_ms=1.0, tokens=128,
                  timings_tokens=True, prefix_cache=True)
    cal = asyncio.run(calibrate.run_calibration(
        base, "mock", warmup=False, rng=__import__("random").Random(7)))
    est = cal["estimate"]
    assert est["status"] == "ok"
    # Engine timings say decode = 1 token / 1 ms = 1000 tok/s exactly.
    assert est["decode_tps"] == pytest.approx(1000.0, rel=0.02)
    probes = cal["samples"]
    assert len(probes) == 2
    expected_prefill = (
        sum(p["timings"]["prompt_n"] for p in probes)
        / sum(p["timings"]["prompt_n"] / p["timings"]["prompt_per_second"]
              for p in probes))
    assert est["prefill_tps"] == pytest.approx(expected_prefill, rel=0.02)
    assert est["fixed_s"] >= 0.0
    assert cal["estimates"][0]["after_stage"] == "4k"
    assert cal["estimates"][1]["after_stage"] == "16k"
    assert all(p["kind"] == "calibration_probe" for p in probes)


def test_known_rates_and_fixed_cost_exact_with_fake_engine(monkeypatch):
    def fake(prompt_n, out):
        async def _call(endpoint, model, messages, **kw):
            return _fake_result(prompt_n, kw.get("max_tokens", out),
                                1000.0, 512.0, 0.05)
        return _call

    calls = {"n": 0}

    async def fake_stream(endpoint, model, messages, **kw):
        calls["n"] += 1
        prompt_n = 4096 if calls["n"] == 1 else 16384
        return _fake_result(prompt_n, 128, 1000.0, 512.0, 0.05)

    monkeypatch.setattr(calibrate, "stream_chat", fake_stream)
    cal = asyncio.run(calibrate.run_calibration(
        "http://unused/v1", "mock", warmup=False,
        plan_stages=[1024, 4096, 16384, 65536], plan_output_tokens=128,
        rng=__import__("random").Random(1)))
    est = cal["estimate"]
    assert est["status"] == "ok"
    assert est["prefill_tps"] == pytest.approx(1000.0, rel=1e-9)
    assert est["decode_tps"] == pytest.approx(512.0, rel=1e-9)
    assert est["fixed_s"] == pytest.approx(0.05, rel=1e-9)
    by_stage = {e["stage"]: e for e in est["stages"]}
    assert by_stage["4k"]["extrapolated"] is False
    assert by_stage["16k"]["extrapolated"] is False
    assert by_stage["64k"]["extrapolated"] is True
    expected_4k = 0.05 + 4096 / 1000.0 + 128 / 512.0
    assert by_stage["4k"]["estimated_s"] == pytest.approx(expected_4k)
    assert est["total_s"] == pytest.approx(sum(
        e["estimated_s"] for e in est["stages"]))


def test_missing_timings_give_estimate_unavailable(monkeypatch):
    async def fake_stream(endpoint, model, messages, **kw):
        r = RunResult(ok=True, prompt_tokens=4096, completion_tokens=128,
                      finish_reason="stop", ttft_ms=10.0, wall_ms=50.0,
                      timings=None)
        r.text = "ok"
        return r

    monkeypatch.setattr(calibrate, "stream_chat", fake_stream)
    cal = asyncio.run(calibrate.run_calibration(
        "http://unused/v1", "mock", warmup=False,
        plan_stages=[1024, 16384], plan_output_tokens=128,
        rng=__import__("random").Random(1)))
    est = cal["estimate"]
    assert est["status"] == "estimate_unavailable"
    assert est["prefill_tps"] is None
    assert est["decode_tps"] is None
    assert est["fixed_s"] is None
    assert est["total_s"] is None
    assert any("timings" in m for m in est["missing"])
    assert all(e["estimated_s"] is None for e in est["stages"])
    assert calibrate.format_estimate(est).startswith("estimate_unavailable")


def test_exceeding_max_minutes_starts_no_session(server, tmp_path):
    from betterbench.cli import main

    base = server(ttft_ms=5.0, itl_ms=1.0, tokens=128,
                  timings_tokens=True, prefix_cache=True)
    out = tmp_path / "smart.json"
    checkpoint = tmp_path / "measurements.jsonl"
    with pytest.raises(SystemExit) as exc:
        main(["smart-run", "--endpoint", base, "--model", "mock",
              "--stages", "1k", "2k", "--categories", "prose",
              "--replicates", "1", "--output-tokens", "128",
              "--max-minutes", "0.001", "--out", str(out),
              "--checkpoint", str(checkpoint),
              "--no-update-check"])
    assert "exceeds --max-minutes" in str(exc.value)
    assert not out.exists()
    assert not checkpoint.exists()


def test_fixed_cost_does_not_scale_with_rate():
    def sample(prompt_n, prefill_tps, decode_tps, fixed_s=0.1):
        return {
            "stage": "x",
            "ok": True,
            "wall_ms": (fixed_s + prompt_n / prefill_tps
                        + 128 / decode_tps) * 1000.0,
            "timings": {
                "prompt_n": prompt_n,
                "prompt_per_second": prefill_tps,
                "predicted_n": 128,
                "predicted_ms": 128 / decode_tps * 1000.0,
            },
        }

    slow = calibrate.estimate_from_samples(
        [sample(4096, 1000.0, 512.0), sample(16384, 1000.0, 512.0)],
        [4096, 16384], output_tokens=128)
    fast = calibrate.estimate_from_samples(
        [sample(4096, 2000.0, 1024.0), sample(16384, 2000.0, 1024.0)],
        [4096, 16384], output_tokens=128)
    assert slow["status"] == "ok" and fast["status"] == "ok"
    assert slow["fixed_s"] == pytest.approx(0.1)
    assert fast["fixed_s"] == pytest.approx(0.1)
    s4 = slow["stages"][0]["estimated_s"]
    f4 = fast["stages"][0]["estimated_s"]
    assert s4 == pytest.approx(0.1 + 4096 / 1000.0 + 128 / 512.0)
    assert f4 == pytest.approx(0.1 + 4096 / 2000.0 + 128 / 1024.0)
    # The fixed component in both stays 0.1, only variable terms shrink.
    assert (s4 - 0.1) == pytest.approx(2.0 * (f4 - 0.1))


def test_request_timeout_must_exceed_double_expected_ttft():
    est = calibrate.estimate_from_samples(
        [{
            "stage": "16k", "ok": True,
            "wall_ms": (0.05 + 16384 / 1000.0 + 128 / 512.0) * 1000.0,
            "timings": {
                "prompt_n": 16384, "prompt_per_second": 1000.0,
                "predicted_n": 128, "predicted_ms": 250.0,
            },
        }],
        [16384], output_tokens=128)
    ttft = est["longest_expected_ttft_s"]
    assert ttft == pytest.approx(0.05 + 16.384)
    assert calibrate.validate_request_timeout(2 * ttft, est, [16384])
    assert calibrate.validate_request_timeout(2 * ttft - 0.01, est, [16384])
    assert calibrate.validate_request_timeout(2 * ttft + 0.5, est, [16384]) == []


def test_cli_calibrate_only_writes_estimate_without_sessions(server, tmp_path):
    from betterbench.cli import main

    base = server(ttft_ms=10.0, itl_ms=1.0, tokens=128,
                  timings_tokens=True, prefix_cache=True)
    out = tmp_path / "cal.json"
    main(["smart-run", "--endpoint", base, "--model", "mock",
          "--stages", "1k", "4k", "16k", "64k", "--categories", "prose",
          "--replicates", "1", "--output-tokens", "128",
          "--calibrate-only", "--out", str(out), "--no-update-check"])
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["kind"] == "calibration"
    assert data["estimate"]["status"] == "ok"
    assert len(data["samples"]) == 2
    assert len(data["estimates"]) == 2
    by_stage = {e["stage"]: e for e in data["estimate"]["stages"]}
    assert by_stage["64k"]["extrapolated"] is True
    assert "sessions" not in data
    assert not (tmp_path / "measurements.jsonl").exists()


def test_timeout_resolution_prefers_profile_contract():
    class Profile:
        request_timeout_s = 900.0

    assert calibrate.resolve_request_timeout_s(
        {"request_timeout_s": 600}, explicit=1.0, fallback=2.0) == (
            600.0, "profile.request_timeout_s")
    assert calibrate.resolve_request_timeout_s(
        Profile(), explicit=1.0, fallback=2.0) == (
            900.0, "profile.request_timeout_s")
    assert calibrate.resolve_request_timeout_s(
        "compact", explicit=42.0, fallback=2.0) == (
            42.0, "--request-timeout-s")
    assert calibrate.resolve_request_timeout_s(
        "compact", fallback=2.0) == (2.0, "config.timeout_s")


def test_cli_unavailable_estimate_aborts_before_run(server, tmp_path):
    from betterbench.cli import main

    base = server(ttft_ms=1.0, itl_ms=0.0, tokens=128)
    out = tmp_path / "smart.json"
    cp = tmp_path / "measurements.jsonl"
    with pytest.raises(SystemExit) as exc:
        main(["smart-run", "--endpoint", base, "--model", "mock",
              "--stages", "1k", "--categories", "prose",
              "--replicates", "1", "--output-tokens", "128",
              "--out", str(out), "--checkpoint", str(cp),
              "--no-update-check"])
    assert "estimate_unavailable" in str(exc.value)
    assert not out.exists()
    assert not cp.exists()


def test_cli_timeout_gate_uses_explicit_request_timeout(server, tmp_path):
    from betterbench.cli import main

    base = server(ttft_ms=10.0, itl_ms=1.0, tokens=128,
                  timings_tokens=True, prefix_cache=True)
    out = tmp_path / "smart.json"
    cp = tmp_path / "measurements.jsonl"
    with pytest.raises(SystemExit) as exc:
        main(["smart-run", "--endpoint", base, "--model", "mock",
              "--stages", "1k", "--categories", "prose",
              "--replicates", "1", "--output-tokens", "128",
              "--request-timeout-s", "0.001",
              "--out", str(out), "--checkpoint", str(cp),
              "--no-update-check"])
    assert "must exceed twice" in str(exc.value)
    assert not out.exists()
    assert not cp.exists()


def test_cli_smart_run_wires_profile_object_to_timeout_gate_and_identity(
        tmp_path, monkeypatch):
    """End-to-end merge contract: profile file -> SmartProfile object ->
    timeout gate (profile value wins) and checkpoint identity hash via
    as_dict(); plan subcommand remains separate and importable."""
    import json as json_mod
    from betterbench import calibrate, cli, growing
    from betterbench.checkpoint import profile_hash
    from betterbench.smart_profile import load_profile

    prof_path = tmp_path / "profile.json"
    prof_path.write_text(json_mod.dumps({
        "stages": [1024],
        "output_tokens": 16,
        "output_rationale": "test profile for wiring",
        "categories": ["prose"],
        "replicates_min": 1,
        "replicates_max": 1,
        "request_timeout_s": 777.0,
        "ple_io": "direct",
    }))
    loaded = load_profile(prof_path)
    assert profile_hash(loaded) == profile_hash(loaded.as_dict())

    estimate = {
        "status": "ok",
        "prefill_tps": 1000.0,
        "decode_tps": 100.0,
        "fixed_s": 0.1,
        "total_s": 1.0,
        "longest_expected_ttft_s": 1.0,
        "stages": [{"stage": "1k", "target_context_tokens": 1024,
                    "estimated_s": 1.0}],
        "missing": [],
    }

    async def fake_calibration(*a, **kw):
        return {"estimate": estimate, "samples": [], "estimates": []}

    captured = {}

    async def fake_smart_run(endpoint, model, stages, categories, **kw):
        captured.update(kw)
        captured["identity_hash"] = profile_hash(kw.get("profile_obj"))
        return {"schema": "smart-run/1", "run": {}, "sessions": [], "cells": []}

    monkeypatch.setattr(calibrate, "run_calibration", fake_calibration)
    monkeypatch.setattr(growing, "smart_run", fake_smart_run)
    # cmd_smart_run imports smart_run from growing at call time.
    monkeypatch.setattr(
        cli, "validate_smart_run", lambda doc: [], raising=False)

    out = tmp_path / "smart.json"
    cp = tmp_path / "measurements.jsonl"
    cli.main([
        "smart-run", "--endpoint", "http://127.0.0.1:1/v1", "--model", "mock",
        "--stages", "1k", "--categories", "prose", "--replicates", "1",
        "--output-tokens", "16", "--profile", str(prof_path),
        "--request-timeout-s", "10.0",
        "--binary-sha256", "a" * 64, "--pack-sha256", "b" * 64,
        "--checkpoint", str(cp), "--out", str(out), "--no-update-check",
    ])
    assert captured["timeout"] == 777.0  # profile beats explicit CLI override
    assert captured["profile_obj"].as_dict() == loaded.as_dict()
    assert captured["identity_hash"] == profile_hash(loaded.as_dict())
    assert captured["profile"] == "profile"

    # plan subcommand still works on its own family.
    cells = tmp_path / "cells.json"
    cells.write_text(json_mod.dumps([
        {"topic": "ple_io_mode", "binary_sha": "a", "pack_sha": "b"}
    ]))
    plan_out = tmp_path / "plan.json"
    cli.main(["plan", str(cells), "--out", str(plan_out),
              "--no-update-check"])
    assert plan_out.exists()

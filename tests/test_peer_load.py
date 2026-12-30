"""Acceptance tests for the BBA-11 peer load driver (``peer-load/1``)."""
from __future__ import annotations

import asyncio
import json
import random
import re

import pytest

from betterbench import peer_load
from betterbench.client import RunResult
from betterbench.peer_load import (
    NOT_SUPPLIED,
    _summarize,
    _ttft_summary,
    assess_scaling,
    collect_gpu_rows,
    normalize_targets,
    run_peer_load,
    validate_peer_load,
)
from betterbench.server_adapter import SCHEMA_ID as ADAPTER_SCHEMA


def _targets(*models, **overrides):
    out = []
    for i, model in enumerate(models):
        t = {
            "id": f"t{i}",
            "endpoint": f"http://127.0.0.1:{9000 + i}/v1",
            "model": model,
            "gpu_uuids": [f"GPU-{i}"],
            "slots": 4,
            "weight": 1.0,
        }
        t.update(overrides)
        out.append(t)
    return out


def _fake_result(tokens=5, *, ttft=10.0, wall=30.0, decode=100.0,
                 pn=5, pm=50.0):
    return RunResult(
        ok=True, completion_tokens=tokens, prompt_tokens=10,
        ttft_ms=ttft, wall_ms=wall, decode_tps=decode,
        decode_wall_ms=wall, finish_reason="stop",
        timings={"predicted_n": pn, "predicted_ms": pm,
                 "prompt_per_second": 1000.0, "cache_n": 0, "prompt_n": 10},
    )


def test_two_mock_servers_known_rate_and_per_target_contribution(server):
    base_a = server(ttft_ms=5.0, itl_ms=10.0, tokens=8, timings_tokens=True)
    base_b = server(ttft_ms=5.0, itl_ms=10.0, tokens=8, timings_tokens=True)
    targets = [
        {"id": "a", "endpoint": base_a, "model": "mock",
         "gpu_uuids": ["GPU-A"], "slots": 1, "weight": 1.0},
        {"id": "b", "endpoint": base_b, "model": "mock",
         "gpu_uuids": ["GPU-B"], "slots": 1, "weight": 1.0},
    ]
    doc = asyncio.run(run_peer_load(
        targets, peer_group="P_Pool", arm="P_Pool", pair_id="pair-1",
        client_count=2, context="1k", output_tokens=8,
        requests_per_client=2, rng=random.Random(1)))
    assert validate_peer_load(doc) == []
    summary = doc["summary"]
    assert summary["request_count"] == 4
    assert summary["error_count"] == 0
    assert summary["total_completion_tokens"] == sum(
        r["completion_tokens"] for r in doc["requests"] if r["ok"])
    wall_s = summary["common_wall_ms"] / 1000.0
    assert summary["agg_output_tps"] == pytest.approx(
        summary["total_completion_tokens"] / wall_s)
    # Both mock targets contributed; per-target contributions sum to aggregate.
    for contrib in summary["target_contributions"]:
        assert contrib["status"] == "ok"
        assert contrib["ok_count"] == 2
        assert contrib["completion_tokens"] == 16
        assert contrib["output_tps_common_wall"] > 0
    assert sum(c["output_tps_common_wall"]
               for c in summary["target_contributions"]) == pytest.approx(
                   summary["agg_output_tps"])
    # Known Flake: the ratio assertion below depends on the real
    # common_wall_ms measured with time.sleep under suite load; it passed
    # isolated and in repeated runs but can dip under heavy parallel load on a
    # slow box. The E2E test (test_smart_run_e2e.py) is NOT affected (it uses
    # no wall-clock thresholds). Kept as-is for mock-rate coverage; no flaky
    # pytest plugin is configured in this repo.
    # Known mock rate: 8 tokens over ~85 ms per request; per-request decode
    # rate is ~100 tok/s and the parallel aggregate is clearly above a single
    # request rate.
    assert summary["engine_mean_single_request_rate_tps"] == pytest.approx(
        1000.0 * 8 / 80.0)
    assert summary["agg_output_tps"] > 1.3 * summary[
        "engine_mean_single_request_rate_tps"]
    # Coarse scaling screen must name its definition and point to the
    # authoritative assess_scaling gate.
    assert "assess_scaling" in summary["scaling"]["definition"]
    assert "NOT the authoritative scaling gate" in summary["scaling_definition"]
    assert "assess_scaling" in summary["scaling"]["statement"]
    assert all(r["decode_tps"] is not None for r in doc["requests"])


def test_aggregate_is_tokens_over_common_wall_not_mean_single_rate():
    requests = [
        {
            "client": 0, "request_index": 0, "target_id": "a",
            "endpoint": "e", "model": "m", "ok": True, "error": None,
            "completion_tokens": 10, "prompt_tokens": 100,
            "ttft_ms": 100.0, "wall_ms": 1000.0, "decode_tps": 100.0,
            "decode_wall_ms": 900.0, "finish_reason": "stop",
            "timings": {"predicted_n": 10, "predicted_ms": 100.0},
            "predicted_n": 10.0, "predicted_ms": 100.0,
            "engine_single_request_rate_tps": 100.0,
            "start_monotonic_ms": 0.0, "end_monotonic_ms": 1000.0,
        },
        {
            "client": 1, "request_index": 0, "target_id": "b",
            "endpoint": "e", "model": "m", "ok": True, "error": None,
            "completion_tokens": 20, "prompt_tokens": 100,
            "ttft_ms": 200.0, "wall_ms": 1000.0, "decode_tps": 200.0,
            "decode_wall_ms": 900.0, "finish_reason": "stop",
            "timings": {"predicted_n": 20, "predicted_ms": 100.0},
            "predicted_n": 20.0, "predicted_ms": 100.0,
            "engine_single_request_rate_tps": 200.0,
            "start_monotonic_ms": 500.0, "end_monotonic_ms": 2000.0,
        },
    ]
    doc = {
        "run": {"client_count": 2, "pair_id": "p", "stage": "1k"},
        "targets": [
            {"id": "a", "endpoint": "e", "model": "m", "weight": 1.0,
             "slots": 1, "queue_slots": 0},
            {"id": "b", "endpoint": "e", "model": "m", "weight": 1.0,
             "slots": 1, "queue_slots": 0},
        ],
        "requests": requests,
        "summary": {},
    }
    _summarize(doc)
    # Common wall = 0..2000 ms = 2 s; sum tokens = 30 -> 15 tok/s.
    s = doc["summary"]
    assert s["common_wall_ms"] == 2000.0
    assert s["agg_output_tps"] == pytest.approx(15.0)
    # Engine timings ratio is 1000*(30)/(200) = 150 tok/s, clearly NOT the
    # aggregate throughput and labelled as mean single-request rate.
    assert s["engine_mean_single_request_rate_tps"] == pytest.approx(150.0)
    assert "NOT aggregate throughput" in s[
        "engine_mean_single_request_rate_definition"]
    assert s["mean_request_decode_tps"] == pytest.approx(150.0)
    # TTFT p50 over two values is 150 ms, p95 not supplied for n < 100.
    assert s["ttft_ms"]["p50"] == pytest.approx(150.0)
    assert s["ttft_ms"]["p95"] == NOT_SUPPLIED


def test_barrier_closed_loop_and_paired_prompts_with_new_nonce():
    events = {"active": 0, "max_active": 0}
    messages_by_arm = {}

    def make_fake(arm):
        starts, ends, contents = {}, {}, []

        async def fake(endpoint, model, messages, **kw):
            events["active"] += 1
            events["max_active"] = max(events["max_active"], events["active"])
            pid = kw["prompt_id"]
            m = re.search(r"-c(\d+)-r(\d+)$", pid)
            key = (int(m.group(1)), int(m.group(2)))
            starts[key] = __import__("time").monotonic()
            contents.append((key, messages[0]["content"]))
            await asyncio.sleep(0.03)
            ends[key] = __import__("time").monotonic()
            events["active"] -= 1
            return _fake_result()
        messages_by_arm[arm] = {"starts": starts, "ends": ends,
                               "contents": contents}
        return fake

    doc_a = asyncio.run(run_peer_load(
        _targets("mock"), peer_group="P", arm="A", pair_id="pair-x",
        client_count=3, context="1k", output_tokens=8,
        requests_per_client=2, rng=random.Random(1),
        stream_fn=make_fake("A")))
    doc_b = asyncio.run(run_peer_load(
        _targets("mock"), peer_group="P", arm="B", pair_id="pair-x",
        client_count=3, context="1k", output_tokens=8,
        requests_per_client=2, rng=random.Random(2),
        stream_fn=make_fake("B")))

    # Barrier: all 3 clients overlap on their first request.
    assert events["max_active"] == 3
    starts = messages_by_arm["A"]["starts"]
    assert max(starts[(c, 0)] for c in range(3)) - min(
        starts[(c, 0)] for c in range(3)) < 0.02
    assert doc_a["run"]["barrier_release_monotonic_ms"] <= min(
        r["start_monotonic_ms"] for r in doc_a["requests"])
    # Closed loop: second request of a client starts after its first ended.
    ends = messages_by_arm["A"]["ends"]
    for c in range(3):
        assert starts[(c, 1)] >= ends[(c, 0)]

    # Paired arms: same template/parameters, different nonce per arm.
    assert doc_a["run"]["template_sha256"] == doc_b["run"]["template_sha256"]
    assert doc_a["run"]["parameters"] == doc_b["run"]["parameters"]
    assert doc_a["run"]["nonce"] != doc_b["run"]["nonce"]
    def strip(s):
        return re.sub(r"^\[bb:[0-9a-f]+\] ", "", s)
    a_msgs = [strip(c) for _, c in messages_by_arm["A"]["contents"]]
    b_msgs = [strip(c) for _, c in messages_by_arm["B"]["contents"]]
    assert a_msgs == b_msgs
    # And the nonce tags really differ in the sent prompts.
    assert messages_by_arm["A"]["contents"][0][1][:10] != \
        messages_by_arm["B"]["contents"][0][1][:10]


def test_target_outage_is_visible_and_invalidates_scaling(server):
    good = server(ttft_ms=1.0, itl_ms=1.0, tokens=8, timings_tokens=True)
    targets = [
        {"id": "good", "endpoint": good, "model": "mock",
         "gpu_uuids": [], "slots": 1, "weight": 1.0},
        {"id": "bad", "endpoint": "http://127.0.0.1:1/v1", "model": "mock",
         "gpu_uuids": [], "slots": 1, "weight": 1.0},
    ]
    doc = asyncio.run(run_peer_load(
        targets, peer_group="P", arm="P_Pool", pair_id="pair-out",
        client_count=2, context="1k", output_tokens=8,
        requests_per_client=1, timeout=0.5, rng=random.Random(3)))
    summary = doc["summary"]
    assert summary["error_count"] == 1
    assert summary["error_rate"] == pytest.approx(0.5)
    by_id = {t["id"]: t for t in summary["target_contributions"]}
    assert by_id["good"]["status"] == "ok"
    assert by_id["bad"]["status"] == "failed"
    assert by_id["bad"]["error_count"] == 1
    assert any(r["ok"] is False and r["error"]
               for r in doc["requests"] if r["target_id"] == "bad")
    # Invalid cell never yields a scaling statement.
    base = assess_scaling(doc, [doc])
    assert base["reason"] == "invalid_cell"
    assert base["speedup"] is None and base["common_speedup"] is None


def test_unpaired_or_wrong_stage_cells_have_no_scaling():
    base = _synth_doc("B_Ada", "pair-1", "1k", ["qwen4"], 80.0)
    other_pair = _synth_doc("P_Pool", "pair-2", "1k", ["qwen4"], 160.0)
    other_stage = _synth_doc("P_Pool", "pair-1", "4k", ["qwen4"], 160.0)
    for cand in (other_pair, other_stage):
        out = assess_scaling(cand, [base])
        assert out["scaling"] == "not_allowed"
        assert out["reason"] == "unpaired_cell"
        assert out["speedup"] is None
        assert out["common_speedup"] is None
    # Same pair + stage + valid single-model pool gets a speedup.
    pool = _synth_doc("P_Pool", "pair-1", "1k", ["qwen4"], 160.0)
    ok = assess_scaling(pool, [base])
    assert ok["scaling"] == "allowed"
    assert ok["speedup"] == pytest.approx(2.0)
    assert ok["common_speedup"] == pytest.approx(2.0)


def test_slot_rule_queueing_expected_blocks_scaling():
    async def fake(endpoint, model, messages, **kw):
        await asyncio.sleep(0.001)
        return _fake_result()

    # Ada example: max-running 1 + max-queue 2 -> capacity 3; 4 parallel
    # clients exceed it.
    ada = [{"id": "ada", "endpoint": "http://unused/v1", "model": "qwen4",
            "gpu_uuids": ["GPU-ADA"], "slots": 1, "queue_slots": 2,
            "weight": 1.0}]
    doc = asyncio.run(run_peer_load(
        ada, peer_group="P_Pool", arm="P_Pool", pair_id="slot-pair",
        client_count=4, context="1k", output_tokens=8,
        requests_per_client=1, stream_fn=fake, rng=random.Random(4)))
    summary = doc["summary"]
    assert summary["total_slots"] == 3
    assert summary["queueing_expected"] is True
    assert summary["scaling"]["allowed"] is False
    assert summary["scaling"]["reason"] == "queueing_expected"
    assert validate_peer_load(doc) == []
    base = _synth_doc("B_Ada", "slot-pair", "1k", ["qwen4"], 80.0)
    out = assess_scaling(doc, [base])
    assert out["scaling"] == "not_allowed"
    assert out["reason"] == "queueing_expected"
    assert out["speedup"] is None

    # With enough slots the same client_count is not queueing_expected.
    enough = [{"id": "ada", "endpoint": "http://unused/v1", "model": "qwen4",
               "gpu_uuids": ["GPU-ADA"], "slots": 4, "weight": 1.0}]
    doc2 = asyncio.run(run_peer_load(
        enough, peer_group="P_Pool", arm="P_Pool", pair_id="slot-pair",
        client_count=4, context="1k", output_tokens=8,
        requests_per_client=1, stream_fn=fake, rng=random.Random(4)))
    assert doc2["summary"]["queueing_expected"] is False
    assert doc2["summary"]["scaling"]["allowed"] is True


def test_task107_two_models_report_loss_per_model_no_common_speedup():
    mixed_requests = [
        {"ok": True, "model": "Nano", "decode_tps": 80.0},
        {"ok": True, "model": "Hy4.1", "decode_tps": 70.0},
    ]
    nano_solo = _synth_doc(
        "B_Nano", "task107", "1k", ["Nano"], 100.0,
        requests=[{"ok": True, "model": "Nano", "decode_tps": 100.0}])
    hy_solo = _synth_doc(
        "B_Hy", "task107", "1k", ["Hy4.1"], 100.0,
        requests=[{"ok": True, "model": "Hy4.1", "decode_tps": 100.0}])
    mixed = _synth_doc(
        "P_NH", "task107", "1k", ["Nano", "Hy4.1"], 130.0,
        requests=mixed_requests)
    out = assess_scaling(mixed, [nano_solo, hy_solo])
    assert out["reason"] == "multiple_models_no_common_speedup"
    assert out["speedup"] is None
    assert out["common_speedup"] is None
    losses = out["per_model_loss"]
    assert set(losses) == {"Nano", "Hy4.1"}
    assert losses["Nano"]["baseline_arm"] == "B_Nano"
    assert losses["Nano"]["loss_pct"] == pytest.approx(20.0)
    assert losses["Hy4.1"]["baseline_arm"] == "B_Hy"
    assert losses["Hy4.1"]["loss_pct"] == pytest.approx(30.0)


def test_ttft_p50_always_p95_only_at_n100():
    doc = {
        "run": {}, "targets": [],
        "requests": [
            {
                "ok": True, "completion_tokens": 1, "ttft_ms": float(v),
                "decode_tps": 10.0, "predicted_n": 1.0, "predicted_ms": 100.0,
                "target_id": "x", "error": None,
                "start_monotonic_ms": float(i * 10),
                "end_monotonic_ms": float(i * 10 + 5),
            }
            for i, v in enumerate([10.0, 20.0, 30.0, 40.0, 50.0])
        ],
        "summary": {},
    }
    doc["targets"] = [{"id": "x", "endpoint": "e", "model": "m",
                       "weight": 1.0, "slots": 5, "queue_slots": 0}]
    doc["run"] = {"client_count": 1, "pair_id": "p", "stage": "1k"}
    _summarize(doc)
    assert doc["summary"]["ttft_ms"]["n"] == 5
    assert doc["summary"]["ttft_ms"]["p50"] == pytest.approx(30.0)
    assert doc["summary"]["ttft_ms"]["p95"] == NOT_SUPPLIED
    n100 = _ttft_summary([float(i) for i in range(100)])
    assert n100["n"] == 100
    assert n100["p50"] == pytest.approx(49.5)
    assert n100["p95"] == pytest.approx(94.05)


def _make_adapter(uuid: str) -> dict:
    return {
        "schema": ADAPTER_SCHEMA,
        "captured_at": "2026-12-30T14:30:00Z",
        "cell": {"id": "peer-cell", "arm": "P_Pool", "tool": "betterbench"},
        "host": {
            "name": "P16", "bdf_host": ["0000:01:00.0"],
            "egpu_link": "thunderbolt4",
        },
        "guest": {
            "os": "Linux", "kernel": "6.8.0",
            "cpu": "AMD Ryzen 9 7950X", "ram_gib": 128,
        },
        "gpus": [{
            "index": 0, "name": "RTX PRO 6000 Blackwell", "uuid": uuid,
            "bdf_guest": "0000:01:00.0", "bdf_host": "0000:01:00.0",
            "vram_gib": 96, "driver": "620.70", "cuda": "13.5",
            "power_limit_w": 600, "power_limit_source": "nvidia-smi",
            "pcie": {"current": "5.0 x16", "max": "5.0 x16"},
            "sampler": {
                "n": 300,
                "power_draw_w": {"mean": 412.3, "max": 589.1},
                "sm_mhz": {"mean": 1980, "peak": 2437},
                "mem_mhz": {"mean": 2619, "peak": 2619},
            },
        }],
        "warm": {
            "verified": True,
            "arc_gib": {"pre": 2.1, "post_warmup": 39.0},
            "pagecache_gib": {"pre": 1.2, "post_warmup": 41.5},
            "predicate": "arc_post>=arc_pre and pagecache_post>=pagecache_pre "
                         "and warmup>=2",
        },
        "engine": {
            "binary_path": "/usr/local/bin/basalt",
            "binary_sha256": "a" * 64,
            "binary_version": "0.1.0", "build_commit": "abc1234",
            "pack_path": "/models/qwen4.pack", "pack_sha256": "b" * 64,
            "quant": "NVFP4", "kv": "fp16", "load_s": 125.0,
            "placement": {"gpu0_gib": 61.2, "ram_gib": 34.1,
                          "file_gib": 12.0, "source": "serve-load-log"},
            "engine_args": "--gpu 0 --ctx 4096 --model /models/qwen4.pack",
        },
        "missing": ["ple_rc_hit_pct", "ple_rc_fill_pct", "pcie_tx_rx"],
    }


def test_per_gpu_rows_from_two_adapter_files_and_missing_stays_empty(tmp_path):
    targets = normalize_targets([
        {"id": "a", "endpoint": "http://a/v1", "model": "m",
         "gpu_uuids": ["GPU-A"], "slots": 1, "weight": 1.0},
        {"id": "b", "endpoint": "http://b/v1", "model": "m",
         "gpu_uuids": ["GPU-B"], "slots": 1, "weight": 1.0},
    ])
    f1 = tmp_path / "host1.json"
    f2 = tmp_path / "host2.json"
    f1.write_text(json.dumps(_make_adapter("GPU-A")))
    f2.write_text(json.dumps(_make_adapter("GPU-B")))
    rows, info = collect_gpu_rows(targets, [f1, f2])
    assert all(i["loaded"] for i in info)
    assert len(rows) == 2
    by_uuid = {r["gpu_uuid"]: r for r in rows}
    assert by_uuid["GPU-A"]["bdf_guest"] == "0000:01:00.0"
    assert by_uuid["GPU-A"]["power_limit_w"] == 600
    assert by_uuid["GPU-A"]["power_draw_w_mean"] == 412.3
    assert by_uuid["GPU-A"]["sm_mhz_peak"] == 2437
    assert by_uuid["GPU-A"]["vram_gib"] == 96
    assert by_uuid["GPU-A"]["target_ids"] == ["a"]
    assert by_uuid["GPU-B"]["target_ids"] == ["b"]

    # Missing adapter file: declared rows stay present with empty values.
    missing = tmp_path / "missing.json"
    rows2, info2 = collect_gpu_rows(targets, [missing])
    assert info2[0]["loaded"] is False
    assert len(rows2) == 2
    for row in rows2:
        assert row["source"] == NOT_SUPPLIED
        assert row["bdf_guest"] is None
        assert row["power_limit_w"] is None
        assert row["sm_mhz_peak"] is None
        assert row["vram_gib"] is None


def test_cli_peer_run_writes_peer_load_document(server, tmp_path):
    from betterbench import cli

    base = server(ttft_ms=1.0, itl_ms=1.0, tokens=8, timings_tokens=True)
    targets = tmp_path / "targets.json"
    targets.write_text(json.dumps([
        {"id": "only", "endpoint": base, "model": "mock",
         "gpu_uuids": ["GPU-X"], "slots": 1, "weight": 1.0},
    ]))
    out = tmp_path / "peer.json"
    cli.main([
        "peer-run", "--targets", str(targets), "--arm", "B_Test",
        "--pair-id", "cli-pair", "--client-count", "1",
        "--context", "1k", "--output-tokens", "8",
        "--requests-per-client", "1", "--out", str(out),
    ])
    doc = json.loads(out.read_text())
    assert doc["schema"] == peer_load.SCHEMA_ID
    assert doc["run"]["arm"] == "B_Test"
    assert doc["run"]["pair_id"] == "cli-pair"
    assert doc["summary"]["request_count"] == 1
    assert doc["summary"]["error_count"] == 0
    assert "NOT aggregate throughput" in doc["summary"][
        "engine_mean_single_request_rate_definition"]
    assert doc["run"]["template_sha256"]
    assert doc["run"]["parameters"]["max_tokens"] == 8
    assert validate_peer_load(doc) == []


def test_scaling_requires_same_template_and_parameters():
    base = _synth_doc("B_Ada", "pair-compat", "1k", ["qwen4"], 80.0)
    pool = _synth_doc("P_Pool", "pair-compat", "1k", ["qwen4"], 160.0)
    ok = assess_scaling(pool, [base])
    assert ok["allowed"] is True
    assert ok["scaling"] == "allowed"
    assert ok["speedup"] == pytest.approx(2.0)

    other_template = _synth_doc(
        "P_Pool", "pair-compat", "1k", ["qwen4"], 160.0,
        template_sha256="template-sha-2")
    out = assess_scaling(other_template, [base])
    assert out["allowed"] is False
    assert out["scaling"] == "not_allowed"
    assert out["reason"] == "template_or_parameters_mismatch"
    assert out["mismatch_fields"] == ["template_sha256"]
    assert out["speedup"] is None and out["common_speedup"] is None

    other_params = _synth_doc(
        "P_Pool", "pair-compat", "1k", ["qwen4"], 160.0,
        parameters={"temperature": 0.7, "top_p": 0.95, "top_k": 20,
                    "seed": None, "max_tokens": 8})
    out = assess_scaling(other_params, [base])
    assert out["allowed"] is False
    assert out["scaling"] == "not_allowed"
    assert out["reason"] == "template_or_parameters_mismatch"
    assert out["mismatch_fields"] == ["parameters"]
    assert out["speedup"] is None and out["common_speedup"] is None

    # Missing compatibility fields refuse scaling instead of assuming equal
    # defaults (both baseline missing and candidate missing).
    legacy_base = _synth_doc(
        "B_Legacy", "pair-compat", "1k", ["qwen4"], 80.0,
        include_compat=False)
    out = assess_scaling(pool, [legacy_base])
    assert out["allowed"] is False
    assert out["reason"] == "template_or_parameters_missing"
    assert out["missing_fields"] == ["parameters", "template_sha256"]
    assert out["speedup"] is None and out["common_speedup"] is None
    legacy_cand = _synth_doc(
        "P_Legacy", "pair-compat", "1k", ["qwen4"], 160.0,
        include_compat=False)
    out = assess_scaling(legacy_cand, [base])
    assert out["allowed"] is False
    assert out["reason"] == "template_or_parameters_missing"
    assert out["missing_fields"] == ["parameters", "template_sha256"]
    assert out["speedup"] is None and out["common_speedup"] is None


def _synth_doc(arm, pair_id, stage, models, agg, *, errors=0,
               queueing=False, requests=None,
               template_sha256="template-sha-1", parameters=None,
               include_compat=True):
    if requests is None:
        requests = [{"ok": True, "model": m, "decode_tps": 100.0}
                    for m in models]
    targets = [
        {"id": f"t{i}", "endpoint": "http://unused/v1", "model": m,
         "weight": 1.0, "slots": 4, "queue_slots": 0,
         "request_count": 1}
        for i, m in enumerate(models)
    ]
    context_tokens = 1024 if stage == "1k" else 4096
    run = {
        "arm": arm, "pair_id": pair_id, "stage": stage,
        "context_tokens": context_tokens,
        "total_requests": len(requests),
        "client_count": 1,
    }
    if include_compat:
        if parameters is None:
            parameters = {
                "temperature": 0.0, "top_p": 0.95, "top_k": 20,
                "seed": None, "max_tokens": 8,
            }
        run["template_sha256"] = template_sha256
        run["parameters"] = parameters
    return {
        "schema": peer_load.SCHEMA_ID,
        "run": run,
        "targets": targets,
        "requests": requests,
        "summary": {
            "agg_output_tps": agg,
            "error_count": errors,
            "queueing_expected": queueing,
            "scaling": {
                "allowed": not queueing,
                "reason": "queueing_expected" if queueing else None,
            },
        },
    }

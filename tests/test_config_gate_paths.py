"""Contract P0-3 remainder: fail-closed config gate on all CLI paths."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from betterbench.cli import main
from betterbench.client import RunResult
from betterbench.smart_schema import validate_smart_run

REPO_ROOT = Path(__file__).resolve().parents[1]
COMPACT_PROFILE = REPO_ROOT / "config" / "smart-compact.json"

FAST_PREFILL = {
    "warmup": 0, "runs_per_category": 1,
    "run_single_stream": False, "run_concurrency": False,
    "prefill_depths": [200], "prefill_runs": 1, "prefill_warmup": 0,
    "system_sampling": False,
}

CONCURRENCY_CFG = {
    "warmup": 0, "runs_per_category": 1,
    "run_single_stream": False, "run_prefill": False,
    "run_concurrency": True, "concurrency_multiturn": True,
    "concurrency_levels": [2], "concurrency_sessions": [1],
    "concurrency_requests": 1, "system_sampling": False,
}


def _write_json(path: Path, obj) -> Path:
    path.write_text(json.dumps(obj))
    return path


def test_run_gate_missing_meta_c_gt1_and_too_small_aborts(server, tmp_path):
    base = server(ttft_ms=1.0, itl_ms=1.0, tokens=4, timings_tokens=True)
    cfg = _write_json(tmp_path / "cfg_c.json", CONCURRENCY_CFG)
    out = tmp_path / "run.json"
    with pytest.raises(SystemExit) as exc:
        main(["run", "--endpoint", base, "--model", "mock",
              "--config", str(cfg), "--out", str(out), "--no-html",
              "--comment", "gate missing meta"])
    assert "config gate" in str(exc.value)
    assert "--server-meta" in str(exc.value)
    assert not out.exists()

    meta = _write_json(tmp_path / "meta1.json", {"max_running": 1})
    with pytest.raises(SystemExit) as exc:
        main(["run", "--endpoint", base, "--model", "mock",
              "--config", str(cfg), "--server-meta", str(meta),
              "--out", str(out), "--no-html", "--comment", "gate too small"])
    assert "config gate" in str(exc.value)
    assert "max_running=1" in str(exc.value)
    assert not out.exists()


def test_run_valid_meta_concurrency_runs_and_persists_meta(server, tmp_path):
    base = server(ttft_ms=1.0, itl_ms=1.0, tokens=4, timings_tokens=True)
    cfg = _write_json(tmp_path / "cfg_c.json", CONCURRENCY_CFG)
    meta = _write_json(tmp_path / "meta2.json", {"max_running": 2,
                                                 "max_queue": 4})
    out = tmp_path / "run.json"
    main(["run", "--endpoint", base, "--model", "mock",
          "--config", str(cfg), "--server-meta", str(meta),
          "--out", str(out), "--no-html", "--comment", "gate ok"])
    doc = json.loads(out.read_text())
    assert doc["server_meta"]["status"] == "supplied"
    assert doc["server_meta"]["source"] == "--server-meta"
    assert doc["server_adapter"]["max_running"] == 2
    assert "concurrency" in doc and doc["concurrency"]


def test_run_c1_only_without_meta_allowed_with_unknown_reason(server, tmp_path):
    base = server(ttft_ms=1.0, itl_ms=1.0, tokens=4, timings_tokens=True)
    cfg = _write_json(tmp_path / "cfg_prefill.json", FAST_PREFILL)
    out = tmp_path / "run_prefill.json"
    main(["run", "--endpoint", base, "--model", "mock",
          "--config", str(cfg), "--out", str(out), "--no-html",
          "--comment", "c1 prefill no meta"])
    doc = json.loads(out.read_text())
    sm = doc["server_meta"]
    assert sm["status"] == "unknown"
    assert sm["available"] is False
    assert "--server-meta" in sm["reason"]
    assert "C1-only" in sm["reason"]
    assert "server_adapter" not in doc
    assert doc["machine"]["server"]["meta_status"] == "unknown"
    assert doc["machine"]["server"]["meta_reason"]


def _fake_ab_stream(monkeypatch):
    calls = []

    async def fake(endpoint, model, messages, **kwargs):
        calls.append(endpoint)
        r = RunResult(ok=True, category="prose", prompt_id="p1")
        r.ttft_ms = 5.0
        r.decode_tps = 100.0
        r.decode_wall_ms = 70.0
        r.n_chunks = 8
        r.update_gaps_ms = [10.0] * 7
        r.completion_tokens = 8
        r.prompt_tokens = 4
        r.token_source = "server_usage"
        r.temperature = 0.0
        r.finish_reason = "stop"
        return r

    monkeypatch.setattr("betterbench.runner.stream_chat", fake)
    return calls


def test_ab_gate_meta_and_c1_only_behavior(monkeypatch, tmp_path):
    _fake_ab_stream(monkeypatch)
    cfg = _write_json(tmp_path / "cfg_ab.json", {
        "warmup": 0, "ab_min_pairs": 1, "ab_max_pairs": 1})
    out = tmp_path / "ab.json"
    base_args = ["ab", "--endpoint-a", "http://a.test/v1",
                 "--endpoint-b", "http://b.test/v1", "--model", "mock",
                 "--config", str(cfg)]
    # meta max_running < C=1 aborts before measuring
    meta0 = _write_json(tmp_path / "meta0.json", {"max_running": 0})
    with pytest.raises(SystemExit) as exc:
        main(base_args + ["--server-meta", str(meta0), "--out", str(out)])
    assert "config gate" in str(exc.value)
    assert not out.exists()
    # valid meta runs and is persisted in report + provenance fields
    meta1 = _write_json(tmp_path / "meta1.json", {"max_running": 1})
    main(base_args + ["--server-meta", str(meta1), "--out", str(out)])
    doc = json.loads(out.read_text())
    assert doc["server_meta"]["status"] == "supplied"
    assert doc["server_adapter"]["max_running"] == 1
    # C1-only without meta is allowed with an honest unknown reason
    out2 = tmp_path / "ab_nometa.json"
    main(base_args + ["--out", str(out2)])
    doc2 = json.loads(out2.read_text())
    sm = doc2["server_meta"]
    assert sm["status"] == "unknown" and sm["available"] is False
    assert "C1-only" in sm["reason"] and "--server-meta" in sm["reason"]
    assert "server_adapter" not in doc2


def test_peer_run_gate_meta_and_c1_only_behavior(server, tmp_path):
    base_a = server(ttft_ms=1.0, itl_ms=1.0, tokens=4, timings_tokens=True)
    base_b = server(ttft_ms=1.0, itl_ms=1.0, tokens=4, timings_tokens=True)
    targets2 = _write_json(tmp_path / "targets2.json", [
        {"id": "a", "endpoint": base_a, "model": "mock",
         "gpu_uuids": ["GPU-A"], "slots": 1, "weight": 1.0},
        {"id": "b", "endpoint": base_b, "model": "mock",
         "gpu_uuids": ["GPU-B"], "slots": 1, "weight": 1.0},
    ])
    args = ["peer-run", "--targets", str(targets2), "--arm", "B_Test",
            "--pair-id", "gate-pair", "--client-count", "2",
            "--context", "1k", "--output-tokens", "4",
            "--requests-per-client", "1"]
    out = tmp_path / "peer.json"
    with pytest.raises(SystemExit) as exc:
        main(args + ["--out", str(out)])
    assert "config gate" in str(exc.value)
    assert "--server-meta" in str(exc.value)
    assert not out.exists()
    meta1 = _write_json(tmp_path / "meta1.json", {"max_running": 1})
    with pytest.raises(SystemExit) as exc:
        main(args + ["--server-meta", str(meta1), "--out", str(out)])
    assert "config gate" in str(exc.value)
    assert "max_running=1" in str(exc.value)
    assert not out.exists()
    meta2 = _write_json(tmp_path / "meta2.json", {"max_running": 2})
    main(args + ["--server-meta", str(meta2), "--out", str(out)])
    doc = json.loads(out.read_text())
    assert doc["server_meta"]["status"] == "supplied"
    assert doc["server_adapter"]["max_running"] == 2
    # C1-only peer run without meta allowed with reason
    targets1 = _write_json(tmp_path / "targets1.json", [
        {"id": "only", "endpoint": base_a, "model": "mock",
         "gpu_uuids": ["GPU-A"], "slots": 1, "weight": 1.0},
    ])
    out2 = tmp_path / "peer1.json"
    main(["peer-run", "--targets", str(targets1), "--arm", "B_Test",
          "--pair-id", "gate-pair-c1", "--client-count", "1",
          "--context", "1k", "--output-tokens", "4",
          "--requests-per-client", "1", "--out", str(out2)])
    doc2 = json.loads(out2.read_text())
    sm = doc2["server_meta"]
    assert sm["status"] == "unknown" and sm["available"] is False
    assert "C1-only" in sm["reason"] and "--server-meta" in sm["reason"]
    assert "server_adapter" not in doc2


def test_smart_run_stages_gate_meta_and_c1_only_behavior(server, tmp_path):
    base = server(ttft_ms=1.0, itl_ms=1.0, tokens=128,
                  timings_tokens=True, prefix_cache=True)
    base_args = [
        "smart-run", "--endpoint", base, "--model", "mock",
        "--stages", "1k", "--categories", "prose",
        "--output-tokens", "16", "--profile", str(COMPACT_PROFILE),
        "--calibrate-only", "--checkpoint", str(tmp_path / "m.jsonl"),
        "--no-update-check",
    ]
    out = tmp_path / "smart.json"
    with pytest.raises(SystemExit) as exc:
        main(base_args + ["--replicates", "2", "--out", str(out)])
    assert "config gate" in str(exc.value)
    assert "--server-meta" in str(exc.value)
    assert not out.exists()
    meta1 = _write_json(tmp_path / "meta1.json", {"max_running": 1})
    with pytest.raises(SystemExit) as exc:
        main(base_args + ["--replicates", "2", "--server-meta", str(meta1),
                          "--out", str(out)])
    assert "config gate" in str(exc.value)
    assert "max_running=1" in str(exc.value)
    assert not out.exists()
    # valid meta with C1 replicates runs and persists meta
    main(base_args + ["--replicates", "1", "--server-meta", str(meta1),
                      "--out", str(out)])
    doc = json.loads(out.read_text())
    assert doc["server_meta"]["status"] == "supplied"
    assert doc["server_adapter"]["max_running"] == 1
    # C1-only without meta allowed with honest reason
    out2 = tmp_path / "smart_nometa.json"
    main(base_args + ["--replicates", "1", "--out", str(out2)])
    doc2 = json.loads(out2.read_text())
    sm = doc2["server_meta"]
    assert sm["status"] == "unknown" and sm["available"] is False
    assert "C1-only" in sm["reason"] and "--server-meta" in sm["reason"]
    assert "server_adapter" not in doc2


def test_oc_p05_invalid_max_running_fails_closed_on_all_c2_paths(server, tmp_path):
    """OC-P-05: max_running >= C gate on all run paths; invalid meta -> exit."""
    base = server(ttft_ms=1.0, itl_ms=1.0, tokens=4, timings_tokens=True)
    cfg_c2 = _write_json(tmp_path / "cfg_c2.json", CONCURRENCY_CFG)
    traj = _write_json(tmp_path / "traj_c2.json", {
        "profile": "mini", "cx": 2, "blocks": ["prose"],
        "block_increment_tokens": 24, "initial_context_tokens": 16,
        "hard_limit_tokens": 96, "reserve_output_tokens": 16,
        "reserve_summary_tokens": 12, "requested_trigger_tokens": 80,
        "compact_to_tokens": 16, "max_cycles_per_agent": 1,
        "max_running": 2, "seed": 7, "output_tokens": 4})
    targets2 = _write_json(tmp_path / "targets2.json", [
        {"id": "a", "endpoint": base, "model": "mock",
         "gpu_uuids": ["GPU-A"], "slots": 1, "weight": 1.0},
        {"id": "b", "endpoint": base, "model": "mock",
         "gpu_uuids": ["GPU-B"], "slots": 1, "weight": 1.0},
    ])
    paths = {
        "run": (["run", "--endpoint", base, "--model", "mock",
                 "--config", str(cfg_c2)], ["--no-html"]),
        "peer_run": (["peer-run", "--targets", str(targets2), "--arm", "B_Test",
                      "--pair-id", "gate-oc", "--client-count", "2",
                      "--context", "1k", "--output-tokens", "4",
                      "--requests-per-client", "1"], []),
        "smart_run_trajectory": (["smart-run", "--endpoint", base,
                                  "--model", "mock", "--trajectory", str(traj)],
                                 ["--no-html"]),
        "ab__abba": (["ab", "--endpoint-a", base, "--endpoint-b", base,
                      "--model", "mock", "--abba",
                      "--config", str(_write_json(tmp_path / "ab_cfg.json", {
                          "warmup": 0, "abba_repetitions": 1}))], []),
    }
    for label, (argv, extra) in paths.items():
        out = tmp_path / (label + ".json")
        # missing meta on C>1 paths fails closed; ab --abba is C1-only
        if label != "ab__abba":
            with pytest.raises(SystemExit) as exc:
                main(argv + extra + ["--out", str(out)])
            msg = str(exc.value)
            assert ("config gate" in msg or "fail-closed" in msg), (label, msg)
            assert not out.exists(), label
        # invalid / insufficient max_running values
        bad_values = (None, -1, 0) if label == "ab__abba" else (None, -1, True, 1)
        for bad in bad_values:
            meta = _write_json(tmp_path / "bad_meta.json", {"max_running": bad})
            with pytest.raises(SystemExit) as exc:
                main(argv + ["--server-meta", str(meta)] + extra
                     + ["--out", str(out)])
            assert "config gate" in str(exc.value), (label, bad, exc.value)
            assert not out.exists(), (label, bad)


def test_oc_p05_string_max_running_rejected(server, tmp_path):
    """OC-P-05 adversarial: string max_running='4' must fail closed."""
    base = server(ttft_ms=1.0, itl_ms=1.0, tokens=4, timings_tokens=True)
    cfg = _write_json(tmp_path / "cfg_c2.json", CONCURRENCY_CFG)
    meta = _write_json(tmp_path / "str_meta.json", {"max_running": "4"})
    out = tmp_path / "should_not_exist.json"
    with pytest.raises(SystemExit) as exc:
        main(["run", "--endpoint", base, "--model", "mock", "--config", str(cfg),
              "--server-meta", str(meta), "--out", str(out), "--no-html"])
    assert "config gate" in str(exc.value)
    assert not out.exists()

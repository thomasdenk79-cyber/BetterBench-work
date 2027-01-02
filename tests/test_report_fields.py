"""Report fields: E2E/FT2T, provider/model, version, PC info, params, swap."""
from __future__ import annotations

from betterbench import b4_report


def _doc():
    return {
        "schema": "results/3",
        "betterbench_version": "26.12.3.0",
        "env": {
            "model": "m-test", "endpoint": "http://127.0.0.1:8080/v1",
            "provider": "local-test", "timestamp": "2027-01-02T05:00:00+0100",
            "notes": {},
        },
        "machine": {
            "machine": {
                "source": "client_local",
                "cpu": {"model": "TestCPU", "logical_cpus": 16},
                "gpu": {"gpus": [{"name": "TestGPU"}]},
            },
            "server": {"fields": {}, "values": {}},
            "tools": {"betterbench": {"version": "26.12.3.0",
                                      "revision": "abc123"}},
        },
        "system": {
            "enabled": True,
            "per_phase": {
                "run": {
                    "load1": {"mean": 1.5},
                    "cpu_pct": {"mean": 12.0},
                    "swap_used_gib": {"mean": 0.5},
                    "mem_free_gib": {"mean": 10.0},
                }
            },
            "gpus": {
                "0": {"name": "TestGPU", "power_limit_w": {"mean": 130.0}},
            },
        },
        "server_adapter": {
            "max_running": 4, "max_queue": 2, "kv": "int8",
            "engine_flags": "--model x --pool-workers 8 --kv int8",
            "kv_cache_caps": '{"max_context":"1048576"}',
            "spec_flags": "--spec 8", "ple_io": "ram",
        },
        "telemetry": {"samples": [{"requests_swapped": 2}]},
        "concurrency": [{
            "level": 1, "requests": 2, "ok": 2, "wall_s": 1.0,
            "aggregate_tps": 10.0, "end_to_end_tps": 10.0,
            "aggregate_decode_tps": 9.0,
            "ttft_ms": [50.0, 60.0], "decode_tps": [10.0, 10.0],
            "wall_ms": [100.0, 200.0],
            "decode_wall_ms": [80.0, 160.0],
        }],
        "single_stream": {"prose": [{
            "ok": True, "category": "prose", "ttft_ms": 50.0,
            "decode_tps": 10.0, "decode_wall_ms": 100.0,
            "wall_ms": 150.0, "completion_tokens": 10,
            "update_gaps_ms": [10.0], "n_chunks": 10,
        }]},
    }


def test_b4_report_has_requested_metrics_and_pc_engine_fields():
    model = b4_report.build_run_b4(_doc())
    ov = model["overview"]
    assert ov["provider"] == "local-test"
    assert ov["betterbench_version"] == "26.12.3.0"
    pc = ov["client_pc"]
    assert pc["cpu_model"] == "TestCPU"
    assert pc["cpu_load_mean_1m"] == 1.5
    assert pc["swap_used_gib_mean"] == 0.5
    assert pc["gpus"][0]["power_limit_w"] == 130.0
    ep = ov["engine_params"]
    assert ep["pool_workers"] == "8"
    assert ep["max_running"] == 4
    lat = ov["latency"]
    assert lat["concurrency"]["1"]["e2e"]["p50_ms"] == 150.0
    assert lat["concurrency"]["1"]["ft2t"]["p50_ms"] == 120.0
    assert lat["single_stream"]["prose"]["e2e"]["p50_ms"] == 150.0
    assert lat["single_stream"]["prose"]["ft2t"]["p50_ms"] == 100.0
    assert ov["swapping"]["client_swap_used_gib_mean"] == 0.5
    assert ov["swapping"]["server_requests_swapped"] == 2

    md = b4_report.render_run_overview_md(model)
    html = b4_report.render_run_overview_html(model)
    for text in (md, html):
        for needle in ("E2E und FT2T", "Provider", "local-test",
                       "BetterBench-Version", "26.12.3.0",
                       "TestCPU", "Wattlimit 130 W", "Worker Pools",
                       "pool_workers=8", "Swapping", "swap mean=0.50 GiB"):
            assert needle in text, needle
        assert "150.0" in text and "120.0" in text


def test_latency_honest_reason_for_old_concurrency_without_per_request_lists():
    doc = _doc()
    doc["concurrency"][0].pop("wall_ms")
    doc["concurrency"][0].pop("decode_wall_ms")
    model = b4_report.build_run_b4(doc)
    entry = model["overview"]["latency"]["concurrency"]["1"]
    assert entry["e2e"]["p50_ms"] is None
    assert entry["ft2t"]["p50_ms"] is None
    assert "not recorded" in entry["reason"]
    md = b4_report.render_run_overview_md(model)
    assert "not recorded" in md


def test_server_pc_and_swap_delta_and_gpu_fallback_without_machine():
    doc = {
        "schema": "smart-run/1",
        "run": {"model": "m", "endpoint": "http://x/v1", "provider": "local-ada"},
        "server_adapter": {
            "host": "p16-host", "cpu_model": "ServerCPU",
            "cpu": {"logical_cpus": 16,
                    "loadavg": {"loadavg_1m": 3.58, "loadavg_5m": 2.2}},
            "gpu0": "ServerGPU0", "gpu1": "ServerGPU1",
            "gpu_power_limit_w": [450.0, None],
            "gpu_power_draw_w": [62.4, 7.5],
            "gpu_vram_used_mib": [1000.0, 2000.0],
            "gpu_vram_total_mib": [4000.0, 8000.0],
            "ram_total_gib": 128.0,
            "engine_flags": "--pool-workers 8 --max-running 1",
            "max_running": 1,
        },
        "system": {
            "enabled": True,
            "fields": {"load1": {"mean": 2.0, "min": 1.0, "max": 3.0},
                       "swap_used_gib": {"mean": 20.5, "min": 20.0,
                                         "max": 21.0}},
            "gpus": {"0:GPU-x": {
                "name": "ClientGPU", "power_limit_w": {"mean": None},
                "power_w": {"mean": 55.0}}},
        },
    }
    model = b4_report.build_run_b4(doc)
    ov = model["overview"]
    assert ov["provider"] == "local-ada"
    assert ov["client_pc"]["swap_used_gib_delta"] == 1.0
    assert ov["client_pc"]["gpus"][0]["name"] == "ClientGPU"
    spc = ov["server_pc"]
    assert spc["available"] and spc["host"] == "p16-host"
    assert spc["cpu_model"] == "ServerCPU"
    assert spc["loadavg"]["loadavg_1m"] == 3.58
    assert spc["gpus"][0]["power_limit_w"] == 450.0
    assert spc["gpus"][1]["power_limit_w"] is None
    md = b4_report.render_run_overview_md(model)
    html = b4_report.render_run_overview_html(model)
    for text in (md, html):
        for needle in ("Server-PC: Host / CPU", "p16-host", "ServerCPU",
                       "ServerGPU0 / Wattlimit 450 W",
                       "ServerGPU1 / Wattlimit not supplied",
                       "ClientGPU", "delta 1.00 GiB",
                       "active growth during run"):
            assert needle in text, needle


def test_trajectory_e2e_ft2t_and_provenance_version():
    doc = {
        "schema": "smart-run/1",
        "run": {"model": "m", "endpoint": "http://x/v1"},
        "measurements": [
            {"category": "prose", "kind": "productive", "status": "ok",
             "wall_ms": 100.0, "decode_wall_ms": 80.0},
            {"category": "prose", "kind": "productive", "status": "ok",
             "wall_ms": 200.0, "decode_wall_ms": 160.0},
            {"category": "struct", "kind": "productive", "status": "ok",
             "wall_ms": 300.0, "decode_wall_ms": 240.0},
            {"category": "compaction", "kind": "compaction", "status": "ok",
             "wall_ms": 9000.0, "decode_wall_ms": 8800.0},
            {"category": "conv", "kind": "productive", "status": "error",
             "wall_ms": 50.0, "decode_wall_ms": None},
        ],
    }
    prov = {"betterbench_version": "26.12.3.0", "git_commit": "abc123"}
    model = b4_report.build_run_b4(doc, provenance=prov)
    ov = model["overview"]
    assert ov["betterbench_version"] == "26.12.3.0"
    assert ov["betterbench_revision"] == "abc123"
    traj = ov["latency"]["trajectory"]
    assert "compaction" not in traj and "conv" not in traj
    assert traj["all"]["n"] == 3
    assert traj["all"]["e2e"]["p50_ms"] == 200.0
    assert traj["all"]["ft2t"]["p50_ms"] == 160.0
    assert traj["prose"]["n"] == 2
    md = b4_report.render_run_overview_md(model)
    html = b4_report.render_run_overview_html(model)
    for text in (md, html):
        for needle in ("trajectory", "all (productive)", "struct", "prose",
                       "200.0", "160.0", "26.12.3.0", "abc123"):
            assert needle in text, needle
        assert "9000.0" not in text  # compaction excluded from traffic latency


def test_owner_required_report_fields_standard_multicategory():
    """raw/conv/struct/prose + prefill + E2E/FT2T + provider/version/PC/engine/swap."""
    from betterbench.report import render_markdown as render_full_markdown
    cats = ("raw", "conv", "struct", "prose")
    doc = {
        "schema": 3,
        "betterbench_version": "26.12.3.0",
        "env": {
            "model": "m1", "endpoint": "http://x/v1", "provider": "prov1",
            "revision": "rev1", "timestamp": "2027-01-02T05:00:00+0100",
            "notes": {}, "corpus_hash": "a" * 64,
        },
        "config": {
            "unique_nonce": True, "runs_per_category": 1,
            "weights": {c: 1 for c in cats}, "report_detail": "full",
            "run_single_stream": True, "run_concurrency": True,
            "run_prefill": True, "concurrency_levels": [1],
            "prefill_depths": [2048], "prefill_runs": 1,
            "prefill_warmup": 2,
        },
        "single_stream": {
            c: [{
                "ok": True, "category": c, "ttft_ms": 10.0,
                "decode_tps": 100.0, "decode_wall_ms": 100.0,
                "wall_ms": 120.0, "completion_tokens": 10,
                "update_gaps_ms": [10.0] * 9, "n_chunks": 10,
                "prompt_tokens": 10, "pp_tps": 1000.0,
            }] for c in cats
        },
        "concurrency": [{
            "level": 1, "requests": 1, "ok": 1, "wall_s": 0.2,
            "aggregate_tps": 100.0, "end_to_end_tps": 100.0,
            "aggregate_decode_tps": 100.0, "ttft_ms": [10.0],
            "decode_tps": [100.0], "wall_ms": [120.0],
            "decode_wall_ms": [100.0], "tokens_per_update": [1.0],
        }],
        "prefill": [{
            "target_depth": 2048, "prompt_tokens": [2048.0],
            "ttft_ms": [20.0], "pp_tps": [100000.0],
        }],
        "system": {
            "enabled": True,
            "fields": {"load1": {"mean": 1.0, "min": 0.5, "max": 1.5},
                       "swap_used_gib": {"mean": 0.0, "min": 0.0,
                                         "max": 0.0}},
            "gpus": {},
        },
        "machine": {
            "machine": {
                "cpu": {"model": "TestCPU", "logical_cpus": 16},
                "gpu": {"gpus": [{"name": "TestGPU"}]},
            },
            "server": {"fields": {}, "values": {}},
            "tools": {"betterbench": {"version": "26.12.3.0",
                                      "revision": "rev1"}},
        },
        "server_adapter": {
            "engine_flags": "--pool-workers 8", "max_running": 1,
            "max_queue": 2, "kv": "int8", "spec_flags": "--spec 8",
            "host": "p16", "cpu_model": "ServerCPU",
            "gpu0": "ServerGPU", "gpu_power_limit_w": [450.0],
        },
    }
    full_md = render_full_markdown(doc, detail="full")
    for label in ("E2E p50 (ms)", "FT2T p50 (ms)"):
        assert label in full_md
    for cat in cats:
        assert f"| {cat} |" in full_md
    assert "Prompt processing (prefill) sweep" in full_md
    assert "100,000.0" in full_md

    model = b4_report.build_run_b4(doc)
    md = b4_report.render_run_overview_md(model)
    for needle in ("Provider | prov1", "Modellname | m1",
                   "BetterBench-Version | 26.12.3.0 @ rev1",
                   "Server-PC: Host / CPU", "ServerCPU",
                   "Wattlimit 450 W", "TestCPU", "TestGPU",
                   "Avg Load 1m", "Swap belegt", "Swapping",
                   "pool_workers=8", "E2E und FT2T"):
        assert needle in md, needle
    # Every required category appears in the B4 trajectory/category view when
    # present as measurements; here single-stream detail carries the rows.
    for cat in cats:
        assert f"| {cat} |" in full_md


def test_run_provider_flag_is_recorded_and_rendered(server, tmp_path):
    import json
    from pathlib import Path
    from betterbench.cli import main
    root = Path(__file__).resolve().parents[1]
    out = tmp_path / "results.json"
    main([
        "run", "--endpoint", server(), "--model", "mock", "--decode",
        "--corpus", str(root / "config/basalt-bench-corpus"),
        "--config", str(root / "config/bb-basalt-bench-parity.json"),
        "--passes", "1", "--warmup", "0", "--provider", "prov-test",
        "--out", str(out), "--no-html",
    ])
    results = json.loads(out.read_text())
    assert results["env"]["provider"] == "prov-test"
    model = b4_report.build_run_b4(results)
    md = b4_report.render_run_overview_md(model)
    html = b4_report.render_run_overview_html(model)
    for text in (md, html):
        assert "prov-test" in text
        assert "Client-PC: CPU" in text
        assert "Swapping" in text

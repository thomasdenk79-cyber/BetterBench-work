"""Stufe A + Owner-Korrektur: p95/TPOT, ms/window, Skalierung, Profile,
ABBA, Detail-Stufen, System-Sampler, Engine-Log-Parser, Cold/Warm."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from betterbench.compat import build_compat
from betterbench.config import Config
from betterbench.corpus import load_corpus, order_corpus
from betterbench.engine_metrics import parse_engine_log
from betterbench.html_report import render_html
from betterbench.metrics import summarize, tpot_ms
from betterbench.report import (client_window_stats, concurrency_rows,
                                render_ab_markdown, render_markdown,
                                single_rows)
from betterbench.runner import ABBA_ORDER, summarize_abba_blocks
from betterbench.sysmetrics import (parse_arcstats, parse_diskstats,
                                    parse_loadavg, parse_meminfo,
                                    parse_cpu_stat, summarise)

ROOT = Path(__file__).resolve().parents[1]


def test_p95_and_tpot():
    d = summarize([10.0, 20.0, 30.0, 40.0, 100.0])
    assert d.p95 == pytest.approx(88.0)
    assert tpot_ms(50.0) == pytest.approx(20.0)
    assert tpot_ms(0) is None


def _rec(ttft, tps, wall, gaps, tokens=11, chunks=None):
    return {"ok": True, "ttft_ms": ttft, "decode_tps": tps,
            "decode_wall_ms": wall, "update_gaps_ms": gaps,
            "completion_tokens": tokens, "n_chunks": chunks or len(gaps) + 1}


def test_single_row_p95_tpot_window_error():
    results = {"single_stream": {"prose": [
        _rec(10.0, 100.0, 100.0, [10.0] * 10),
        _rec(20.0, 50.0, 200.0, [20.0] * 10),
        {"ok": False, "error": "boom"},
    ]}}
    row = single_rows(results)[0]
    assert row["ttft_p95"] == pytest.approx(19.5)
    assert row["tpot_p50_ms"] == pytest.approx(15.0)
    assert row["error_rate"] == pytest.approx(1 / 3)
    assert row["ms_per_window"] == pytest.approx(15.0)
    assert row["passes_per_s"] == pytest.approx(1000 / 15.0)
    assert row["window_basis"] == "client_stream_delivery"


def test_client_window_stats_missing_without_deliveries():
    assert client_window_stats([{"ok": True, "completion_tokens": 5}])[
        "ms_per_window"] is None


def test_concurrency_scaling_and_p95():
    results = {"concurrency": [
        {"level": 1, "ok": 10, "requests": 10, "aggregate_tps": 100.0,
         "ttft_ms": [10.0] * 10, "decode_tps": [100.0] * 10},
        {"level": 4, "ok": 9, "requests": 10, "aggregate_tps": 320.0,
         "ttft_ms": [20.0] * 10, "decode_tps": [80.0] * 10},
    ]}
    rows = concurrency_rows(results)
    assert rows[1]["scaling_efficiency"] == pytest.approx(3.2)
    assert rows[1]["per_request_retention"] == pytest.approx(0.8)
    assert rows[1]["error_rate"] == pytest.approx(0.1)
    assert rows[1]["ttft_p95"] == pytest.approx(20.0)
    assert rows[1]["tpot_p50_ms"] == pytest.approx(12.5)
    assert rows[1]["ms_per_window"] is None


def test_compat_client_window_and_missing_engine_fields():
    results = {"betterbench_version": "t", "env": {"revision": "abc"},
               "single_stream": {"prose": [
                   {"ok": True, "completion_tokens": 11,
                    "decode_wall_ms": 100.0, "update_gaps_ms": [10.0] * 10,
                    "n_chunks": 11, "ttft_ms": 10.0}]}}
    compat = build_compat(results)
    row = compat["results"][0]
    assert row["ms_per_window"] == pytest.approx(10.0)
    assert row["passes_per_s"] == pytest.approx(100.0)
    assert compat["engine_ms_per_window"] is None
    assert compat["server_gpu"] is None


def test_standard_profiles():
    std = Config.load(ROOT / "config/standard.json")
    assert std.concurrency_levels == [1, 2, 4]
    assert std.auto_concurrency_scale and std.concurrency_scale_levels == [8, 12]
    assert std.concurrency_scale_min_efficiency == 0.8
    assert std.prefill_depths == [2000, 8000, 16000, 32000, 64000]
    assert std.report_detail == "full" and std.system_sampling
    raw = Config.load(ROOT / "config/standard-raw.json")
    assert raw.weights == {"raw": 1} and raw.run_concurrency is False
    all_cfg = Config.load(ROOT / "config/standard-all.json")
    corpus = load_corpus(ROOT / "config/standard-corpus")
    assert list(order_corpus(corpus, all_cfg.category_order)) == [
        "raw", "conv", "struct", "prose"]
    assert corpus["raw"][0].id == "raw-long-neutral-v1"
    assert Config().concurrency_levels == [1, 2, 4, 8]  # default unchanged
    assert Config().auto_concurrency_scale is False


def test_abba_order_and_summary():
    assert ABBA_ORDER == (("A1", "a"), ("B1", "b"), ("B2", "b"), ("A2", "a"))
    blocks = [
        {"label": "A1", "decode_tps": [100.0]}, {"label": "B1", "decode_tps": [90.0]},
        {"label": "B2", "decode_tps": [92.0]}, {"label": "A2", "decode_tps": [102.0]},
    ]
    s = summarize_abba_blocks(blocks)
    assert s["a_med"] == pytest.approx(101.0)
    assert s["pct_diff"] == pytest.approx((91 / 101 - 1) * 100)
    assert s["drift_a_pct"] == pytest.approx(2.0)
    md = render_ab_markdown({"mode": "abba", "order": ["A1", "B1", "B2", "A2"],
                             "endpoint_a": "a", "endpoint_b": "b", "model": "m",
                             "env": {}, "blocks": [
                                 {"label": "A1", "side": "a", "runs_ok": 1,
                                  "runs_failed": 0, "decode_tps_med": 100.0}],
                             "summary": s})
    assert "ABBA A/B" in md and "A1" in md and "not delivered" in md


def _minimal_results():
    return {"schema": 3, "corpus_version": "1.0", "env": {}, "config": {},
            "single_stream": {"prose": [_rec(10.0, 100.0, 100.0, [10.0] * 10)]},
            "concurrency": [{"level": 1, "ok": 1, "requests": 1,
                             "aggregate_tps": 100.0, "ttft_ms": [10.0],
                             "decode_tps": [100.0]}],
            "prefill": [{"target_depth": 1024, "prompt_tokens": [1023.0],
                         "ttft_ms": [9.0], "pp_tps": [113.0]}]}


def test_detail_compact_hides_prefill_full_shows_machine_engine():
    from betterbench.hardening import analyze_cold_warm
    res = _minimal_results()
    res["cold_warm"] = analyze_cold_warm(res)
    compact = render_markdown(res, detail="compact")
    assert "Prompt processing" not in compact
    assert "## 4. Core table" in compact and "## 1." not in compact
    full = render_markdown(res, detail="full")
    assert "## 1. Setup / machine block" in full
    assert "## 2. System state" in full
    assert "not supplied" in full
    html = render_html(res, detail="full")
    assert "Engine fields" in html and "not supplied" in html
    md = render_markdown(res)
    assert "ms/window (client)" in md and "TTFT p95" in md


def test_sysmetrics_parsers():
    assert parse_loadavg("1.5 2.5 3.5 1/2")["loadavg_1m"] == 1.5
    mem = parse_meminfo("MemTotal: 1000 kB\nMemAvailable: 400 kB\n"
                        "MemFree: 100 kB\nSwapTotal: 200 kB\nSwapFree: 50 kB\n")
    assert mem["mem_used_bytes"] == 600 * 1024
    assert mem["swap_used_bytes"] == 150 * 1024
    cpu = parse_cpu_stat("cpu  100 0 100 800 0 0 0\n")
    assert cpu == {"idle": 800, "total": 1000}
    io = parse_diskstats("   8 0 sda 0 0 100 0 0 0 200 0\n"
                         "  7 0 loop0 0 0 999 0 0 0 999 0\n")
    assert io == {"io_read_bytes": 100 * 512, "io_write_bytes": 200 * 512}
    arc = parse_arcstats("size 12345\nhits 10\nmisses 2\n")
    assert arc["arc_size_bytes"] == 12345
    summary = summarise([{"ts": 0.0, "loadavg_1m": 1.0, "cpu": {"idle": 800, "total": 1000},
                          "io_read_bytes": 0, "io_write_bytes": 0, "arc_present": True},
                         {"ts": 1.0, "loadavg_1m": 2.0, "cpu": {"idle": 1600, "total": 2000},
                          "io_read_bytes": 1048576, "io_write_bytes": 524288,
                          "arc_present": True}])
    assert summary["cpu_pct_mean"] == pytest.approx(20.0)
    assert summary["io_read_mbps_mean"] == pytest.approx(1048576 / 1e6)
    assert summary["gpu"]["status"] == "n/a (client≠server)"


def test_engine_log_parser_missing_and_present():
    missing = parse_engine_log("no metrics here")
    assert missing["expert_vram_hit_rate"] is None
    assert missing["status"] == "nicht geliefert"
    got = parse_engine_log("expert_vram_hit_rate = 83%\nple_rowcache_fill = 0.42\n"
                           "ple_rowcache_hit = 10\nple_rowcache_miss = 2\n")
    assert got["expert_vram_hit_rate"] == pytest.approx(0.83)
    assert got["ple_rowcache"]["fill"] == pytest.approx(0.42)
    assert got["ple_rowcache"]["hit"] == 10.0


def test_run_records_cold_and_machine_with_mock(server, tmp_path):
    from betterbench.cli import main
    out = tmp_path / "results.json"
    main(["run", "--endpoint", server(), "--model", "mock", "--decode",
          "--passes", "1", "--warmup", "2", "--out", str(out), "--no-html"])
    results = json.loads(out.read_text())
    assert results["cold_warm"]["cold_contaminated"] is False
    assert results["cold_warm"]["warm_verification"]["status"] == (
        "client_preconditions_only")
    assert results["cold"]["single_stream"]
    assert (results["machine"]["tools"]["betterbench"]["version"])
    assert "expert_vram_hit_pct" in results["engine_fields"]["missing"]


def test_auto_scale_escalates_when_mock_scales(server):
    import asyncio
    from betterbench.config import Config
    from betterbench.corpus import load_corpus
    from betterbench.runner import concurrency_sweep
    cfg = Config(concurrency_levels=[1, 2, 4], concurrency_requests=2,
                 auto_concurrency_scale=True,
                 concurrency_scale_levels=[8, 12],
                 concurrency_scale_min_efficiency=0.8)
    rows = asyncio.run(concurrency_sweep(server(), "mock",
                                         load_corpus(ROOT / "corpus/v1"),
                                         cfg, log=lambda *a: None))
    assert rows[0]["level"] == 1
    assert len(rows) >= 4  # at least the C8 gate level was attempted
    assert rows[-1]["level"] in (8, 12)


def test_abba_run_with_mock(server, tmp_path):
    from betterbench.cli import main
    out = tmp_path / "ab.json"
    main(["ab", "--endpoint-a", server(), "--endpoint-b", server(),
          "--model", "mock", "--abba", "--out", str(out)])
    ab = json.loads(out.read_text())
    assert ab["mode"] == "abba"
    assert ab["order"] == ["A1", "B1", "B2", "A2"]
    assert len(ab["blocks"]) == 4

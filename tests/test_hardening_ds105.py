"""Hardening: machine block, sampler, engine fields, cold/warm, detail grades."""
from __future__ import annotations

import json
import time

import pytest

from betterbench.engine_fields import (MISSING, extract_engine_fields,
                                       summarize_engine_fields)
from betterbench.hardening import (analyze_cold_warm, build_cold_block,
                                   normalize_detail)
from betterbench.machine import collect_machine
from betterbench.report import render_markdown, resolve_detail
from betterbench.sysmetrics import (SystemSampler, parse_diskstats, snapshot,
                                    summarise)


def test_machine_block_separates_client_local_and_server_adapter():
    block = collect_machine(
        notes={"server_host": "P16", "server_gpu0": "RTX PRO 6000"},
        server_meta={"power_limit": "GPU0 600 W, GPU1 115 W"})
    local = block["machine"]
    assert local["source"] == "client_local"
    assert local["uname"]["release"] == local["kernel"]
    assert local["cpu"]["logical_cpus"] >= 1
    assert "ram" in local and "vfio" in local
    srv = block["server"]
    assert srv["source"] == "server_adapter"
    assert srv["values"]["host"] == "P16"
    assert srv["values"]["gpu0"] == "RTX PRO 6000"
    assert srv["values"]["power_limit"] == "GPU0 600 W, GPU1 115 W"
    # Not supplied by either adapter source stays the literal placeholder.
    assert srv["values"]["pool_params"] == MISSING
    assert "pool_params" in srv["missing_fields"]
    assert "host" in srv["supplied_fields"]


def test_sampler_collects_phases_overhead_and_missing_fields():
    s = SystemSampler(interval=0.1)
    s.start()
    s.set_phase("single_stream")
    time.sleep(0.25)
    s.set_phase("prefill")
    time.sleep(0.15)
    summary = s.stop()
    assert summary["enabled"] is True
    assert summary["samples"] >= 2
    assert "single_stream" in summary["per_phase"]
    for key in ("load1", "cpu_pct", "mem_free_gib", "swap_used_gib",
                "zram_compr_gib", "io_read_mb_s", "io_write_mb_s"):
        assert key in summary["fields"]
    assert summary["overhead"]["limits"]["poll_ms_max"] == 100.0
    assert "pcie_tx_rx" in summary["missing"]
    assert isinstance(summary["warnings"], list)
    # Unified sysmetrics legacy keys remain available for Stufe A consumers.
    assert "cpu_pct_mean" in summary and "io_read_mbps_mean" in summary
    assert summary["fields"]["io_read_mb_s"]["n"] >= 1
    assert summary["fields"]["io_write_mb_s"]["n"] >= 1
    assert summary["io_read_mbps_mean"] is not None


def test_io_mb_s_from_synthetic_diskstats_delta():
    a = parse_diskstats("   8 0 sda 0 0 100 0 0 0 200 0\n"
                        "   7 0 loop0 0 0 999 0 0 0 999 0\n")
    b = parse_diskstats("   8 0 sda 0 0 600 0 0 0 400 0\n")
    assert a == {"io_read_bytes": 100 * 512, "io_write_bytes": 200 * 512}
    assert b == {"io_read_bytes": 600 * 512, "io_write_bytes": 400 * 512}
    summary = summarise([{"ts": 10.0, **a}, {"ts": 12.0, **b}])
    exp_r = (600 - 100) * 512 / 2.0 / 1e6
    exp_w = (400 - 200) * 512 / 2.0 / 1e6
    assert summary["io_read_mbps_mean"] == pytest.approx(exp_r)
    assert summary["io_write_mbps_mean"] == pytest.approx(exp_w)
    assert summary["io_read_mbps_mean"] is not None
    assert summary["io_write_mbps_mean"] > 0
    assert summary["fields"]["io_read_mb_s"]["mean"] == pytest.approx(exp_r)
    assert summary["fields"]["io_write_mb_s"]["mean"] == pytest.approx(exp_w)
    assert summary["fields"]["io_read_mb_s"]["n"] == 1


def test_snapshot_window_ts_drives_io_delta(tmp_path):
    proc = tmp_path / "proc"
    proc.mkdir()
    (proc / "loadavg").write_text("1.0 2.0 3.0 1/2 3\n")
    (proc / "stat").write_text("cpu  100 0 100 800 0 0 0\n")
    (proc / "meminfo").write_text(
        "MemTotal: 1000 kB\nMemAvailable: 400 kB\nSwapTotal: 200 kB\n"
        "SwapFree: 50 kB\n")
    (proc / "diskstats").write_text("   8 0 sda 0 0 100 0 0 0 200 0\n")
    s1 = snapshot(proc, sample_gpu=False, sample_zram=False)
    assert isinstance(s1.get("ts"), float)
    assert s1["io_read_bytes"] == 100 * 512
    (proc / "diskstats").write_text("   8 0 sda 0 0 600 0 0 0 400 0\n")
    s2 = snapshot(proc, sample_gpu=False, sample_zram=False)
    s2["ts"] = s1["ts"] + 2.0          # deterministic 2 s window
    summary = summarise([s1, s2])
    assert summary["io_read_mbps_mean"] == pytest.approx(500 * 512 / 2.0 / 1e6)
    assert summary["io_write_mbps_mean"] == pytest.approx(200 * 512 / 2.0 / 1e6)


def test_sampler_disabled_summary_is_explicit():
    summary = SystemSampler(enabled=False).summary()
    assert summary["enabled"] is False
    assert summary["samples"] == 0


def test_engine_fields_parse_aliases_and_reject_invalid():
    obj = {"timings": {"expert-vram-hit-pct": 96.7},
           "usage": {"ple_rc_hit_pct": 71.0, "ple_rc_fill_pct": 100},
           "ple_rc_fill_pct": 150}
    parsed = extract_engine_fields(obj)
    assert parsed["expert_vram_hit_pct"]["value"] == 96.7
    assert parsed["ple_rc_hit_pct"]["value"] == 71.0
    # Out-of-range top-level value is rejected; valid nested one wins.
    assert parsed["ple_rc_fill_pct"]["value"] == 100.0
    assert extract_engine_fields({"nothing": 1}) is None


def test_engine_fields_summary_marks_missing_never_zero():
    res = {"single_stream": {"prose": [
        {"engine": {"expert_vram_hit_pct": {"value": 90.0,
                                             "source": "server_response"}}}
    ]}}
    s = summarize_engine_fields(res)
    assert s["fields"]["expert_vram_hit_pct"]["mean"] == 90.0
    assert s["fields"]["ple_rc_hit_pct"]["status"] == MISSING
    assert s["fields"]["ple_rc_hit_pct"]["mean"] is None
    assert "ple_rc_hit_pct" in s["missing"]
    # Adapter entries with explicit n keep the sample count.
    res2 = {"server_adapter": {"engine_fields": {
        "ple_rc_hit_pct": {"value": 80.0, "n": 4, "phase": "prefill",
                           "source": "engine_log"}}}}
    s2 = summarize_engine_fields(res2)
    assert s2["phases"]["prefill"]["ple_rc_hit_pct"]["n"] == 4
    assert s2["phases"]["prefill"]["ple_rc_hit_pct"]["sources"] == ["engine_log"]


def _clean_cw_input():
    return {
        "config": {"warmup": 2, "prefill_warmup": 2, "unique_nonce": True,
                   "prefill_cacheable": False},
        "single_stream": {"prose": [{"ok": True, "cached_tokens": 0}]},
        "prefill": [{"target_depth": 8000, "skipped": False,
                     "cached_tokens": [0], "cold_first": {
                         "prompt_tokens": 8000, "ttft_ms": 2000.0,
                         "pp_tps": 4000.0, "cached_share": 0.0}}],
    }


def test_cold_contaminated_cache_hit_trigger():
    res = _clean_cw_input()
    res["single_stream"]["prose"].append({"ok": True, "cached_tokens": 12})
    cw = analyze_cold_warm(res)
    assert cw["cold_contaminated"] is True
    assert any("prefix cache" in r for r in cw["contaminated_reasons"])
    assert cw["warm_verification"]["status"] == "client_preconditions_only"


def test_cold_contaminated_warmup_trigger():
    res = _clean_cw_input()
    res["config"]["warmup"] = 1
    cw = analyze_cold_warm(res)
    assert cw["cold_contaminated"] is True
    assert any("warmup" in r for r in cw["contaminated_reasons"])


def test_cold_contaminated_warm_verified_false_trigger():
    res = _clean_cw_input()
    res["server_adapter"] = {"warm_verified": False}
    cw = analyze_cold_warm(res)
    assert cw["cold_contaminated"] is True
    assert cw["warm_verification"]["status"] == "server_reports_cold"
    assert any("warm_verified=false" in r for r in cw["contaminated_reasons"])


def test_cold_warm_clean_has_no_flag():
    res = _clean_cw_input()
    res["server_adapter"] = {"warm_verified": True, "arc_state": "warm"}
    cw = analyze_cold_warm(res)
    assert cw["cold_contaminated"] is False
    assert cw["contaminated_reasons"] == []
    assert cw["warm_verification"]["status"] == "server_verified"
    # Conditions met without server adapter: unverified status, still clean.
    cw2 = analyze_cold_warm(_clean_cw_input())
    assert cw2["cold_contaminated"] is False
    assert cw2["warm_verification"]["status"] == "client_preconditions_only"
    cold = build_cold_block(res)
    assert cold["load_s"] == MISSING
    assert cold["first_prefill"][0]["pp_tps"] == 4000.0


def _fresh_results():
    return {
        "schema": 3,
        "betterbench_version": "26.12.3.0",
        "corpus_version": "1.0",
        "env": {"timestamp": "2026-12-30T14:30:00Z", "model": "m",
                "endpoint": "http://x/v1", "host": "hp", "revision": "abc",
                "corpus_hash": "a" * 64,
                "notes": {"server_host": "P16"}},
        "config": {"warmup": 2, "prefill_warmup": 2, "unique_nonce": True,
                   "prefill_cacheable": False, "runs_per_category": 5,
                   "greedy": True, "weights": {"prose": 1.0}},
        "single_stream": {"prose": [
            {"ok": True, "category": "prose", "ttft_ms": 100.0,
             "decode_tps": 200.0, "decode_wall_ms": 2000.0,
             "completion_tokens": 400, "n_chunks": 400,
             "update_gaps_ms": [5.0] * 399, "decode_tps": 200.0,
             "engine": {"expert_vram_hit_pct": {"value": 96.7,
                                                "source": "server_response"}}}
            for _ in range(5)]},
        "prefill": [{"target_depth": 8000, "skipped": False,
                     "prompt_tokens": [8000.0, 8000.0],
                     "ttft_ms": [40.0, 41.0], "pp_tps": [200.0, 195.0],
                     "cached_share": [0.0, 0.0], "cached_tokens": [0, 0],
                     "cold_first": {"prompt_tokens": 8000, "ttft_ms": 80.0,
                                    "pp_tps": 100.0, "cached_share": 0.0}}],
        "machine": collect_machine({"server_host": "P16"},
                                   {"gpu0": "RTX PRO 6000"}),
        "system": {"enabled": True, "samples": 2, "interval_s": 1.0,
                   "duration_s": 10.0,
                   "per_phase": {"single_stream": {
                       "samples": 2,
                       "mem_free_gib": {"mean": 60.0},
                       "swap_used_gib": {"mean": 0.0},
                       "zram_compr_gib": {"mean": 5.8},
                       "arc_gib": {"mean": 39.0},
                       "load1": {"mean": 8.2},
                       "cpu_pct": {"mean": 34.0},
                       "io_read_mb_s": {"mean": 412.0},
                       "io_write_mb_s": {"mean": 12.0}}},
                   "gpus": {"0:u": {"name": "GPU0", "pci_bus_id": "0000:01",
                                     "pcie_gen": {"mean": 4},
                                     "pcie_width": {"mean": 16}}},
                   "missing": {"pcie_tx_rx": "no counters"},
                   "overhead": {"polls": 2, "poll_ms_mean": 10.0,
                                "poll_ms_max": 20.0,
                                "sampler_cpu_fraction": 0.001},
                   "warnings": []},
        "engine_fields": summarize_engine_fields({
            "single_stream": {"prose": [
                {"engine": {"expert_vram_hit_pct": {
                    "value": 96.7, "source": "server_response"}}}]},
        }),
        "cold_warm": {},
    }


def test_report_detail_grades_full_standard_compact():
    res = _fresh_results()
    res["cold_warm"] = analyze_cold_warm(res)
    full = render_markdown(res)
    for heading in ("## 1. Setup", "## 2. System state", "## 3. Structure",
                    "## 4. Core table", "## 5. Engine", "## 6. Honesty"):
        assert heading in full
    assert "not supplied" in full          # missing adapter fields explicit
    assert "96.7%" in full                 # parsed engine field rendered
    standard = render_markdown(res, detail="standard")
    assert "## 3." in standard and "## 4." in standard and "## 6." in standard
    assert "## 1." not in standard and "## 2." not in standard
    assert "## 5." not in standard
    compact = render_markdown(res, detail="compact", source_path="r.json")
    assert "## 4. Core table" in compact
    assert "Full report: r.json" in compact
    assert "## 1." not in compact and "## 6." not in compact
    with pytest.raises(ValueError):
        normalize_detail("verbose")


def test_report_detail_renders_stufe_a_fields_for_prefill_and_concurrency():
    res = _fresh_results()
    res["prefill"][0].update({
        "ttft_ms": [111.1, 111.1], "ttft_p95": 111.1,
        "tpot_p95_ms": 4.44, "ms_per_window": 12.34,
        "passes_per_s": 81.0, "pp_p95": 250.0,
    })
    res["concurrency"] = [
        {"level": 1, "ok": 5, "requests": 5, "aggregate_tps": 100.0,
         "aggregate_decode_tps": 187.6875, "ttft_ms": [10.0] * 5,
         "decode_tps": [187.6875] * 5},
        {"level": 4, "ok": 5, "requests": 5, "aggregate_tps": 320.0,
         "aggregate_decode_tps": 120.0, "ttft_ms": [222.2] * 5,
         "decode_tps": [1000.0 / 6.66] * 5, "ttft_p95": 222.2,
         "tpot_p95_ms": 6.66,
         "ms_per_window": 7.77, "passes_per_s": 128.7,
         "scaling_efficiency": 3.2, "per_request_retention": 0.8},
    ]
    res["cold_warm"] = analyze_cold_warm(res)
    out = render_markdown(res, detail="standard")
    for token in ("111.1", "4.44", "12.34", "81.0",
                  "222.2", "6.66", "7.77", "128.7",
                  "scale 3.20x", "retain 0.80"):
        assert token in out, token
    assert "TPOT p95" in out


def test_report_detail_default_is_full_everywhere():
    from betterbench.config import Config
    from betterbench.hardening import DETAILS
    from betterbench.report import REPORT_DETAILS
    assert DETAILS == ("full", "standard", "compact")
    assert REPORT_DETAILS == DETAILS
    assert Config().report_detail == "full"
    assert Config().system_sampling is True
    assert resolve_detail({}) == "full"
    assert resolve_detail({"config": {"report_detail": "compact"}}) == "compact"
    assert SystemSampler().interval == 1.0


def test_abba_block_rendered_when_present():
    res = _fresh_results()
    res["cold_warm"] = analyze_cold_warm(res)
    res["mode"] = "abba"
    res["order"] = ["A1", "B1", "B2", "A2"]
    res["blocks"] = [{"label": "A1", "side": "A", "decode_tps_med": 100.5,
                      "ttft_p95": 55.5, "tpot_p50_ms": 9.99,
                      "ms_per_window": 6.6, "passes_per_s": 151.5}]
    out = render_markdown(res, detail="full")
    for token in ("A1", "100.5", "55.5", "9.99", "6.6", "151.5"):
        assert token in out


def test_compact_html_is_standalone_minimal():
    from betterbench.html_report import render_html
    res = _fresh_results()
    res["cold_warm"] = analyze_cold_warm(res)
    page = render_html(res, detail="compact")
    assert "<!doctype html>" in page
    assert "## 4. Core table" in page


def test_legacy_envelope_keeps_native_full_markdown_unchanged():
    legacy = {"schema": 2, "corpus_version": "1.0", "env": {}, "config": {},
              "single_stream": {"prose": [{
                  "ok": True, "ttft_ms": 10.0, "decode_tps": 100.0,
                  "update_gaps_ms": [5.0] * 9, "completion_tokens": 10,
                  "n_chunks": 10}]}}
    assert render_markdown(legacy).startswith("# BetterBench report")


def test_cli_run_persists_hardening_blocks_and_cold_first(server, tmp_path):
    from betterbench.cli import main
    cfg_path = tmp_path / "cfg.json"
    cfg_path.write_text(json.dumps({
        "warmup": 2, "runs_per_category": 1,
        "run_concurrency": False, "prefill_depths": [200],
        "prefill_runs": 1, "prefill_warmup": 2,
    }))
    out = tmp_path / "r.json"
    main(["run", "--endpoint", server(), "--model", "mock",
          "--config", str(cfg_path), "--out", str(out), "--no-html",
          "--no-system-sampling", "--report-detail", "compact"])
    res = json.loads(out.read_text())
    assert res["machine"]["machine"]["source"] == "client_local"
    assert res["machine"]["server"]["values"]["pool_params"] == MISSING
    assert res["system"]["enabled"] is False
    assert res["config"]["system_sampling"] is False
    assert res["cold_warm"]["headline"] == "warm"
    assert res["prefill"][0]["cold_first"]["pp_tps"] is not None
    assert "expert_vram_hit_pct" in res["engine_fields"]["missing"]


def test_prefill_cold_triggers_isolated():
    # Cache hit on an intended-cold prefill sweep is a contamination trigger.
    res = _clean_cw_input()
    res["prefill"][0]["cached_tokens"] = [12]
    cw = analyze_cold_warm(res)
    assert cw["cold_contaminated"] is True
    assert any("prefill requests served from prefix cache" in r
               for r in cw["contaminated_reasons"])
    # prefill_warmup < 2 is an independent precondition trigger.
    res2 = _clean_cw_input()
    res2["config"]["prefill_warmup"] = 1
    cw2 = analyze_cold_warm(res2)
    assert cw2["cold_contaminated"] is True
    assert any("prefill_warmup" in r for r in cw2["contaminated_reasons"])
    # Deliberately warm prefill_cacheable is a reason, not contamination.
    res3 = _clean_cw_input()
    res3["config"]["prefill_cacheable"] = True
    cw3 = analyze_cold_warm(res3)
    assert cw3["cold_contaminated"] is False
    assert any("prefill_cacheable=true" in r for r in cw3["reasons"])


def test_resolve_detail_raises_instead_of_v060_standard_fallback():
    from betterbench.report import resolve_detail
    assert resolve_detail({}) == "full"
    assert resolve_detail({"config": {"report_detail": "standard"}}) == "standard"
    with pytest.raises(ValueError):
        resolve_detail({"config": {"report_detail": "verbose"}})
    with pytest.raises(ValueError):
        render_markdown({"env": {}, "config": {}}, detail="verbose")


def test_sampler_stop_cache_is_not_stale_after_phase_change():
    s = SystemSampler(interval=0.1)
    s.start()
    s.set_phase("single_stream")
    time.sleep(0.15)
    first = s.stop()
    assert first["samples"] >= 2
    n_first = first["samples"]
    # A phase change invalidates the cached summary: no stale first result.
    s.set_phase("prefill")
    second = s.stop()
    assert second["samples"] > n_first
    assert "prefill" in second["per_phase"]
    assert isinstance(second["missing"], dict)
    # Restart resets summary and samples (no carry-over between runs).
    s.start()
    s.set_phase("cache")
    third = s.stop()
    assert "single_stream" not in third["per_phase"]
    assert "cache" in third["per_phase"]


def test_schema_v3_additive_blocks_validate_types():
    from betterbench.schema_check import validate_results
    res = {"schema": 3, "betterbench_version": "x", "corpus_version": "1.0",
           "config": {}, "env": {"timestamp": "t", "host": "h",
                                 "endpoint": "e", "model": "m",
                                 "hardware_source": "client_local",
                                 "revision": "abc", "corpus_hash": "a" * 64,
                                 "corpus_sources": ["corpus:prose"]},
           "measurement": {"timing": "client_http_stream",
                           "tokenization": "unknown",
                           "comparability_caveat": "x"},
           "machine": [], "engine_fields": "bad"}
    issues = validate_results(res)
    assert any("machine must be an object" in i for i in issues)
    assert any("engine_fields must be an object" in i for i in issues)


def test_build_cold_block_passes_timings_through_1to1():
    """Runner-T1-Zwilling: cold_first.timings dict wird 1:1 kopiert (inkl. unbekannter Felder)."""
    timings = {"prompt_per_second": 8000.0, "cache_n": 0, "prompt_ms": 2000.0,
               "unexpected_future_field": {"nested": [1, 2]}}
    res = {
        "prefill": [{
            "target_depth": 16000, "skipped": False,
            "cold_first": {"prompt_tokens": 16000, "ttft_ms": 10.0,
                           "pp_tps": 7777.0, "cached_share": 0.0,
                           "timings": dict(timings)},
        }],
        "server_adapter": {"load_s": 12.5},
    }
    block = build_cold_block(res)
    assert block["load_s"] == 12.5
    assert block["first_prefill_status"] == "reported"
    assert len(block["first_prefill"]) == 1
    entry = block["first_prefill"][0]
    assert entry["target_depth"] == 16000
    assert entry["prompt_tokens"] == 16000
    assert entry["ttft_ms"] == 10.0
    assert entry["pp_tps"] == 7777.0
    assert entry["cached_share"] == 0.0
    assert entry["source"] == "first request per depth before warmup"
    assert entry["timings"] == timings
    assert entry["timings"] is not res["prefill"][0]["cold_first"]["timings"]
    # unbekannte Felder im timings-Dict bleiben roh erhalten (kein Whitelisting)
    assert entry["timings"]["unexpected_future_field"] == {"nested": [1, 2]}


def test_build_cold_block_omits_timings_key_when_absent():
    """Runner-T2-Zwilling: kein timings-Key -> kein timings im Block (kein Null, kein Alias)."""
    res = {
        "prefill": [{
            "target_depth": 16000, "skipped": False,
            "cold_first": {"prompt_tokens": 16000, "ttft_ms": 10.0,
                           "pp_tps": 7777.0, "cached_share": 0.0},
        }],
    }
    block = build_cold_block(res)
    entry = block["first_prefill"][0]
    assert "timings" not in entry
    # auch keine Alias/Null-Form
    assert set(entry.keys()) == {"target_depth", "prompt_tokens", "ttft_ms",
                                 "pp_tps", "cached_share", "source"}


def test_build_cold_block_omits_timings_for_none_or_nondict():
    """Runner-Pfad-Regel: None/nicht-dict ist durch Block-Konstruktion erreichbar -> Key fehlt."""
    cases = [None, "not-a-dict", ["timings"], 42, 0.0, True]
    for bad in cases:
        res = {
            "prefill": [{
                "target_depth": 1024, "skipped": False,
                "cold_first": {"prompt_tokens": 1024, "ttft_ms": 1.0,
                               "pp_tps": 100.0, "cached_share": None,
                               "timings": bad},
            }],
        }
        block = build_cold_block(res)
        entry = block["first_prefill"][0]
        assert "timings" not in entry, f"timings-Key darf bei {bad!r} nicht gesetzt sein"
    # Leeres Dict ist ein gueltiges dict -> wird durchgereicht (isinstance-Regel, kein Truthy-Gate).
    res_empty = {
        "prefill": [{
            "target_depth": 1024, "skipped": False,
            "cold_first": {"prompt_tokens": 1024, "ttft_ms": 1.0,
                           "pp_tps": 100.0, "cached_share": None,
                           "timings": {}},
        }],
    }
    entry_empty = build_cold_block(res_empty)["first_prefill"][0]
    assert entry_empty["timings"] == {}
    assert entry_empty["timings"] is not res_empty["prefill"][0]["cold_first"]["timings"]

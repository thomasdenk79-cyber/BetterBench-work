"""Tests for BetterBench vs native basalt-bench side-by-side comparison."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from betterbench import basalt_compare

ROOT = Path(__file__).resolve().parents[1]


def _native():
    return {
        "engine_version": "0.6.2", "commit": "abc", "model": "/models/x.basalt",
        "engine_args": "--spec 8", "repetitions": 1,
        "summary": [
            {"test": "pp16384", "tok_s_mean": 10000.0, "tok_s_stddev": 0},
            {"test": "tg conv", "tok_s_mean": 200.0, "tok_s_stddev": 1.0,
             "accept_pct_mean": 60.0, "draft_len_mean": 3.0},
            {"test": "tg struct", "tok_s_mean": 400.0, "tok_s_stddev": 0,
             "accept_pct_mean": 90.0, "draft_len_mean": 7.0},
            {"test": "tg prose", "tok_s_mean": 180.0, "tok_s_stddev": 0,
             "accept_pct_mean": 50.0, "draft_len_mean": 2.0},
        ],
        "results": [
            {"repetition": 1, "test": "tg conv", "tok_s": 200.0, "tokens": 1000,
             "decode_ms": 5000.0, "finish": "stop"},
            {"repetition": 1, "test": "tg struct", "tok_s": 400.0, "tokens": 4000,
             "decode_ms": 10000.0, "finish": "stop"},
            {"repetition": 1, "test": "tg prose", "tok_s": 180.0, "tokens": 1200,
             "decode_ms": 6666.666, "finish": "length"},
            {"repetition": 1, "test": "pp16384", "depth_tokens": 16384,
             "prompt_tokens": 16676, "prompt_ms": 1500.0, "first_token_s": 1.6,
             "wall_tok_s": 9500.0, "engine_tok_s": 10000.0},
        ],
    }


def _betterbench():
    def rec(tokens, decode_ms, wall_ms):
        return {"ok": True, "completion_tokens": tokens,
                "decode_wall_ms": decode_ms, "wall_ms": wall_ms,
                "ttft_ms": 100.0, "n_chunks": tokens,
                "update_gaps_ms": [decode_ms / max(tokens - 1, 1)] * max(tokens - 1, 1)}
    return {
        "schema": "results/3", "betterbench_version": "26.12.3.0",
        "env": {"model": "/models/x.basalt", "endpoint": "http://x/v1",
                "revision": "def"},
        "single_stream": {
            "conv": [rec(1000, 6000.0, 6100.0)],
            "struct": [rec(4000, 10000.0, 10100.0)],
            "prose": [rec(1200, 8000.0, 8100.0)],
        },
        "prefill": [
            {"target_depth": 16384, "prompt_tokens": [16676.0, 16680.0],
             "ttft_ms": [1650.0, 1700.0], "pp_tps": [9900.0, 10050.0]},
        ],
    }


def test_parse_native_evidence_and_compare():
    native_path = ROOT / "docs/evidence/live-qwen4-4000-20270101/basalt-bench-native.json"
    native_doc = json.loads(native_path.read_text())
    parsed = basalt_compare.parse_native_basalt_bench(native_doc)
    assert parsed["fixtures"]["conv"]["tok_s"] == 256.244
    assert parsed["fixtures"]["conv"]["tokens"] == 1025
    assert parsed["fixtures"]["struct"]["tok_s"] == 529.479
    assert parsed["fixtures"]["prose"]["tok_s"] == 214.466
    assert parsed["prefill"]["pp16384"]["engine_tok_s"] == 10710.3
    assert parsed["prefill"]["pp16384"]["wall_tok_s"] == 10000.3
    assert parsed["weighted"]["tok_s"] is not None

    rep = basalt_compare.compare_parity(
        basalt_compare.parse_betterbench_parity(_betterbench()),
        basalt_compare.parse_native_basalt_bench(_native()))
    assert rep["matched_ab_claim"] is False
    assert rep["model_same"] is True
    rows = {r["category"]: r for r in rep["fixtures"]}
    # Conv BetterBench 1000/6.0 = 166.666... vs native 200 -> -16.667%
    assert rows["conv"]["betterbench_decode_tps"] == 1000 / 6.0
    assert rows["conv"]["delta_pct_betterbench_vs_native"] == pytest.approx(
        1000 / 6.0 / 200.0 * 100.0 - 100.0)
    assert rows["struct"]["delta_pct_betterbench_vs_native"] == pytest.approx(0.0)
    pref = rep["prefill"][0]
    assert pref["test"] == "pp16384"
    assert pref["betterbench_pp_tps"] == 9975.0
    assert pref["basalt_bench_engine_tok_s"] == 10000.0
    md = basalt_compare.render_markdown(rep)
    for needle in ("BetterBench vs basalt-bench", "client HTTP", "native",
                   "Kein gematchtes A/B/ABBA", "conv", "struct", "prose",
                   "pp16384"):
        assert needle in md, needle
    assert "not supplied" not in md  # all fields present in this fixture


def test_missing_values_stay_null_with_reason_and_never_fabricated():
    native = {"summary": [], "results": []}
    bb = {"schema": "results/3", "env": {}, "single_stream": {}}
    rep = basalt_compare.compare_parity(
        basalt_compare.parse_betterbench_parity(bb),
        basalt_compare.parse_native_basalt_bench(native))
    assert rep["fixtures"] == []
    assert rep["model_same"] is None
    assert "missing" in (rep["model_reason"] or "")
    md = basalt_compare.render_markdown(rep)
    assert "not supplied" in md
    assert "Side-by-side" in md


def test_compare_files_roundtrip(tmp_path):
    bb_path = tmp_path / "bb.json"
    nat_path = tmp_path / "native.json"
    bb_path.write_text(json.dumps(_betterbench()))
    nat_path.write_text(json.dumps(_native()))
    rep = basalt_compare.compare_files(bb_path, nat_path)
    assert {r["category"] for r in rep["fixtures"]} == {
        "conv", "struct", "prose"}
    assert rep["weighted"]["basalt_bench_tok_s"] is not None

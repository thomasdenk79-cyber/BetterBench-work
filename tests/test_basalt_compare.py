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


def test_incomplete_native_evidence_is_null_with_reason_not_partial_sum():
    native = _native()
    # Drop token evidence for conv only -> weighted must not silently sum the rest.
    for row in native["results"]:
        if row.get("test") == "tg conv":
            row.pop("tokens")
    parsed = basalt_compare.parse_native_basalt_bench(native)
    assert parsed["weighted"]["tok_s"] is None
    assert parsed["weighted"]["tokens"] is None
    assert parsed["weighted"]["decode_ms"] is None
    assert "incomplete native fixture evidence: conv" in parsed["weighted"]["reason"]
    assert parsed["weighted"]["incomplete_fixtures"] == ["conv"]

    empty = basalt_compare.parse_native_basalt_bench({"summary": [], "results": []})
    assert empty["weighted"]["tokens"] is None
    assert "no native fixture rows" in empty["weighted"]["reason"]


def test_zero_denominator_and_missing_weighted_reasons_are_visible_in_markdown():
    native = _native()
    for row in native["summary"]:
        if row.get("test") == "tg conv":
            row["tok_s_mean"] = 0.0
    rep = basalt_compare.compare_parity(
        basalt_compare.parse_betterbench_parity(_betterbench()),
        basalt_compare.parse_native_basalt_bench(native))
    conv = next(r for r in rep["fixtures"] if r["category"] == "conv")
    assert conv["delta_pct_betterbench_vs_native"] is None
    assert conv["delta_reason"] == "basalt-bench decode t/s is zero"
    md = basalt_compare.render_markdown(rep)
    assert "basalt-bench decode t/s is zero" in md
    assert "| Reason |" in md

    # Missing both weighted sides -> explicit reason on weighted and in Markdown.
    rep2 = basalt_compare.compare_parity(
        basalt_compare.parse_betterbench_parity(
            {"schema": "results/3", "env": {}, "single_stream": {}}),
        basalt_compare.parse_native_basalt_bench({"summary": [], "results": []}))
    assert rep2["weighted"]["delta_reason"]
    assert "weighted t/s missing" in rep2["weighted"]["delta_reason"]
    md2 = basalt_compare.render_markdown(rep2)
    assert "weighted t/s missing" in md2
    assert "repetitions not supplied" in md2
    assert "None" not in md2.split("## Einordnung")[0].replace(
        "weighted t/s missing", "")


def test_model_match_requires_exact_id_or_basename_not_suffix():
    bb = basalt_compare.parse_betterbench_parity(_betterbench())
    bb["model"] = "pro"
    native = _native()
    native["model"] = "/models/other-pro"
    rep = basalt_compare.compare_parity(
        bb, basalt_compare.parse_native_basalt_bench(native))
    assert rep["model_same"] is False
    assert "differ" in (rep["model_reason"] or "")
    md = basalt_compare.render_markdown(rep)
    assert "Modell-Match:** nein" in md


def test_prefill_zero_denominator_has_reason():
    native = _native()
    for row in native["results"]:
        if row.get("test") == "pp16384":
            row["engine_tok_s"] = 0.0
    rep = basalt_compare.compare_parity(
        basalt_compare.parse_betterbench_parity(_betterbench()),
        basalt_compare.parse_native_basalt_bench(native))
    pref = rep["prefill"][0]
    assert pref["delta_pct_betterbench_vs_native"] is None
    assert "zero" in pref["delta_reason"]
    md = basalt_compare.render_markdown(rep)
    assert "prefill engine t/s is zero" in md


def test_run_parity_both_script_guard_and_phases(tmp_path):
    import os
    import subprocess
    script = ROOT / "scripts" / "run-parity-both.sh"
    base = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "ENDPOINT": "http://127.0.0.1:18088/v1",
        "MODEL": "m", "NATIVE_BIN": "/bin/true", "NATIVE_MODEL": "/tmp/x.basalt",
        "OUT_DIR": str(tmp_path / "out"),
    }
    # Native phase without explicit GPU-free confirmation must refuse early.
    r = subprocess.run([str(script)], env={**base, "PHASE": "native"},
                       capture_output=True, text=True)
    assert r.returncode == 2
    assert "CONFIRM_NATIVE_GPU_FREE" in r.stderr
    assert not (tmp_path / "out").exists()

    # Dry-run phase separation prints only the selected commands.
    r = subprocess.run([str(script)],
                       env={**base, "PHASE": "betterbench", "DRY_RUN": "1"},
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert "run --no-update-check" in r.stdout
    assert "basalt-bench-native" not in r.stdout
    assert "phase=betterbench" in r.stdout

    r = subprocess.run([str(script)],
                       env={**base, "PHASE": "native", "DRY_RUN": "1"},
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert "basalt-bench-native.json" in r.stdout
    assert "compare-basalt-bench" in r.stdout
    assert "betterbench run" not in r.stdout

    # Compare-only needs no endpoint/native binary variables.
    r = subprocess.run([str(script)],
                       env={"PATH": base["PATH"], "OUT_DIR": base["OUT_DIR"],
                            "PHASE": "compare", "DRY_RUN": "1"},
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert "compare-basalt-bench" in r.stdout
    assert "basalt-bench-native.json" in r.stdout
    assert "betterbench run" not in r.stdout


def test_compare_basalt_bench_cli_writes_markdown_and_json(tmp_path):
    from betterbench.cli import main
    bb_path = tmp_path / "bb.json"
    nat_path = tmp_path / "native.json"
    bb_path.write_text(json.dumps(_betterbench()))
    nat_path.write_text(json.dumps(_native()))
    md_path = tmp_path / "cmp.md"
    main(["compare-basalt-bench", "--betterbench", str(bb_path),
          "--native", str(nat_path), "--out", str(md_path)])
    md = md_path.read_text()
    assert "BetterBench vs basalt-bench" in md
    assert "| conv |" in md and "| pp16384 |" in md
    js_path = tmp_path / "cmp.json"
    main(["compare-basalt-bench", "--betterbench", str(bb_path),
          "--native", str(nat_path), "--json", "--out", str(js_path)])
    rep = json.loads(js_path.read_text())
    assert rep["matched_ab_claim"] is False
    assert {r["category"] for r in rep["fixtures"]} == {
        "conv", "struct", "prose"}


def test_category_set_mismatch_is_labelled_in_weighted_comparison():
    bb_doc = _betterbench()
    bb_doc["single_stream"]["raw"] = bb_doc["single_stream"]["conv"]
    rep = basalt_compare.compare_parity(
        basalt_compare.parse_betterbench_parity(bb_doc),
        basalt_compare.parse_native_basalt_bench(_native()))
    assert rep["category_sets"]["same"] is False
    assert rep["category_sets"]["betterbench"] == [
        "conv", "prose", "raw", "struct"]
    assert any("Category sets differ" in c for c in rep["caveats"])
    md = basalt_compare.render_markdown(rep)
    assert "Category sets differ" in md

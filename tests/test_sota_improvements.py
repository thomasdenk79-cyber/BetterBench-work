"""Adversarial tests for the additive SOTA features (P0-1..P2-10, --no-top-k).

Grounded in the actual implementations:
trajectory._verify_declared_outcome / fairness.pass_k_summary (P0-1),
server_kv.parse_prometheus_text + ENGINE_METRIC_MAPS (P0-3),
trajectory._prefix_cache_fields / _finalize_compaction_prefix (P0-4),
runner.summarize_abba_blocks / _abba_cycle_ci / _aggregate_abba_cycles (P0-5),
fairness._slo_summary (P0-6), golden HTML details/pause/reduced-motion (P1-7),
b4_report.build_csv_sidecars (P1-8), fairness energy/ISL-OSL caveat (P1-9),
report.claim_type (P2-10), cli._apply_transport_compatibility (no-top-k).
"""
from __future__ import annotations

import asyncio
import csv
import io
import json
import re
from pathlib import Path

import pytest

from betterbench import b4_report, cli, fairness, growing, report, server_kv
from betterbench import trajectory

ROOT = Path(__file__).resolve().parents[1]
GOLDEN = ROOT / "tests" / "data" / "report_golden.html"


# --- P0-1 declared_outcome verifier + pass^k -------------------------------- #

def test_declared_outcome_never_fabricates_without_declaration_or_capture():
    # No declaration -> unknown, never guessed from category/prompt.
    res = trajectory._verify_declared_outcome({}, None, "42 is the answer")
    assert res["status"] == "unknown"
    assert "no declared outcome" in res["reason"]
    # Declaration but no captured text -> unknown (never evaluated from _filler).
    res = trajectory._verify_declared_outcome(
        {}, {"expected_terms": ["42"]}, None)
    assert res["status"] == "unknown"
    assert "no captured model text" in res["reason"]
    # Declaration with no terms/state/regex -> unknown, not a silent pass.
    res = trajectory._verify_declared_outcome({}, {"match": "exact"}, "x")
    assert res["status"] == "unknown"
    assert "no expected terms" in res["reason"]


def test_declared_outcome_terms_pass_and_fail_against_real_text():
    decl = {"expected_terms": ["42", "paris"]}
    res = trajectory._verify_declared_outcome(
        {}, decl, "the answer is 42 and the city is paris")
    assert res["status"] == "passed"
    assert res["matched_terms"] == ["42", "paris"]
    res = trajectory._verify_declared_outcome({}, decl, "the answer is 7")
    assert res["status"] == "failed"
    assert "42" in res["missing_terms"]
    # exact mode: the whole capture must equal a term.
    res = trajectory._verify_declared_outcome(
        {}, {"expected_terms": ["42"], "match": "exact"}, "42")
    assert res["status"] == "passed"
    res = trajectory._verify_declared_outcome(
        {}, {"expected_terms": ["42"], "match": "exact"}, "answer 42 now")
    assert res["status"] == "failed"


def test_declared_outcome_supplied_verifier_result_keeps_provenance():
    res = trajectory._verify_declared_outcome(
        {}, None, "ignored",
        verifier_result={"passed": True, "verifier_id": "ext-1"})
    assert res["status"] == "passed"
    assert res["source"] == "ext-1"
    assert res["basis"] == "declared_verifier_result"
    # Missing pass/fail -> unknown with reason, never a silent pass.
    res = trajectory._verify_declared_outcome(
        {}, None, "x", verifier_result={"reason": "verifier crashed"})
    assert res["status"] == "unknown"
    assert "missing pass/fail" in res["reason"]


def _decl(m, key, qv):
    m["declared_task_key"] = key
    m["quality_verified"] = qv
    m["kind"] = "productive"
    return m


def test_pass_k_null_when_k_below_two_and_exact_when_repeated():
    # k<2 -> null + explicit reason, never a fabricated 100%.
    s = fairness.pass_k_summary([_decl({}, "t1", True)])
    assert s["pass_pow_k"] is None
    assert "fewer than 2 repetitions" in s["pass_pow_k_reason"]
    # Two identical declared turns, both verified -> pass^2 = 1.0.
    s = fairness.pass_k_summary([
        _decl({}, "t1", True), _decl({}, "t1", True)])
    assert s["pass_pow_k"] == 1.0
    assert s["pass_pow_k_k"] == 2
    # One group with an unknown repetition -> headline null + reason; the
    # known-only denominator is exposed separately (here none known).
    s = fairness.pass_k_summary([
        _decl({}, "t1", True), _decl({}, "t1", None)])
    assert s["pass_pow_k"] is None
    assert s["pass_pow_k_unknown_groups"] == 1
    assert s["pass_pow_k_groups"] == 1
    assert s["pass_pow_k_known_groups"] == 0
    assert s["pass_pow_k_known_only"] is None
    assert s["pass_pow_k_known_only_groups"] == 0
    assert "unknown" in (s["pass_pow_k_reason"] or "").lower()
    assert s["pass_pow_k_known_only_reason"]
    # Two groups: one fully known+passed, one unknown -> headline stays null,
    # known-only fraction is 1/1 with an explicit denominator reason.
    s = fairness.pass_k_summary([
        _decl({}, "t1", True), _decl({}, "t1", True),
        _decl({}, "t2", True), _decl({}, "t2", None)])
    assert s["pass_pow_k"] is None
    assert s["pass_pow_k_groups"] == 2
    assert s["pass_pow_k_unknown_groups"] == 1
    assert s["pass_pow_k_known_groups"] == 1
    assert s["pass_pow_k_known_only"] == pytest.approx(1.0)
    assert s["pass_pow_k_known_only_groups"] == 1
    assert "1 of 2" in s["pass_pow_k_known_only_reason"]
    assert "unknown" in s["pass_pow_k_reason"].lower()
    # Excluded measurements never enter a declared group.
    m = _decl({}, "t1", True)
    m["excluded_from_aggregates"] = True
    s = fairness.pass_k_summary([m, _decl({}, "t1", True)])
    assert s["pass_pow_k"] is None
    assert s["pass_pow_k_groups"] == 0


def test_declared_task_key_only_with_declaration():
    # Repeated block identity without an explicit declared_task_key must not
    # synthesize a pass^k group (no key inferred from category/block).
    ms = [
        {"kind": "productive", "category": "prose", "block_id": "b1",
         "cycle": 1, "block_turn": 2, "quality_verified": True},
        {"kind": "productive", "category": "prose", "block_id": "b1",
         "cycle": 1, "block_turn": 2, "quality_verified": True},
    ]
    s = fairness.pass_k_summary(ms)
    assert s["pass_pow_k"] is None
    assert s["pass_pow_k_groups"] == 0
    assert "no repeated declared task keys" in s["pass_pow_k_reason"]
    # Blank key is not a declaration either.
    blank = [dict(ms[0], declared_task_key="  "),
             dict(ms[1], declared_task_key="  ")]
    assert fairness.pass_k_summary(blank)["pass_pow_k_groups"] == 0


# --- P0-3 multi-engine Prometheus mapping ---------------------------------- #

def test_prometheus_basalt_maps_and_type_guard_rejects_mismatch():
    text = (
        "# TYPE basalt_kv_cache_used_tokens gauge\n"
        "basalt_kv_cache_used_tokens 1234\n"
        "# TYPE basalt_kv_refused_total counter\n"
        "basalt_kv_refused_total 7\n")
    out = server_kv.parse_prometheus_text(text)
    assert out["engine"] == "basalt"
    assert out["kv_used_tokens"] == 1234
    assert out["kv_refused"] == 7
    # A counter exposed as gauge is rejected with an explicit reason.
    bad = ("# TYPE basalt_kv_refused_total gauge\n"
           "basalt_kv_refused_total 7\n")
    out = server_kv.parse_prometheus_text(bad)
    assert out["kv_refused"] is None
    assert "metric type mismatch" in out["field_reasons"]["kv_refused"]


def test_prometheus_engine_detection_and_ambiguous_scope_raise():
    # Mixed basalt+vllm series -> ambiguous engine scope, not a guess.
    text = ("basalt_kv_cache_used_tokens 1\n"
            "vllm:kv_cache_usage_perc 0.5\n")
    with pytest.raises(server_kv.CollectorError, match="ambiguous engine"):
        server_kv.parse_prometheus_text(text)
    # Multiple model_name labels without a filter -> ambiguous model scope.
    text = ("basalt_kv_cache_used_tokens{model_name=\"a\"} 1\n"
            "basalt_kv_cache_used_tokens{model_name=\"b\"} 2\n")
    with pytest.raises(server_kv.CollectorError, match="ambiguous model"):
        server_kv.parse_prometheus_text(text)
    # With an explicit model filter, only that model is used.
    out = server_kv.parse_prometheus_text(text, model="b")
    assert out["kv_used_tokens"] == 2


def test_prometheus_no_invented_expert_counters_for_vllm_sglang_dcgm():
    vllm = ("# TYPE vllm:kv_cache_usage_perc gauge\n"
            "vllm:kv_cache_usage_perc 0.25\n")
    out = server_kv.parse_prometheus_text(vllm)
    assert out["engine"] == "vllm"
    # vllm/sglang never export MoE expert-tier counters: null + reason.
    assert out["expert_lookups"] is None
    assert "expert" in out["field_reasons"]["expert_lookups"].lower()
    dcgm = "DCGM_FI_DEV_GPU_UTIL{gpu=\"0\"} 42\n"
    out = server_kv.parse_prometheus_text(dcgm)
    assert out["engine"] == "dcgm"
    assert out["kv_used_tokens"] is None
    assert out["field_reasons"]["kv_used_tokens"]


def test_prometheus_tp_rank_scope_guard():
    text = ("basalt_kv_cache_used_tokens{tp_rank=\"0\"} 100\n"
            "basalt_kv_cache_used_tokens{tp_rank=\"1\"} 200\n")
    # Without a rank filter, distinct ranks are ambiguous, never summed.
    with pytest.raises(server_kv.CollectorError, match="tp_rank"):
        server_kv.parse_prometheus_text(text)
    out = server_kv.parse_prometheus_text(text, tp_rank="1")
    assert out["kv_used_tokens"] == 200


# --- P0-4 prefix-cache pre/post/drop at compaction -------------------------- #

def test_prefix_cache_fields_derive_rate_and_flag_invalid_counters():
    tele = {"prefix_cache_queries_total": 100, "prefix_cache_hits_total": 80}
    f = trajectory._prefix_cache_fields(tele)
    assert f["hit_rate"] == pytest.approx(0.8)
    assert f["basis"] == "derived:cumulative_hits_over_queries"
    # hits > queries -> invalid, null + reason (never a clamped 100%).
    f = trajectory._prefix_cache_fields(
        {"prefix_cache_queries_total": 10, "prefix_cache_hits_total": 50})
    assert f["hit_rate"] is None
    assert "invalid" in f["reason"]
    # Nothing supplied -> null + honest reason.
    f = trajectory._prefix_cache_fields({})
    assert f["hit_rate"] is None
    assert "not supplied" in f["reason"]


def test_compaction_prefix_drop_and_null_reasons():
    entry: dict = {}
    trajectory._finalize_compaction_prefix(
        entry,
        post_prefix={"hit_rate": 0.3, "queries_total": 10, "hits_total": 3},
        post_reason=None)
    # No pre sample -> pre null + reason, drop null + reason.
    assert entry["prefix_cache_hit_rate_pre"] is None
    assert "pre" in entry["prefix_cache_hit_rate_pre_reason"]
    assert entry["prefix_cache_hit_rate_post"] == pytest.approx(0.3)
    assert entry["prefix_cache_hit_rate_drop"] is None
    assert "pre" in entry["prefix_cache_hit_rate_drop_reason"]

    # Both samples carry counters: post rate is the counter delta (15/50 =
    # 0.3), NOT the lifetime cumulative ratio (105/150 = 0.7) nor the
    # difference of lifetime ratios (0.9 - 0.7 = 0.2). Drop = 0.9 - 0.3 = 0.6.
    entry = {
        "_prefix_cache_pre": {"hit_rate": 0.9, "basis": "reported_rate",
                              "queries_total": 100, "hits_total": 90},
        "_prefix_cache_post": {"hit_rate": 0.7,
                               "basis": "derived:cumulative_hits_over_queries",
                               "queries_total": 150, "hits_total": 105}}
    trajectory._finalize_compaction_prefix(entry)
    assert entry["prefix_cache_hit_rate_post"] == pytest.approx(0.3)
    assert entry["prefix_cache_hit_rate_drop"] == pytest.approx(0.6)
    assert entry["prefix_cache_hit_rate_drop_basis"] == "counter_delta"
    assert entry["prefix_cache_hit_rate_basis"] == "counter_delta"
    assert entry["prefix_cache_post_basis"] == "counter_delta"
    delta = entry["prefix_cache_counter_delta"]
    assert delta["queries_delta"] == 50
    assert delta["hits_delta"] == 15
    assert delta["hit_rate"] == pytest.approx(0.3)
    assert entry["prefix_cache_counters_pre"] == {
        "queries_total": 100, "hits_total": 90}
    assert entry["prefix_cache_counters_post"] == {
        "queries_total": 150, "hits_total": 105}

    # Cumulative lifetime ratios without a usable counter baseline are not
    # presented as pre/post disruption: null + explicit reasons.
    entry = {"_prefix_cache_pre": {
                 "hit_rate": 0.9,
                 "basis": "derived:cumulative_hits_over_queries"},
             "_prefix_cache_post": {
                 "hit_rate": 0.4,
                 "basis": "derived:cumulative_hits_over_queries"}}
    trajectory._finalize_compaction_prefix(entry)
    assert entry["prefix_cache_hit_rate_pre"] is None
    assert entry["prefix_cache_hit_rate_pre_reason"]
    assert entry["prefix_cache_hit_rate_post"] is None
    assert entry["prefix_cache_hit_rate_post_reason"]
    assert entry["prefix_cache_hit_rate_drop"] is None
    assert entry["prefix_cache_hit_rate_drop_reason"]

    # Counter reset/wrap (delta < 0) -> null + reason, never a negative rate.
    entry = {"_prefix_cache_pre": {"hit_rate": 0.5, "basis": "reported_rate",
                                   "queries_total": 100, "hits_total": 50},
             "_prefix_cache_post": {"queries_total": 90, "hits_total": 40}}
    trajectory._finalize_compaction_prefix(entry)
    assert entry["prefix_cache_hit_rate_post"] is None
    assert "reset" in entry["prefix_cache_hit_rate_post_reason"]
    assert entry["prefix_cache_hit_rate_drop"] is None


def test_compaction_critical_path_share_uses_union_not_sum():
    doc = {
        "run": {"duration_s": 10.0},
        "events": [
            {"seq": 0, "event": "run_started", "t_ns": 0},
            {"seq": 1, "event": "run_ended", "t_ns": 10_000_000_000},
        ],
        "measurements": [
            {"kind": "compaction", "wall_ms": 8000.0, "status": "ok",
             "start_monotonic_ms": 1000.0, "end_monotonic_ms": 9000.0},
            {"kind": "compaction", "wall_ms": 8000.0, "status": "ok",
             "start_monotonic_ms": 1000.0, "end_monotonic_ms": 9000.0},
        ],
        "sessions": [],
    }
    comp = fairness._compaction_transparency(doc, doc["measurements"])
    # Overlapping compactions union to 8 s / 10 s = 0.8, not sum 16/10.
    assert comp["compaction_critical_path_share"] == pytest.approx(0.8)
    basis = comp["compaction_critical_path_share_basis"] or ""
    assert "union" in basis.lower()
    assert "never sums" in basis.lower()
    assert "sum(compaction wall_ms)" not in basis

    # No intervals recorded -> null + explicit reason.
    no_timing = fairness._compaction_transparency(
        {"run": {"duration_s": 10.0}},
        [{"kind": "compaction", "wall_ms": 500.0, "status": "ok"}])
    assert no_timing["compaction_critical_path_share"] is None
    assert no_timing["compaction_critical_path_share_reason"]


# --- P0-5 ABBA paired CI / noise floor / inconclusive ----------------------- #

def _abba_rec(label, pref, dec=88.0, energy=2.0, **identity):
    rec = {"label": label, "prefill_tps": pref, "decode_tps": dec,
           "energy_by_stage": {"1k": energy},
           "corpus_hash": "c" * 64, "config_hash": "f" * 64,
           "hardware": "hw-1", "block_id": "b1", "block": 1}
    rec.update(identity)
    return rec


def test_abba_strict_order_identity_and_incomplete_cycle_rejected():
    good = [_abba_rec("A1", 100.0), _abba_rec("B1", 110.0),
            _abba_rec("B2", 110.2), _abba_rec("A2", 100.2)]
    diff = b4_report.build_abba_diff(good)
    assert diff["mode"] == "abba"
    assert diff["reason"] is None
    rows = {r["metric"]: r for r in diff["rows"]}
    pre = rows["prefill_tps"]
    assert pre["mean_a"] == pytest.approx(100.1)
    assert pre["mean_b"] == pytest.approx(110.1)
    assert pre["delta_abs"] == pytest.approx(10.0)
    assert pre["delta_pct"] == pytest.approx(10.0 / 100.1 * 100.0)
    # A single complete cycle has means but no 95% CI: inconclusive + reason.
    assert pre["n_complete_cycles"] == 1
    assert pre["ci_low_pct"] is None and pre["ci_high_pct"] is None
    assert pre["paired_verdict"] == "inconclusive"
    assert "at least 2" in pre["stats_reason"]

    # Out-of-order (B before A) -> rejected, never an unweighted mean.
    bad = [good[1], good[0], good[2], good[3]]
    out = b4_report.build_abba_diff(bad)
    assert out["mode"] == "none" and out["rows"] == []
    assert "order mismatch" in out["reason"]
    # Missing member / trailing partial cycle -> all-null + reason.
    for short in (good[:3], good[:2]):
        out = b4_report.build_abba_diff(short)
        assert out["mode"] == "none" and out["rows"] == []
        assert out["reason"] and ("missing member" in out["reason"]
                                  or "incomplete cycle" in out["reason"])
    # Identity mismatch across the cycle -> rejected.
    mismatch = [good[0], good[1], good[2],
                _abba_rec("A2", 100.2, config_hash="0" * 64)]
    out = b4_report.build_abba_diff(mismatch)
    assert out["mode"] == "none" and out["rows"] == []
    assert "identity mismatch" in out["reason"]
    # Stray non-ABBA label -> order mismatch.
    stray_rec = dict(good[3], label="X")
    out = b4_report.build_abba_diff([good[0], good[1], good[2], stray_rec])
    assert out["mode"] == "none" and "order mismatch" in out["reason"]


def _abba_cycle(a1, a2, b1, b2):
    return [{"label": lbl, "metric": val}
            for lbl, val in (("A1", a1), ("B1", b1), ("B2", b2), ("A2", a2))]


def test_abba_paired_row_ci_noise_floor_and_inconclusive():
    getter = lambda r: r.get("metric")
    row = b4_report._abba_paired_row(
        "m", "M", True, [_abba_cycle(100.0, 101.0, 111.0, 110.0),
                         _abba_cycle(100.0, 101.0, 111.0, 110.0)], getter)
    assert row["n_complete_cycles"] == 2
    assert row["ci_low_pct"] is not None and row["ci_high_pct"] is not None
    assert row["mean_a"] == pytest.approx(100.5)
    assert row["mean_b"] == pytest.approx(110.5)
    assert row["delta_pct"] > 0
    # Symmetric paired-t CI around the paired delta percentage.
    assert row["ci_low_pct"] + row["ci_high_pct"] == pytest.approx(
        2 * row["delta_pct"], rel=1e-9)
    assert row["ci_half_width_pct"] > 0 or row["ci_half_width_pct"] == 0
    # Noise floor = max within-arm drift / arm mean * 100 (~0.995% / ~0.905%).
    assert row["noise_floor_pct"] == pytest.approx(
        max(1.0 / 100.5, 1.0 / 110.5) * 100.0, rel=1e-6)
    # Identical cycles give a tight CI around +10% and clear the noise floor.
    assert row["paired_verdict"] == "supported"
    assert row["stats_reason"] and "noise floor" in row["stats_reason"]

    # Noisy cycle differences: 95% CI straddles 0 -> inconclusive.
    noisy = b4_report._abba_paired_row(
        "m", "M", True, [_abba_cycle(100.0, 100.0, 105.0, 105.0),
                         _abba_cycle(100.0, 100.0, 115.0, 115.0)], getter)
    assert noisy["paired_verdict"] == "inconclusive"
    assert "straddles 0" in noisy["stats_reason"]

    # One complete cycle: no partial CI, explicit reason.
    one = b4_report._abba_paired_row(
        "m", "M", True, [_abba_cycle(100.0, 101.0, 111.0, 110.0)], getter)
    assert one["n_complete_cycles"] == 1
    assert one["ci_low_pct"] is None and one["ci_high_pct"] is None
    assert one["paired_verdict"] == "inconclusive"
    assert "at least 2" in one["stats_reason"]

    # An incomplete cycle (missing metric in one member) nulls means, delta and
    # CI -- never a partial mean from the remaining complete cycle.
    partial = b4_report._abba_paired_row(
        "m", "M", True,
        [_abba_cycle(100.0, 101.0, 111.0, 110.0),
         [{"label": "A1", "metric": 100.0}, {"label": "B1", "metric": 111.0},
          {"label": "B2", "metric": None}, {"label": "A2", "metric": 101.0}]],
        getter)
    assert partial["n_complete_cycles"] == 1
    for key in ("mean_a", "mean_b", "delta_abs", "delta_pct",
                "ci_low_pct", "ci_high_pct", "ci_half_width_pct",
                "noise_floor_pct"):
        assert partial[key] is None, key
    assert partial["paired_verdict"] == "inconclusive"
    assert "no partial mean" in partial["stats_reason"]


def test_abba_paired_row_complete_multi_cycle_end_to_end():
    records = [
        _abba_rec("A1", 100.0, energy=2.0),
        _abba_rec("B1", 111.0, energy=1.8),
        _abba_rec("B2", 110.0, energy=1.8),
        _abba_rec("A2", 101.0, energy=2.0),
        _abba_rec("A1", 100.0, energy=2.0),
        _abba_rec("B1", 111.0, energy=1.8),
        _abba_rec("B2", 110.0, energy=1.8),
        _abba_rec("A2", 101.0, energy=2.0),
    ]
    diff = b4_report.build_abba_diff(records)
    assert diff["mode"] == "abba" and diff["reason"] is None
    rows = {r["metric"]: r for r in diff["rows"]}
    pre = rows["prefill_tps"]
    assert pre["n_complete_cycles"] == 2
    assert pre["ci_low_pct"] is not None and pre["ci_low_pct"] > 0
    assert pre["paired_verdict"] == "supported"
    en = rows["energy_per_token:1k"]
    assert en["higher_is_better"] is False
    assert en["mean_a"] == pytest.approx(2.0)
    assert en["mean_b"] == pytest.approx(1.8)
    assert en["delta_abs"] == pytest.approx(-0.2)
    assert en["paired_verdict"] == "supported"


# --- P0-6 SLO goodput / attainment separate from useful rate --------------- #

def test_slo_goodput_separate_from_useful_rate_and_honest_nulls():
    doc = {"run": {}, "measurements": []}
    s = fairness._slo_summary(doc, [], wall=10.0)
    assert s["slo_goodput_per_s"] is None
    assert "no SLO thresholds declared" in s["slo_reason"]
    # Declared thresholds: qualified/total, goodput = qualified/wall.
    m_ok = {"kind": "productive", "status": "ok", "ttft_ms": 10.0,
            "tpot_ms": 1.0, "e2el_ms": 50.0, "excluded_from_aggregates": False}
    m_slow = {"kind": "productive", "status": "ok", "ttft_ms": 500.0,
              "tpot_ms": 1.0, "e2el_ms": 50.0, "excluded_from_aggregates": False}
    m_err = {"kind": "productive", "status": "error", "ttft_ms": 10.0,
             "tpot_ms": 1.0, "e2el_ms": 50.0, "excluded_from_aggregates": False}
    doc = {"run": {"slo": {"ttft_ms": 100.0}},
           "measurements": [m_ok, m_slow, m_err]}
    s = fairness._slo_summary(doc, doc["measurements"], wall=2.0)
    assert s["slo_declared"] is True
    assert s["slo_qualified_turns"] == 1
    assert s["slo_error_turns"] == 1          # errors count as misses
    assert s["slo_attainment_pct"] == pytest.approx(100.0 / 3)
    assert s["slo_goodput_per_s"] == pytest.approx(0.5)
    # Per-metric denominator: met + missed = evaluated; evaluated + missing +
    # error == turns_total (errors are never hidden in the missing bucket).
    tm = s["slo_by_metric"]["ttft_ms"]
    assert tm["turns_total"] == 3
    assert tm["met"] == 1
    assert tm["missed"] == 1
    assert tm["evaluated"] == 2
    assert tm["missing"] == 0
    assert tm["error"] == 1
    assert tm["evaluated"] + tm["missing"] + tm["error"] == tm["turns_total"]
    assert tm["denominator_check"] is True
    assert tm["attainment_pct"] == pytest.approx(100.0 / 3)
    assert tm["attainment_pct_evaluated"] == pytest.approx(50.0)
    # Missing metric -> counted as a miss, never silently qualified.
    m_missing = {"kind": "productive", "status": "ok",
                 "excluded_from_aggregates": False}
    s = fairness._slo_summary(
        {"run": {"slo": {"ttft_ms": 100.0}}, "measurements": [m_missing]},
        [m_missing], wall=1.0)
    assert s["slo_missing_metric_turns"] == 1
    assert s["slo_qualified_turns"] == 0
    tm2 = s["slo_by_metric"]["ttft_ms"]
    assert tm2["turns_total"] == 1
    assert tm2["evaluated"] == 0 and tm2["missing"] == 1
    assert tm2["error"] == 0 and tm2["met"] == 0 and tm2["missed"] == 0
    assert tm2["denominator_check"] is True
    assert tm2["attainment_pct_evaluated"] is None


# --- P1-7 golden HTML: details tables, pause, reduced motion, 0 external --- #

def test_golden_html_is_single_file_offline_with_details_and_motion_controls():
    text = GOLDEN.read_text()
    # Every chart figure carries an accessible <details> data table.
    assert text.count("<details") >= text.count("<figure")
    assert "chart-data" in text
    assert "gif-motion-control" in text
    assert "prefers-reduced-motion" in text
    # Single-file offline: no external resources anywhere.
    assert "<script src=" not in text
    assert "<link " not in text
    assert "<img " not in text
    assert "@import" not in text
    assert not re.search(r'url\(\s*["\']?(https?:)?//', text)
    assert "fetch(" not in text
    assert "XMLHttpRequest" not in text


# --- P1-8 CSV sidecars from the same normalized source --------------------- #

def _csv_doc():
    m = {"agent_id": "A1", "session_id": "S1", "cycle": 1, "block": 1,
         "block_id": "prose", "category": "prose", "stage": "prose",
         "turn": 1, "kind": "productive", "status": "ok",
         "prompt_tokens": 10, "completion_tokens": 20, "wall_ms": 100.0,
         "ttft_ms": 10.0, "decode_tps": None, "prefill_tps": None,
         "energy_per_token_j": None, "useful_turn": True,
         "quality_verified": True, "excluded_from_aggregates": False,
         "terminal_status": "stop", "empty_response_reason": None}
    return {"schema": "smart-run/1", "status": "complete",
            "run": {"model": "m", "endpoint": "http://127.0.0.1:1/v1",
                    "duration_s": 1.0},
            "events": [{"seq": 0, "event": "run_started", "t_ns": 0},
                       {"seq": 1, "event": "run_ended", "t_ns": 1_000_000_000}],
            "measurements": [m], "sessions": []}


def test_csv_sidecars_have_reason_columns_and_match_normalized_source():
    doc = _csv_doc()
    model = b4_report.build_run_b4(doc)
    out = b4_report.build_csv_sidecars(doc, model=model)
    assert set(out) == {"measurements.csv", "rollups.csv"}
    rows = list(csv.DictReader(io.StringIO(out["measurements.csv"])))
    assert len(rows) == 1
    row = rows[0]
    # Nullable fields are empty and paired with an explicit *_reason column.
    assert row["decode_tps"] == ""
    assert "decode_tps_reason" in row and row["decode_tps_reason"]
    assert row["prompt_tokens"] == "10"
    # Same normalized source: rollup useful_completions equals fairness total.
    fair = fairness.fairness_summary(doc)
    roll_reader = csv.DictReader(io.StringIO(out["rollups.csv"]))
    roll = list(roll_reader)
    overall = [r for r in roll if r["scope"] == "overall"][0]
    assert overall["useful_completions"] == str(
        fair["useful_completions_total"])
    # Rollups include every normalized field (and a reason pair for each
    # nullable value), so no field is silently dropped by the CSV writer.
    fields = set(roll_reader.fieldnames or [])
    for field in ("turns", "productive_turns", "compaction_turns",
                  "ok_turns", "errors", "unknown_turns", "unknown",
                  "useful_completions", "productive_completion_tokens",
                  "mean_prompt_tokens", "wall_ms_median", "ttft_ms_median",
                  "total", "useful_rate", "mean_tpot_ms", "active_s",
                  "compactions", "refusal_events", "cancellation_events",
                  "energy_j", "status", "stop_reason", "not_useful_reasons"):
        assert field in fields, field
        if field not in ("status", "stop_reason", "not_useful_reasons",
                         "scope", "key", "source_reason"):
            assert f"{field}_reason" in fields, f"{field}_reason"
    assert "not_useful_reasons_reason" in fields
    assert "source_reason" in fields


# --- P1-9 energy denominator / ISL-OSL / non-GPU caveat -------------------- #

def test_energy_non_gpu_caveat_and_isl_osl_nulls_when_unmeasured():
    doc = _csv_doc()
    doc["measurements"][0]["prompt_tokens"] = None
    doc["measurements"][0]["completion_tokens"] = None
    fair = fairness.fairness_summary(doc)
    # Non-GPU energy is explicitly "not measured", never silently zero.
    assert fair["non_gpu_energy"] == "not_measured"
    assert "non-GPU" in fair["energy_non_gpu_caveat"]
    # ISL/OSL denominators are null + reason when tokens are unmeasured.
    assert fair["isl_tokens_median"] is None
    assert fair["isl_tokens_median_reason"]
    assert fair["osl_tokens_median"] is None
    assert fair["osl_tokens_median_reason"]
    # Structured per-stratum energy denominator is still present and honest.
    assert fair["energy_denominator"]["energy_per_output_token_j"] is None
    assert fair["energy_denominator"]["energy_per_output_token_j_reason"]


# --- P2-10 claim_type label ------------------------------------------------ #

def test_claim_type_default_explicit_and_verified_upgrade():
    # Default: ordinary API measurement.
    label, reason = report.claim_type({"run": {}})
    assert label == "api_timing"
    # Explicit enum preserved from any source.
    assert report.claim_type({"run": {"claim_type": "native_exact"}})[0] \
        == "native_exact"
    assert report.claim_type({"claim_type": "controlled_comparison"})[0] \
        == "controlled_comparison"
    # Only verified native-exact capability evidence upgrades the default.
    upgraded, _ = report.claim_type({"run": {"capability_decision": {
        "verified": True, "state": "verified",
        "evidence_kind": "native_exact"}}})
    assert upgraded == "native_exact"
    unverified, _ = report.claim_type({"run": {"capability_decision": {
        "verified": False, "state": "verified",
        "evidence_kind": "native_exact"}}})
    assert unverified == "api_timing"
    # An out-of-enum value is ignored, not passed through.
    assert report.claim_type({"run": {"claim_type": "quantum"}})[0] \
        == "api_timing"


# --- --no-top-k compatibility flag ---------------------------------------- #

def test_no_top_k_omits_field_and_records_provenance():
    import types
    from betterbench.client import _build_payload
    args = types.SimpleNamespace(no_top_k=True)
    cfg = types.SimpleNamespace(top_k=20)
    cli._apply_transport_compatibility(args, cfg)
    assert cfg.top_k is None
    prov = cli._top_k_provenance(args)
    assert prov is not None
    assert prov["top_k"] is None
    assert "--no-top-k" in prov["top_k_reason"]
    # The payload genuinely omits top_k (no invented replacement value).
    payload = _build_payload("m", [{"role": "user", "content": "hi"}],
                             max_tokens=8, temperature=0.0, top_p=0.9,
                             top_k=cfg.top_k, seed=None, extra_body=None)
    assert "top_k" not in payload
    # Default path is unchanged: top_k present, no provenance override.
    args2 = types.SimpleNamespace(no_top_k=False)
    cfg2 = types.SimpleNamespace(top_k=20)
    cli._apply_transport_compatibility(args2, cfg2)
    assert cfg2.top_k == 20
    assert cli._top_k_provenance(args2) is None
    payload2 = _build_payload("m", [{"role": "user", "content": "hi"}],
                              max_tokens=8, temperature=0.0, top_p=0.9,
                              top_k=cfg2.top_k, seed=None, extra_body=None)
    assert payload2["top_k"] == 20


# --- DeepSeek blocker hardening: additive telemetry, stale, DCGM, energy, ---- #
# --- declared_outcome e2e, GIF button, CSV rollups, --no-top-k hash --------- #

class _TeleRecorder:
    clock_id = "monotonic_ns:seam"

    def abs_now_ns(self):
        return 1_000_000_000


def _additive_raw_sample():
    return {
        "status": "ok", "available": True,
        "kv_used_tokens": 120, "kv_capacity_tokens": 200,
        "source": "prometheus:/metrics?format=prometheus",
        "unit": "tokens", "scope": "model:mock", "t_ns": 900_000_000,
        "engine": "vllm", "engine_metric_map": "vllm",
        "requests_running": 2, "requests_queued": 1, "requests_swapped": 0,
        "kv_cache_usage_ratio": 0.6,
        "prefix_cache_queries_total": 100, "prefix_cache_hits_total": 80,
        "prefix_cache_hit_rate": 0.8,
        "kv_block_evictions_total": 3, "kv_block_reuses_total": 4,
        "kv_block_lifetime_mean_s": 12.5, "kv_block_idle_mean_s": 1.5,
        "kv_block_reuse_gap_mean_s": 3.0,
        "gpu_framebuffer_used_bytes": 1048576,
        "gpu_framebuffer_free_bytes": 2097152,
        "gpu_framebuffer_reserved_bytes": 0,
        "gpu_power_w": 250.0, "gpu_energy_mj_total": 123456.0,
        "gpu_util_pct": 77.0, "gpu_temp_c": 65.0, "gpu_count": 1,
        "field_sources": {
            "requests_running": "vllm:num_requests_running",
            "gpu_power_w": "DCGM_FI_DEV_POWER_USAGE"},
        "metric_types": {
            "vllm:num_requests_running": "gauge",
            "DCGM_FI_DEV_POWER_USAGE": "gauge"},
        "field_aggregation": {}, "field_reasons": {},
        "missing": [],
    }


def test_observe_telemetry_propagates_additive_fields_into_report_snapshot():
    rec = trajectory._observe_telemetry(_additive_raw_sample(), _TeleRecorder())
    assert rec["status"] == "ok"
    expected = {
        "requests_running": 2, "requests_queued": 1, "requests_swapped": 0,
        "kv_cache_usage_ratio": 0.6, "prefix_cache_queries_total": 100,
        "prefix_cache_hits_total": 80, "prefix_cache_hit_rate": 0.8,
        "kv_block_evictions_total": 3, "kv_block_reuses_total": 4,
        "kv_block_lifetime_mean_s": 12.5, "kv_block_idle_mean_s": 1.5,
        "kv_block_reuse_gap_mean_s": 3.0,
        "gpu_framebuffer_used_bytes": 1048576,
        "gpu_framebuffer_free_bytes": 2097152,
        "gpu_framebuffer_reserved_bytes": 0,
        "gpu_power_w": 250.0, "gpu_energy_mj_total": 123456.0,
        "gpu_util_pct": 77.0, "gpu_temp_c": 65.0,
    }
    for key, value in expected.items():
        assert rec.get(key) == pytest.approx(value), key
    assert rec.get("engine") == "vllm"
    assert rec.get("engine_metric_map") == "vllm"
    assert rec.get("field_sources", {}).get("requests_running")
    # Propagates into the trajectory measurement snapshot and the report's
    # normalized _sota_telemetry_model is non-null.
    doc = {
        "schema": "smart-run/1", "status": "complete",
        "run": {"model": "m", "duration_s": 1.0},
        "events": [], "sessions": [],
        "measurements": [{"agent_id": "A1", "kind": "productive",
                          "status": "ok", "telemetry": rec}],
    }
    tele_model = b4_report._telemetry_model(doc)
    sota = b4_report._sota_telemetry_model(tele_model)
    assert sota["available"] is True
    assert sota["reason"] is None
    assert sota["engine"] == "vllm"
    fields = sota["fields"]
    assert fields["requests_running"]["value"] == 2
    assert fields["gpu_power_w"]["value"] == pytest.approx(250.0)
    assert fields["gpu_temp_c"]["value"] == pytest.approx(65.0)
    assert fields["requests_running"]["source"] == "vllm:num_requests_running"


def test_observe_telemetry_stale_sample_never_shows_fresh_additive_values():
    stale_raw = dict(
        _additive_raw_sample(), stale=True,
        reason="stale telemetry sample: age 9.0s > 3s")
    stale = trajectory._observe_telemetry(stale_raw, _TeleRecorder())
    assert stale["status"] == "unknown"
    assert "stale" in (stale.get("reason") or "").lower()
    for key in ("engine", "engine_metric_map", "requests_running",
                "requests_queued", "kv_cache_usage_ratio",
                "prefix_cache_queries_total", "prefix_cache_hits_total",
                "prefix_cache_hit_rate", "kv_block_evictions_total",
                "kv_block_reuses_total", "gpu_power_w", "gpu_temp_c",
                "gpu_util_pct", "gpu_framebuffer_used_bytes"):
        assert stale.get(key) is None, key


def test_server_kv_stale_view_nulls_all_additive_engine_fields():
    provider = server_kv.BasaltTelemetryProvider(
        "http://127.0.0.1:1/v1", model="m", stale_after_s=1.0)
    fresh = {
        "t_ns": 1_000_000_000, "status": "ok", "source": "metrics",
        "kv_used_tokens": 120, "kv_capacity_tokens": 200,
        "kv_free_tokens": 80, "prefix_cache_hit_rate": 0.8,
        "prefix_cache_queries_total": 100, "prefix_cache_hits_total": 80,
        "expert_demand_hit_rate": 0.5, "expert_lookups_delta": 2,
        "expert_demand_n_known": 4, "expert_demand_n_eligible": 4,
        "gpu_count": 2, "field_aggregation": {"gpu_power_w": {"aggregation": "sum"}},
    }
    for field in server_kv.ADDITIVE_ENGINE_FIELDS:
        fresh[field] = 7
    assert provider._stale_view(fresh, t_ns=1_500_000_000, clock_id="c") is None
    stale = provider._stale_view(fresh, t_ns=12_000_000_000, clock_id="c")
    assert stale is not None and stale["stale"] is True
    assert stale["status"] == "unknown"
    assert stale["stale_reason"]
    for field in server_kv.ADDITIVE_ENGINE_FIELDS:
        assert stale.get(field) is None, field
    assert stale["prefix_cache_queries_total"] is None
    assert stale["prefix_cache_hits_total"] is None
    assert stale["prefix_cache_hit_rate"] is None
    assert stale["prefix_cache_hit_rate_reason"]
    assert stale["gpu_count"] is None
    assert stale["field_aggregation"] == {}
    assert stale["expert_demand_n_known"] == 0
    assert stale["expert_demand_n_eligible"] == 0


def test_prometheus_dcgm_multi_gpu_explicit_aggregation_and_ratio_ambiguity():
    text = (
        "# TYPE DCGM_FI_DEV_GPU_TEMP gauge\n"
        'DCGM_FI_DEV_GPU_TEMP{gpu="0"} 60\n'
        'DCGM_FI_DEV_GPU_TEMP{gpu="1"} 70\n'
        "# TYPE DCGM_FI_DEV_POWER_USAGE gauge\n"
        'DCGM_FI_DEV_POWER_USAGE{gpu="0"} 200\n'
        'DCGM_FI_DEV_POWER_USAGE{gpu="1"} 100\n'
        "# TYPE DCGM_FI_DEV_GPU_UTIL gauge\n"
        'DCGM_FI_DEV_GPU_UTIL{gpu="1"} 50\n'
        'DCGM_FI_DEV_GPU_UTIL{gpu="0"} 90\n'
        "# TYPE DCGM_FI_DEV_FB_USED gauge\n"
        'DCGM_FI_DEV_FB_USED{gpu="0"} 1024\n'
        'DCGM_FI_DEV_FB_USED{gpu="1"} 2048\n'
        "# TYPE DCGM_FI_DEV_TOTAL_ENERGY_CONSUMPTION counter\n"
        'DCGM_FI_DEV_TOTAL_ENERGY_CONSUMPTION{gpu="0"} 1000\n'
        'DCGM_FI_DEV_TOTAL_ENERGY_CONSUMPTION{gpu="1"} 2000\n')
    out = server_kv.parse_prometheus_text(text)
    assert out["engine"] == "dcgm"
    assert out["gpu_count"] == 2
    # Temperature/util are aggregated by max (not summed to 130/140); power,
    # framebuffer and energy use explicit sum.
    assert out["gpu_temp_c"] == 70.0
    assert out["gpu_util_pct"] == 90.0
    assert out["gpu_power_w"] == 300.0
    assert out["gpu_framebuffer_used_bytes"] == (1024 + 2048) * 1048576
    assert out["gpu_energy_mj_total"] == pytest.approx(3000.0)
    agg = out["field_aggregation"]
    assert agg["gpu_temp_c"]["aggregation"] == "max"
    assert agg["gpu_temp_c"]["gpu_count"] == 2
    assert agg["gpu_util_pct"]["aggregation"] == "max"
    assert agg["gpu_power_w"]["aggregation"] == "sum"
    assert agg["gpu_energy_mj_total"]["aggregation"] == "sum"
    assert out["field_sources"]["gpu_temp_c"] == "DCGM_FI_DEV_GPU_TEMP"

    # Multiple series for a ratio are ambiguous: null + explicit reason, never
    # summed or averaged into a plausible-looking ratio.
    ratio_text = ("# TYPE vllm:gpu_cache_usage_perc gauge\n"
                  'vllm:gpu_cache_usage_perc{gpu="0"} 0.5\n'
                  'vllm:gpu_cache_usage_perc{gpu="1"} 0.7\n')
    ratio = server_kv.parse_prometheus_text(ratio_text)
    assert ratio["engine"] == "vllm"
    assert ratio["kv_cache_usage_ratio"] is None
    assert "ratio" in ratio["field_reasons"]["kv_cache_usage_ratio"].lower()
    assert "ambiguous" in ratio["field_reasons"]["kv_cache_usage_ratio"].lower()
    assert ratio["field_aggregation"]["kv_cache_usage_ratio"]["aggregation"] == "none"


def test_energy_per_output_token_excludes_excluded_turns_from_denominator():
    from betterbench import power
    doc = _csv_doc()
    doc["run"]["duration_s"] = 8.0
    doc["run"]["wall_start"] = 1000.0
    doc["run"]["wall_end"] = 1008.0
    doc["run"]["wall_offset_s"] = 0.0
    doc["run"]["wall_origin_monotonic_s"] = 0.0
    doc["power_energy"] = {"total": {"start": 1000.0, "end": 1008.0}}
    ok_turn = dict(doc["measurements"][0], completion_tokens=100,
                   prompt_tokens=50, status="ok", kind="productive",
                   excluded_from_aggregates=False, useful_turn=True,
                   quality_verified=True)
    excluded_turn = dict(ok_turn, agent_id="A2", session_id="S2",
                         completion_tokens=900, prompt_tokens=400,
                         excluded_from_aggregates=True,
                         excluded_reason="raw capability unsupported")
    doc["measurements"] = [ok_turn, excluded_turn]
    rows = []
    for i in range(9):
        rows.append(f"1970-01-01T00:16:{40 + i:02d}+00:00, 0, GPU-A, "
                    "95, 1800, 400.0, 60, 9000")
    series = power.parse_power_csv("\n".join(rows) + "\n")
    fair = fairness.fairness_summary(doc, power_series=series)
    assert fair["productive_completion_tokens"] == 100
    assert fair["gross_energy_j"] == pytest.approx(3200.0)
    assert fair["energy_per_output_token_j"] == pytest.approx(32.0)
    assert fair["energy_per_output_token_j_reason"] is None
    assert fair["energy_denominator"]["productive_completion_tokens"] == 100


def test_declared_outcome_end_to_end_trajectory_verification(monkeypatch):
    class Result:
        def __init__(self, *, text="42", prompt_tokens=32,
                     completion_tokens=8):
            self.ok = True
            self.error = None
            self.text = text
            self.timings = {"cache_n": 0, "prompt_n": 16,
                            "prompt_per_second": 1000.0,
                            "predicted_n": 8, "predicted_ms": 80.0}
            self.prompt_tokens = prompt_tokens
            self.completion_tokens = completion_tokens
            self.ttft_ms = 10.0
            self.wall_ms = 90.0
            self.finish_reason = "stop"

    def cfg_for(declaration):
        qcfg = {"enabled": True, "verifier": "declared_outcome"}
        if declaration is not None:
            qcfg["declared_outcome"] = declaration
        return dict(
            cx=1, blocks=["prose"], block_increment_tokens=24,
            initial_context_tokens=16, hard_limit_tokens=96,
            reserve_output_tokens=16, reserve_summary_tokens=12,
            requested_trigger_tokens=80, compact_to_tokens=16,
            max_cycles_per_agent=1, max_running=1, seed=7,
            turns_per_block=1, quality_probes=qcfg)

    state = {"text": "the answer is 42"}

    async def fake(endpoint, model, messages, **kw):
        return Result(text=state["text"],
                      prompt_tokens=max(1, sum(
                          len(str(m.get("content", ""))) for m in messages) // 4))

    monkeypatch.setattr(growing, "stream_chat", fake)

    doc = asyncio.run(asyncio.wait_for(trajectory.run_trajectory(
        "http://x", "m", **cfg_for({"expected_terms": ["42"]})), timeout=20))
    prod = [m for m in doc["measurements"] if m["kind"] == "productive"]
    assert prod
    for m in prod:
        assert m["outcome_check"]["status"] == "passed"
        assert m["outcome_check"]["matched_terms"] == ["42"]
        assert m["quality_verified"] is True
        assert m["useful_turn"] is True
        assert m["declared_task_key"]
    # Fairness pass^1 (single repetition) is null with reason, not fabricated.
    assert doc["fairness"]["pass_pow_k"] is None
    assert doc["fairness"]["pass_pow_k_groups"] == 0

    # Same turn with a wrong answer verifies as failed on real captured text.
    state["text"] = "the answer is 7"
    doc_fail = asyncio.run(asyncio.wait_for(trajectory.run_trajectory(
        "http://x", "m", **cfg_for({"expected_terms": ["42"]})), timeout=20))
    prod_fail = [m for m in doc_fail["measurements"]
                 if m["kind"] == "productive"]
    for m in prod_fail:
        assert m["outcome_check"]["status"] == "failed"
        assert "42" in m["outcome_check"]["missing_terms"]
        assert m["quality_verified"] is False
        assert m["useful_turn"] is False

    # No declaration -> no declared_task_key and no pass^k group.
    doc_none = asyncio.run(asyncio.wait_for(trajectory.run_trajectory(
        "http://x", "m", **cfg_for(None)), timeout=20))
    prod_none = [m for m in doc_none["measurements"]
                 if m["kind"] == "productive"]
    assert prod_none
    assert all(m.get("declared_task_key") is None for m in prod_none)
    assert all(not (m.get("outcome_check") or {}).get("declared")
               for m in prod_none)
    assert doc_none["fairness"]["pass_pow_k_groups"] == 0


def test_no_top_k_recomputes_profile_hash(server, tmp_path):
    profile = {
        "profile": "mini", "cx": 1, "blocks": ["prose"],
        "block_increment_tokens": 24, "initial_context_tokens": 16,
        "hard_limit_tokens": 96, "reserve_output_tokens": 16,
        "reserve_summary_tokens": 12, "requested_trigger_tokens": 80,
        "compact_to_tokens": 16, "max_cycles_per_agent": 1,
        "max_running": 1, "seed": 7, "turns_per_block": 1,
        "top_k": 20,
    }
    default_file = tmp_path / "traj-default.json"
    default_file.write_text(json.dumps(profile), encoding="utf-8")
    omitted = dict(profile)
    omitted["top_k"] = None
    omitted_file = tmp_path / "traj-omitted.json"
    omitted_file.write_text(json.dumps(omitted), encoding="utf-8")
    meta = tmp_path / "meta.json"
    meta.write_text(json.dumps({"max_running": 1}), encoding="utf-8")
    base = server(ttft_ms=1.0, itl_ms=0.0, tokens=4)

    def run_cfg(traj_path, name, extra=()):
        out = tmp_path / f"{name}.json"
        cli.main(["smart-run", "--endpoint", base, "--model", "mock",
                  "--trajectory", str(traj_path), "--server-meta", str(meta),
                  "--synthetic", "--no-html", "--out", str(out), *extra])
        return json.loads(out.read_text(encoding="utf-8"))

    doc_default = run_cfg(default_file, "default")
    doc_no_top_k = run_cfg(default_file, "no-top-k", ("--no-top-k",))
    doc_omitted = run_cfg(omitted_file, "omitted")
    h_default = doc_default["run"]["profile_hash"]
    h_no_top_k = doc_no_top_k["run"]["profile_hash"]
    h_omitted = doc_omitted["run"]["profile_hash"]
    assert h_default and h_no_top_k and h_omitted
    assert h_no_top_k != h_default
    # The hash after --no-top-k is the hash of the config with top_k omitted,
    # not the numeric-default hash.
    assert h_no_top_k == h_omitted
    assert "--no-top-k" in json.dumps(
        doc_no_top_k.get("request_compatibility") or {})

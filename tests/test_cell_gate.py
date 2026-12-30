"""BBA-4: warm-proof, replicates, CV gate, cascade (pure logic)."""
from __future__ import annotations

import math

import pytest

from betterbench.cell_gate import (
    ACCEPTANCE_MIN_REPLICATES,
    CV_ACCEPTANCE_MAX,
    CV_EARLY_STOP_MAX,
    ENGINE_PROCESS_WARM,
    ENGINE_UNKNOWN,
    MAX_SESSION_RESTARTS,
    PREFIX_COLD,
    PREFIX_INCREMENTAL,
    PREFIX_NOT_REUSED,
    PREFIX_UNKNOWN,
    SCREENING_MIN_REPLICATES,
    STATUS_ABORTED,
    STATUS_FAIL,
    STATUS_INCOMPLETE,
    STATUS_NOT_ATTEMPTED_UPSTREAM_INVALID,
    STATUS_NOT_SUPPLIED,
    STATUS_PASS,
    STATUS_SCREENING_PASS,
    STATUS_SMOKE_ONLY,
    STORAGE_UNKNOWN,
    STORAGE_VERIFIED_WARM,
    THERMAL_UNKNOWN,
    THERMAL_VERIFIED,
    WARMUP_MIN_PASSES,
    CascadeDecision,
    GateVariant,
    OsCacheEvidence,
    WarmupEvidence,
    cascade_stage_statuses,
    cell_status_after_retry_exhausted,
    classify_prefix_state,
    classify_storage_state,
    decide_after_stage_failure,
    evaluate_cv_gate,
    evaluate_warm_proof,
    median_diagnostic,
    sample_cv,
    should_stop_adaptive,
    variant_for_profile,
    warmup_rates_stable,
)


# --- CV (audit acceptance: hand example; ddof=1) ----------------------------

def test_cv_hand_example_ddof1():
    # Hand example: [100, 102, 98, 101, 99]
    # mean = 100
    # deviations = [0, 2, -2, 1, -1], squares = [0, 4, 4, 1, 1], sum = 10
    # sample variance (ddof=1) = 10 / 4 = 2.5
    # sample std = sqrt(2.5) = 1.5811388300841898
    # CV = 0.015811388300841896 (1.581%)
    res = sample_cv([100, 102, 98, 101, 99], metric="decode_rate")
    assert res.status == "ok"
    assert res.n == 5
    assert res.mean == pytest.approx(100.0)
    assert res.sample_std_ddof1 == pytest.approx(math.sqrt(2.5))
    assert res.cv == pytest.approx(math.sqrt(2.5) / 100.0)
    assert res.cv == pytest.approx(0.015811388300841896)


def test_cv_single_run_is_not_supplied():
    # Audit: "1 Run ergibt `not_supplied`"
    res = sample_cv([42.0], metric="decode_rate")
    assert res.status == STATUS_NOT_SUPPLIED
    assert res.n == 1
    assert res.mean == pytest.approx(42.0)
    assert res.sample_std_ddof1 is None
    assert res.cv is None


def test_cv_empty_is_not_supplied():
    res = sample_cv([], metric="prefill_rate")
    assert res.status == STATUS_NOT_SUPPLIED
    assert res.n == 0
    assert res.cv is None


# --- Prefix / warm proof ----------------------------------------------------

def test_prefix_rule_bba3():
    # BBA-3: S1 cold; S2+ incremental only when cache_n >= 0.95 * prev_prompt_tokens.
    assert classify_prefix_state(stage_index=0, cache_n=0, prev_prompt_tokens=None) == PREFIX_COLD
    assert classify_prefix_state(stage_index=1, cache_n=950, prev_prompt_tokens=1000) == PREFIX_INCREMENTAL
    assert classify_prefix_state(stage_index=1, cache_n=949, prev_prompt_tokens=1000) == PREFIX_NOT_REUSED
    assert classify_prefix_state(stage_index=1, cache_n=None, prev_prompt_tokens=1000) == PREFIX_UNKNOWN
    assert classify_prefix_state(stage_index=1, cache_n=950, prev_prompt_tokens=None) == PREFIX_UNKNOWN


def test_warmup_stability_5pct_boundary():
    # Audit [V]: last two warmup decode rates <=5% apart.
    ok, reason = warmup_rates_stable([80.0, 84.0], tolerance=0.05)  # 4/84 = 4.76%
    assert ok is True
    assert reason == "warmup_stable"
    ok2, reason2 = warmup_rates_stable([80.0, 85.0], tolerance=0.05)  # 5/85 = 5.88%
    assert ok2 is False
    assert reason2 == "warmup_not_stable"
    ok3, _ = warmup_rates_stable([100.0, 95.0], tolerance=0.05)  # 5/100 = 5% exactly
    assert ok3 is True


def test_pagecache_alone_not_warm():
    # Audit: "ARC/Pagecache allein nie warm -> Zelle 'unknown thermal state', nicht in Warm-Headline"
    os_cache = OsCacheEvidence(
        arc_pre_gib=1.0, arc_post_warmup_gib=10.0,
        pagecache_pre_gib=2.0, pagecache_post_warmup_gib=20.0,
    )
    # Storage evidence is present but engine proof is missing.
    wp = evaluate_warm_proof(
        warmup=WarmupEvidence(warmup_passes=0, warmup_decode_rates=(), engine_pid=None, engine_start_time=None),
        stage_index=0,
        cache_n=0,
        prev_prompt_tokens=None,
        os_cache=os_cache,
    )
    assert wp.storage_state == STORAGE_VERIFIED_WARM
    assert wp.engine_state == ENGINE_UNKNOWN
    assert wp.thermal_label == THERMAL_UNKNOWN
    assert wp.headline_eligible is False
    assert "engine_instance_id_missing" in wp.issues


def test_missing_os_cache_unknown_storage():
    wp = evaluate_warm_proof(
        warmup=WarmupEvidence(warmup_passes=3, warmup_decode_rates=(100.0, 101.0), engine_pid=123, engine_start_time="2026-12-30T10:00:00Z"),
        stage_index=0,
        cache_n=0,
        prev_prompt_tokens=None,
        os_cache=None,
    )
    assert wp.storage_state == STORAGE_UNKNOWN
    assert wp.thermal_label == THERMAL_UNKNOWN
    assert wp.headline_eligible is False
    assert "storage_state_unknown" in wp.issues


def test_full_warm_proof_verified():
    os_cache = OsCacheEvidence(arc_pre_gib=1.0, arc_post_warmup_gib=10.0,
                               pagecache_pre_gib=2.0, pagecache_post_warmup_gib=20.0)
    wp = evaluate_warm_proof(
        warmup=WarmupEvidence(warmup_passes=2, warmup_decode_rates=(100.0, 102.0),
                              engine_pid=4242, engine_start_time="2026-12-30T10:00:00Z"),
        stage_index=1,
        cache_n=960,
        prev_prompt_tokens=1000,
        os_cache=os_cache,
    )
    assert wp.engine_state == ENGINE_PROCESS_WARM
    assert wp.engine_instance_id == "pid:4242@2026-12-30T10:00:00Z"
    assert wp.warmup_stable is True
    assert wp.prefix_state == PREFIX_INCREMENTAL
    assert wp.storage_state == STORAGE_VERIFIED_WARM
    assert wp.thermal_label == THERMAL_VERIFIED
    assert wp.headline_eligible is True
    assert wp.issues == ()


def test_warm_proof_engine_missing_id_unknown():
    wp = evaluate_warm_proof(
        warmup=WarmupEvidence(warmup_passes=3, warmup_decode_rates=(100.0, 101.0)),
        stage_index=0,
        cache_n=0,
        os_cache=OsCacheEvidence(1.0, 2.0, 3.0, 4.0),
    )
    assert wp.engine_state == ENGINE_UNKNOWN
    assert wp.headline_eligible is False


def test_warm_proof_too_few_warmup_passes_unknown():
    wp = evaluate_warm_proof(
        warmup=WarmupEvidence(warmup_passes=1, warmup_decode_rates=(100.0,),
                              engine_pid=1, engine_start_time="t"),
        stage_index=0,
        cache_n=0,
        os_cache=OsCacheEvidence(1.0, 2.0, 3.0, 4.0),
    )
    assert wp.engine_state == ENGINE_UNKNOWN
    assert "warmup_passes_insufficient" in wp.issues
    assert wp.headline_eligible is False


def test_warm_proof_unstable_warmup_not_stable():
    wp = evaluate_warm_proof(
        warmup=WarmupEvidence(warmup_passes=2, warmup_decode_rates=(100.0, 120.0),
                              engine_pid=1, engine_start_time="t"),
        stage_index=0,
        cache_n=0,
        os_cache=OsCacheEvidence(1.0, 2.0, 3.0, 4.0),
    )
    assert wp.engine_state == ENGINE_UNKNOWN
    assert wp.warmup_stable is False
    assert "warmup_not_stable" in wp.issues
    assert wp.headline_eligible is False


# --- CV gate / variant / adaptive -------------------------------------------

def test_mixed_prefix_states_refused():
    # Audit: "gemischte Prefix-Zustände abgelehnt"
    gate = evaluate_cv_gate(
        decode_rates=[100, 101, 99],
        prefill_rates=[500, 505, 495],
        prefix_states=[PREFIX_INCREMENTAL, PREFIX_COLD, PREFIX_INCREMENTAL],
        variant=GateVariant.ACCEPTANCE_B,
        replicates_min=3,
        replicates_max=5,
    )
    assert gate.status == STATUS_FAIL
    assert gate.prefix_states_uniform is False
    assert gate.prefix_state == "mixed"
    assert "mixed_prefix_states_refused" in gate.reasons
    assert gate.acceptance_eligible is False


def test_single_run_variant_a_smoke_only():
    # Audit: "1 Run ergibt `not_supplied`" / Variant A "CV not_supplied, nur Smoke"
    gate = evaluate_cv_gate(
        decode_rates=[100.0],
        prefill_rates=[500.0],
        prefix_states=[PREFIX_INCREMENTAL],
        variant=GateVariant.SMOKE_A,
        replicates_min=1,
        replicates_max=1,
    )
    assert gate.status == STATUS_NOT_SUPPLIED
    assert gate.variant == GateVariant.SMOKE_A.value
    assert gate.decode_cv.status == STATUS_NOT_SUPPLIED
    assert gate.prefill_cv.status == STATUS_NOT_SUPPLIED
    assert gate.acceptance_eligible is False
    assert gate.can_stop_early is False


def test_replicates_max_1_auto_selects_variant_a():
    # Hy41/BBA-2: replicates_max=1 must automatically select Variant A and never
    # silently pretend acceptance.
    assert variant_for_profile(1, 1) == GateVariant.SMOKE_A
    gate = evaluate_cv_gate(
        decode_rates=[100.0],
        prefill_rates=[500.0],
        prefix_states=[PREFIX_COLD],
        variant=variant_for_profile(1, 1),
        replicates_min=1,
        replicates_max=1,
    )
    assert gate.status == STATUS_NOT_SUPPLIED
    assert gate.acceptance_eligible is False


def test_explicit_acceptance_cannot_override_single_run():
    # Hy41: override/explicit field must not silently pretend acceptance.
    gate = evaluate_cv_gate(
        decode_rates=[100.0],
        prefill_rates=[500.0],
        prefix_states=[PREFIX_COLD],
        variant=GateVariant.ACCEPTANCE_B,  # explicit ask
        replicates_min=1,
        replicates_max=1,  # but only 1 run possible
    )
    assert gate.status == STATUS_NOT_SUPPLIED
    assert gate.acceptance_eligible is False
    assert gate.decode_cv.status == STATUS_NOT_SUPPLIED


def test_three_stable_runs_are_screening_pass_not_pass():
    # Audit: "3 stabile Runs ergeben `screening_pass`"
    # Both CVs well below 2.5%.
    gate = evaluate_cv_gate(
        decode_rates=[100.0, 101.0, 99.0],   # CV 1%
        prefill_rates=[500.0, 502.0, 498.0], # CV ~0.4%
        prefix_states=[PREFIX_INCREMENTAL] * 3,
        variant=GateVariant.ACCEPTANCE_B,
        replicates_min=3,
        replicates_max=5,
        completed_rounds=3,
    )
    assert gate.status == STATUS_SCREENING_PASS
    assert gate.can_stop_early is True
    assert gate.acceptance_eligible is False
    assert gate.replicates_used == 3
    assert gate.decode_cv.cv is not None and gate.decode_cv.cv <= CV_EARLY_STOP_MAX
    assert gate.prefill_cv.cv is not None and gate.prefill_cv.cv <= CV_EARLY_STOP_MAX


def test_five_runs_acceptance_pass():
    gate = evaluate_cv_gate(
        decode_rates=[100.0, 102.0, 98.0, 101.0, 99.0],   # CV 1.581%
        prefill_rates=[500.0, 505.0, 495.0, 502.0, 498.0], # CV ~0.76%
        prefix_states=[PREFIX_INCREMENTAL] * 5,
        variant=GateVariant.ACCEPTANCE_B,
        replicates_min=5,
        replicates_max=5,
        completed_rounds=5,
    )
    assert gate.status == STATUS_PASS
    assert gate.acceptance_eligible is True
    assert gate.can_stop_early is False


def test_four_stable_runs_still_screening_not_acceptance():
    # stop before 5 only when both CV <= 2.5%; but still not acceptance.
    gate = evaluate_cv_gate(
        decode_rates=[100.0, 101.0, 99.0, 100.0],
        prefill_rates=[500.0, 501.0, 499.0, 500.0],
        prefix_states=[PREFIX_INCREMENTAL] * 4,
        variant=GateVariant.ACCEPTANCE_B,
        replicates_min=3,
        replicates_max=5,
        completed_rounds=4,
    )
    assert gate.status == STATUS_SCREENING_PASS
    assert gate.acceptance_eligible is False
    assert gate.can_stop_early is True


def test_unstable_at_max_replicates_fails():
    gate = evaluate_cv_gate(
        decode_rates=[100.0, 130.0, 70.0, 140.0, 60.0],  # very unstable
        prefill_rates=[500.0, 500.0, 500.0, 500.0, 500.0],
        prefix_states=[PREFIX_COLD] * 5,
        variant=GateVariant.ACCEPTANCE_B,
        replicates_min=5,
        replicates_max=5,
        completed_rounds=5,
    )
    assert gate.status == STATUS_FAIL
    assert gate.acceptance_eligible is False
    assert gate.decode_cv.cv is not None and gate.decode_cv.cv > CV_ACCEPTANCE_MAX


def test_needs_more_replicates_when_not_stable_yet():
    # 3 runs but CV too high for early stop and max not reached.
    gate = evaluate_cv_gate(
        decode_rates=[100.0, 110.0, 90.0],  # CV 10%
        prefill_rates=[500.0, 505.0, 495.0],
        prefix_states=[PREFIX_INCREMENTAL] * 3,
        variant=GateVariant.ACCEPTANCE_B,
        replicates_min=3,
        replicates_max=5,
        completed_rounds=3,
    )
    assert gate.status == STATUS_INCOMPLETE
    assert gate.can_stop_early is False
    assert "more_replicates_needed" in gate.reasons


def test_should_stop_adaptive_rules():
    # screening pass after 3 complete rounds, min=3 => can stop.
    gate = evaluate_cv_gate(
        decode_rates=[100.0, 101.0, 99.0],
        prefill_rates=[500.0, 502.0, 498.0],
        prefix_states=[PREFIX_INCREMENTAL] * 3,
        variant=GateVariant.ACCEPTANCE_B,
        replicates_min=3, replicates_max=5, completed_rounds=3,
    )
    assert should_stop_adaptive(gate, completed_rounds=3, replicates_min=3, replicates_max=5) is True
    # below min: no stop.
    gate2 = evaluate_cv_gate(
        decode_rates=[100.0, 101.0],
        prefill_rates=[500.0, 502.0],
        prefix_states=[PREFIX_INCREMENTAL] * 2,
        variant=GateVariant.ACCEPTANCE_B,
        replicates_min=3, replicates_max=5, completed_rounds=2,
    )
    assert should_stop_adaptive(gate2, completed_rounds=2, replicates_min=3, replicates_max=5) is False


# --- Cascade / restart / abort ----------------------------------------------

def test_failure_in_s2_marks_s3_plus_not_attempted():
    # Audit: "Fehler in S2 markiert S3+"
    stages = ["S1", "S2", "S3", "S4"]
    out = cascade_stage_statuses(stages, failed_stage="S2", failure_status=STATUS_FAIL)
    assert out["S2"] == STATUS_FAIL
    assert out["S3"] == STATUS_NOT_ATTEMPTED_UPSTREAM_INVALID
    assert out["S4"] == STATUS_NOT_ATTEMPTED_UPSTREAM_INVALID
    assert "S1" not in out  # lower stages unchanged by this helper


def test_cascade_unknown_stage_raises():
    with pytest.raises(ValueError):
        cascade_stage_statuses(["S1", "S2"], failed_stage="S9")


def test_restart_only_once():
    # Audit: "Wiederholung höchstens einmal" / "max 1x mit neuer Nonce ab S1"
    d0 = decide_after_stage_failure(
        stages=["S1", "S2", "S3"], failed_stage="S2", attempt_index=0)
    assert d0.repeat_session is True
    assert d0.new_nonce_required is True
    assert d0.restart_from_stage == "S1"
    assert d0.aborted is False
    assert "repeat_session_from_s1" in d0.reasons

    d1 = decide_after_stage_failure(
        stages=["S1", "S2", "S3"], failed_stage="S2", attempt_index=1)
    assert d1.repeat_session is False
    assert d1.new_nonce_required is False
    assert d1.aborted is False
    assert d1.status == STATUS_INCOMPLETE
    assert "retry_budget_exhausted" in d1.reasons


def test_engine_crash_aborts_run():
    # Audit: "Nach Engine-Absturz stoppt der Lauf mit Status `aborted`."
    d = decide_after_stage_failure(
        stages=["S1", "S2"], failed_stage="S1", attempt_index=0, engine_crash=True)
    assert d.aborted is True
    assert d.status == STATUS_ABORTED
    assert d.repeat_session is False
    assert "engine_crash_abort_run" in d.reasons


def test_restart_detected_repeats_from_s1():
    # Audit: "Neustart erkannt: Session beenden, Warmup wiederholen, neue Session ab S1."
    d = decide_after_stage_failure(
        stages=["S1", "S2", "S3"], failed_stage="S2", attempt_index=0, restart_detected=True)
    assert d.repeat_session is True
    assert d.restart_from_stage == "S1"
    assert d.new_nonce_required is True
    assert "engine_restart_detected" in d.reasons


def test_restart_detected_but_retry_budget_exhausted():
    d = decide_after_stage_failure(
        stages=["S1", "S2"], failed_stage="S1", attempt_index=1, restart_detected=True)
    assert d.repeat_session is False
    assert d.status == STATUS_INCOMPLETE
    assert d.aborted is False


def test_incomplete_cell_after_retry_exhausted():
    # Audit: "Fehlt danach ein Replikat, ist die Zelle `incomplete`; der Median der übrigen ist nur diagnostisch."
    assert cell_status_after_retry_exhausted(complete_replicates=4, expected_replicates=5) == STATUS_INCOMPLETE
    assert cell_status_after_retry_exhausted(complete_replicates=0, expected_replicates=5) == STATUS_INCOMPLETE
    assert median_diagnostic([10.0, 12.0, 11.0, None, 13.0]) == pytest.approx(11.5)
    assert median_diagnostic([]) is None


def test_warm_proof_restart_detected():
    wp = evaluate_warm_proof(
        warmup=WarmupEvidence(warmup_passes=2, warmup_decode_rates=(100.0, 101.0),
                              engine_pid=7, engine_start_time="t", restart_detected=True),
        stage_index=1,
        cache_n=960,
        prev_prompt_tokens=1000,
        os_cache=OsCacheEvidence(1.0, 2.0, 3.0, 4.0),
    )
    assert wp.engine_state == ENGINE_UNKNOWN
    assert "engine_restart_detected" in wp.issues
    assert wp.headline_eligible is False


def test_explicit_smoke_variant_forces_smoke_even_if_max_gt1():
    # Explicit override field/param: caller can force smoke A.
    assert variant_for_profile(5, 5, explicit_variant=GateVariant.SMOKE_A) == GateVariant.SMOKE_A
    gate = evaluate_cv_gate(
        decode_rates=[100.0, 101.0, 99.0, 100.0, 100.0],
        prefill_rates=[500.0, 500.0, 500.0, 500.0, 500.0],
        prefix_states=[PREFIX_INCREMENTAL] * 5,
        variant=GateVariant.SMOKE_A,
        replicates_min=5,
        replicates_max=5,
    )
    assert gate.status == STATUS_NOT_SUPPLIED
    assert gate.acceptance_eligible is False


def test_cv_boundary_2_5_percent_allows_early_stop():
    # Exactly 2.5% CV should be treated as <= 2.5% (boundary).
    # Construct values with known CV = 0.025.
    # mean=100, std=2.5 => cv=0.025. values [100, 102.5, 97.5] -> mean 100, std sqrt((0+6.25+6.25)/2)=2.5
    gate = evaluate_cv_gate(
        decode_rates=[100.0, 102.5, 97.5],
        prefill_rates=[100.0, 102.5, 97.5],
        prefix_states=[PREFIX_INCREMENTAL] * 3,
        variant=GateVariant.ACCEPTANCE_B,
        replicates_min=3,
        replicates_max=5,
        completed_rounds=3,
    )
    assert gate.decode_cv.cv == pytest.approx(0.025)
    assert gate.status == STATUS_SCREENING_PASS
    assert gate.can_stop_early is True


def test_uniform_not_reused_prefix_is_not_mixed_but_not_warm_headline():
    # mixed? no - uniform. But warm proof would show not_reused.
    gate = evaluate_cv_gate(
        decode_rates=[100.0, 101.0, 99.0, 100.0, 100.0],
        prefill_rates=[500.0, 501.0, 499.0, 500.0, 500.0],
        prefix_states=[PREFIX_NOT_REUSED] * 5,
        variant=GateVariant.ACCEPTANCE_B,
        replicates_min=5,
        replicates_max=5,
    )
    assert gate.prefix_states_uniform is True
    assert gate.status == STATUS_PASS  # CV is fine; prefix quality is separate concern
    wp = evaluate_warm_proof(
        warmup=WarmupEvidence(warmup_passes=2, warmup_decode_rates=(100.0, 101.0), engine_pid=1, engine_start_time="t"),
        stage_index=1, cache_n=100, prev_prompt_tokens=1000,
        os_cache=OsCacheEvidence(1, 2, 3, 4),
    )
    assert wp.prefix_state == PREFIX_NOT_REUSED
    assert wp.headline_eligible is False
    assert "prefix_not_reused" in wp.issues

# --- BBA-4 fix hardening (Hy41 review follow-up) ----------------------------

def test_s1_prefix_cold_only_when_cache_n_zero():
    # Aligned with growing.py: S1 cold only when cache_n == 0; missing/non-zero is unknown.
    assert classify_prefix_state(stage_index=0, cache_n=0, prev_prompt_tokens=None) == PREFIX_COLD
    assert classify_prefix_state(stage_index=0, cache_n=None, prev_prompt_tokens=None) == PREFIX_UNKNOWN
    assert classify_prefix_state(stage_index=0, cache_n=128, prev_prompt_tokens=None) == PREFIX_UNKNOWN


def test_opaque_engine_instance_id_without_pid_start_time_not_warm():
    # Opaque session/run ID without pid@start_time evidence must not become warm_verified.
    wp = evaluate_warm_proof(
        warmup=WarmupEvidence(
            warmup_passes=2,
            warmup_decode_rates=(100.0, 101.0),
            engine_instance_id="session-abc-123",  # no pid@start_time proof
        ),
        stage_index=0,
        cache_n=0,
        os_cache=OsCacheEvidence(1.0, 2.0, 3.0, 4.0),
    )
    assert wp.engine_state == ENGINE_UNKNOWN
    assert wp.engine_instance_id is None
    assert "engine_instance_id_missing" in wp.issues
    assert wp.headline_eligible is False
    assert wp.thermal_label == THERMAL_UNKNOWN


def test_engine_instance_id_with_pid_start_time_format_is_accepted():
    wp = evaluate_warm_proof(
        warmup=WarmupEvidence(
            warmup_passes=2,
            warmup_decode_rates=(100.0, 101.0),
            engine_instance_id="pid:123@2026-12-30T10:00:00Z",
        ),
        stage_index=0,
        cache_n=0,
        os_cache=OsCacheEvidence(1.0, 2.0, 3.0, 4.0),
    )
    assert wp.engine_state == ENGINE_PROCESS_WARM
    assert wp.engine_instance_id == "pid:123@2026-12-30T10:00:00Z"
    assert wp.headline_eligible is True


def test_override_acceptance_min_replicates_1_cannot_pass():
    # Attack: 2 stable runs with acceptance_min_replicates=1 would pass without floor.
    gate = evaluate_cv_gate(
        decode_rates=[100.0, 100.5],
        prefill_rates=[500.0, 500.5],
        prefix_states=[PREFIX_INCREMENTAL] * 2,
        variant=GateVariant.ACCEPTANCE_B,
        replicates_min=1,
        replicates_max=5,
        completed_rounds=2,
        acceptance_min_replicates=1,  # attempted override
    )
    assert gate.status != STATUS_PASS
    assert gate.status == STATUS_INCOMPLETE  # n=2 < floored 5; too few for screening_pass
    assert gate.acceptance_eligible is False
    assert "acceptance_min_replicates_floor_enforced" in gate.reasons


def test_override_cv_acceptance_max_50pct_clamped_no_pass():
    # Attack: CV ~10% would pass with 50% ceiling; audit ceiling clamps to 5%.
    gate = evaluate_cv_gate(
        decode_rates=[100.0, 115.0, 85.0, 110.0, 90.0],  # CV ~13%, above 5%
        prefill_rates=[500.0, 500.0, 500.0, 500.0, 500.0],
        prefix_states=[PREFIX_INCREMENTAL] * 5,
        variant=GateVariant.ACCEPTANCE_B,
        replicates_min=5,
        replicates_max=5,
        completed_rounds=5,
        cv_acceptance_max=0.50,  # attempted 50% override
    )
    assert gate.status == STATUS_FAIL
    assert gate.acceptance_eligible is False
    assert "cv_acceptance_max_above_audit_ceiling_clamped" in gate.reasons


def test_override_cv_early_stop_max_50pct_clamped_no_screening():
    # Attack: unstable CV would get early screening_pass with loose early-stop limit.
    gate = evaluate_cv_gate(
        decode_rates=[100.0, 110.0, 90.0],  # CV 10% > 2.5%
        prefill_rates=[500.0, 520.0, 480.0],  # CV 4% > 2.5%
        prefix_states=[PREFIX_INCREMENTAL] * 3,
        variant=GateVariant.ACCEPTANCE_B,
        replicates_min=3,
        replicates_max=5,
        completed_rounds=3,
        cv_early_stop_max=0.50,  # attempted override
    )
    assert gate.status != STATUS_SCREENING_PASS
    assert gate.status == STATUS_INCOMPLETE  # not stable enough for early stop, can continue
    assert gate.can_stop_early is False
    assert "cv_early_stop_max_above_audit_ceiling_clamped" in gate.reasons


def test_completed_rounds_too_low_blocks_pass_and_screening():
    # 5 stable runs present, but completed_rounds claims only 2 complete rounds.
    gate = evaluate_cv_gate(
        decode_rates=[100.0, 101.0, 99.0, 100.0, 100.0],
        prefill_rates=[500.0, 501.0, 499.0, 500.0, 500.0],
        prefix_states=[PREFIX_INCREMENTAL] * 5,
        variant=GateVariant.ACCEPTANCE_B,
        replicates_min=5,
        replicates_max=5,
        completed_rounds=2,  # too low / inconsistent
    )
    assert gate.status == STATUS_INCOMPLETE
    assert gate.acceptance_eligible is False
    assert gate.can_stop_early is False
    assert "incomplete_replicate_round" in gate.reasons
    assert "gate_blocked_incomplete_round" in gate.reasons


def test_should_stop_adaptive_rejects_incomplete_rounds():
    gate = evaluate_cv_gate(
        decode_rates=[100.0, 101.0, 99.0, 100.0, 100.0],
        prefill_rates=[500.0, 501.0, 499.0, 500.0, 500.0],
        prefix_states=[PREFIX_INCREMENTAL] * 5,
        variant=GateVariant.ACCEPTANCE_B,
        replicates_min=5,
        replicates_max=5,
        completed_rounds=5,
    )
    assert gate.status == STATUS_PASS
    # But caller claims only 2 completed rounds -> must not stop.
    assert should_stop_adaptive(gate, completed_rounds=2, replicates_min=5, replicates_max=5) is False
    assert should_stop_adaptive(gate, completed_rounds=5, replicates_min=5, replicates_max=5) is True


def test_gate_result_carries_attempt_and_diagnostic_fields():
    gate = evaluate_cv_gate(
        decode_rates=[100.0, 110.0, 90.0],
        prefill_rates=[500.0, 505.0, 495.0],
        prefix_states=[PREFIX_INCREMENTAL] * 3,
        variant=GateVariant.ACCEPTANCE_B,
        replicates_min=3,
        replicates_max=5,
        completed_rounds=3,
        attempt_index=1,
        attempt_nonces=("nonce-a", "nonce-b"),
        diagnostic_median=100.0,
    )
    assert gate.attempt_index == 1
    assert gate.attempt_nonces == ("nonce-a", "nonce-b")
    assert gate.diagnostic_median == pytest.approx(100.0)
    assert gate.diagnostic_median_only is True  # incomplete => median only diagnostic
    assert gate.status == STATUS_INCOMPLETE


def test_cascade_decision_carries_attempt_fields():
    d = decide_after_stage_failure(
        stages=["S1", "S2", "S3"], failed_stage="S2", attempt_index=0,
        attempt_nonces=("nonce-a",))
    # attempt_index reflects the attempt that failed (caller-owned); decision carries it through.
    assert d.attempt_index == 0
    assert d.attempt_nonces == ("nonce-a",)

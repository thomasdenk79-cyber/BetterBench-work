"""BBA-4 warm-proof, replicates, CV gate and cascade decisions.

Pure logic only (no I/O, no GPU, no new statistics library). The growing loop
(BBA-3, other worktree) is expected to call these functions; this module is
importable standalone and does not depend on growing.py.

Audit source of truth:
  bundles/memory/betterbench-acceleration-audit-opus.md §BBA-4 (Z.396-438).
[V] thresholds are named constants with the audit reference; do not hide them.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Mapping, Sequence

# --- [V] audit thresholds (BBA-4 / BBA-3) ------------------------------------
# BBA-4: "Letzte zwei Warmup-Decode-Raten höchstens 5 % auseinander [V]"
WARMUP_DECODE_RATE_TOLERANCE = 0.05
# BBA-4: "mindestens 2 Warmup-Pässe"
WARMUP_MIN_PASSES = 2
# BBA-4: "CV ≤ 5 %" (Variant B / Acceptance)
CV_ACCEPTANCE_MAX = 0.05
# BBA-4: "Stopp vor 5 nur, wenn beide CV ≤ 2,5 %"
CV_EARLY_STOP_MAX = 0.025
# BBA-4: "3 Runs = screening_pass nicht pass, Acceptance immer >=5"
SCREENING_MIN_REPLICATES = 3
ACCEPTANCE_MIN_REPLICATES = 5
# BBA-3 [V], referenced by BBA-4 ("Prefix/KV: cache_n-Regel aus BBA-3"):
# incremental only when cache_n >= 0.95 * prompt_tokens of previous stage.
PREFIX_REUSE_RATIO_MIN = 0.95
# BBA-4: "Session max 1x mit neuer Nonce ab S1 wiederholt"
MAX_SESSION_RESTARTS = 1

# BBA-1 / BBA-4 state vocabularies (kept as strings for JSON friendliness).
ENGINE_FIRST_AFTER_LOAD = "first_after_load"
ENGINE_PROCESS_WARM = "process_warm"
ENGINE_UNKNOWN = "unknown"

PREFIX_COLD = "cold"
PREFIX_INCREMENTAL = "incremental"
PREFIX_NOT_REUSED = "not_reused"
PREFIX_UNKNOWN = "unknown"

STORAGE_VERIFIED_WARM = "verified_warm"
STORAGE_UNVERIFIED = "unverified"
STORAGE_UNKNOWN = "unknown"

# Cell/gate outcome labels (BBA-4).
STATUS_PASS = "pass"
STATUS_SCREENING_PASS = "screening_pass"
STATUS_SMOKE_ONLY = "smoke_only"          # Variant A: CV not_supplied, smoke only
STATUS_NOT_SUPPLIED = "not_supplied"        # CV not supplied (1 run / no data)
STATUS_FAIL = "fail"
STATUS_INCOMPLETE = "incomplete"
STATUS_NOT_ATTEMPTED_UPSTREAM_INVALID = "not_attempted_upstream_invalid"
STATUS_ABORTED = "aborted"

# Warm-proof headline label (BBA-4): missing evidence => not in warm headline.
THERMAL_UNKNOWN = "unknown thermal state"
THERMAL_VERIFIED = "warm_verified"


class GateVariant(str, Enum):
    """BBA-4 CV-gate variants.

    SMOKE_A: 1 run, CV not_supplied, only smoke (never acceptance).
    ACCEPTANCE_B: >=5 runs for acceptance, CV <= 5%.
    """

    SMOKE_A = "smoke_a"
    ACCEPTANCE_B = "acceptance_b"


@dataclass(frozen=True)
class WarmupEvidence:
    """Warmup observation needed for the engine/stability proof."""

    warmup_passes: int
    # Decode rates for warmup passes in order (tokens/s or equivalent). The last
    # two are compared for Einschwingen.
    warmup_decode_rates: tuple[float, ...] = ()
    # Engine instance identity from server adapter: (pid, start_time) or an
    # opaque stable id string. Both parts required for the PID+starttime proof.
    engine_instance_id: str | None = None
    engine_pid: int | None = None
    engine_start_time: str | None = None
    # True when this session/run detected an engine restart.
    restart_detected: bool = False


@dataclass(frozen=True)
class OsCacheEvidence:
    """OS-cache evidence from server adapter (ARC/pagecache pre/post warmup)."""

    arc_pre_gib: float | None = None
    arc_post_warmup_gib: float | None = None
    pagecache_pre_gib: float | None = None
    pagecache_post_warmup_gib: float | None = None


@dataclass(frozen=True)
class WarmProof:
    """Result of warm-proof evaluation for one stage/cell context."""

    engine_state: str
    engine_instance_id: str | None
    warmup_stable: bool
    warmup_reason: str
    prefix_state: str
    storage_state: str
    thermal_label: str
    headline_eligible: bool
    issues: tuple[str, ...] = ()


@dataclass(frozen=True)
class CVResult:
    """CV computation for one metric over one replicate set."""

    metric: str
    n: int
    mean: float | None
    sample_std_ddof1: float | None
    cv: float | None  # relative, e.g. 0.03 == 3%
    status: str        # ok / not_supplied / undefined


@dataclass(frozen=True)
class CellGateResult:
    """Decision for one cell (one stage x category x peer_group)."""

    status: str
    variant: str
    replicates_used: int
    replicates_min: int
    replicates_max: int
    prefix_state: str
    prefix_states_uniform: bool
    decode_cv: CVResult | None
    prefill_cv: CVResult | None
    can_stop_early: bool
    acceptance_eligible: bool
    headline_eligible: bool
    thermal_label: str
    reasons: tuple[str, ...] = ()
    # BBA-4 doc fields (free-form result metadata; not smart_schema enums).
    attempt_index: int | None = None
    attempt_nonces: tuple[str, ...] = ()
    diagnostic_median: float | None = None
    diagnostic_median_only: bool = False


@dataclass(frozen=True)
class CascadeDecision:
    """Cascade decision for a stage inside a session."""

    status: str
    repeat_session: bool
    restart_from_stage: int | None
    new_nonce_required: bool
    aborted: bool
    reasons: tuple[str, ...] = ()
    # BBA-4 doc fields (both attempts/nonces must be visible in caller record).
    attempt_index: int | None = None
    attempt_nonces: tuple[str, ...] = ()


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def _mean(values: Sequence[float]) -> float:
    return sum(values) / len(values)


def _parse_pid_start_instance_id(value: str) -> tuple[int, str] | None:
    """Parse required engine identity evidence: pid:<pid>@<start_time>.

    Audit BBA-4: "Gleiche Instanz-ID (PID plus Startzeit aus dem Server-Adapter)".
    Opaque session/run IDs without this proof are rejected so they cannot be
    reported as warm_verified.
    """
    if not value.startswith("pid:"):
        return None
    rest = value[4:]
    pid_str, sep, start = rest.partition("@")
    if sep != "@" or not start.strip():
        return None
    if not pid_str.isdigit():
        return None
    pid = int(pid_str)
    if pid <= 0:
        return None
    return pid, start.strip()


def sample_cv(values: Sequence[Any], *, metric: str = "metric") -> CVResult:
    """Sample CV (ddof=1) over replicate values of the same cell.

    Audit BBA-4: "Stichproben-CV (ddof=1) über Replikate derselben Zelle".
    No new statistics library; pure Python/math.
    """
    nums: list[float] = []
    for v in values:
        if _is_number(v):
            nums.append(float(v))
    n = len(nums)
    if n == 0:
        return CVResult(metric=metric, n=0, mean=None, sample_std_ddof1=None, cv=None,
                        status=STATUS_NOT_SUPPLIED)
    if n == 1:
        # Audit BBA-4: "1 Run = not_supplied" (CV not meaningful).
        return CVResult(metric=metric, n=1, mean=nums[0], sample_std_ddof1=None, cv=None,
                        status=STATUS_NOT_SUPPLIED)
    mu = _mean(nums)
    # ddof=1 sample variance
    var = sum((x - mu) ** 2 for x in nums) / (n - 1)
    std = math.sqrt(var)
    if mu == 0.0:
        # CV undefined when mean is zero; treat as not_supplied/undefined rather
        # than inventing a number.
        return CVResult(metric=metric, n=n, mean=mu, sample_std_ddof1=std, cv=None,
                        status="undefined")
    return CVResult(metric=metric, n=n, mean=mu, sample_std_ddof1=std, cv=std / abs(mu),
                    status="ok")


def resolve_engine_instance_id(evidence: WarmupEvidence) -> str | None:
    """Return a stable engine instance id or None when proof is missing.

    Audit BBA-4: "Gleiche Instanz-ID (PID plus Startzeit aus dem Server-Adapter)".
    An opaque string is accepted only when it carries parseable PID+start_time
    evidence (format pid:<pid>@<start_time>); plain session/run IDs are rejected.
    """
    pid = evidence.engine_pid
    start = evidence.engine_start_time
    if isinstance(pid, int) and not isinstance(pid, bool) and pid > 0 and isinstance(start, str) and start.strip():
        return f"pid:{pid}@{start.strip()}"
    raw = evidence.engine_instance_id
    if isinstance(raw, str) and raw.strip():
        candidate = raw.strip()
        if _parse_pid_start_instance_id(candidate) is not None:
            return candidate
    return None


def warmup_rates_stable(
    rates: Sequence[Any],
    *,
    tolerance: float = WARMUP_DECODE_RATE_TOLERANCE,
    min_passes: int = WARMUP_MIN_PASSES,
) -> tuple[bool, str]:
    """Check Einschwingen: last two warmup decode rates <= tolerance apart.

    Audit BBA-4 [V]: "Letzte zwei Warmup-Decode-Raten höchstens 5 % auseinander
    [V] sonst warmup_not_stable".
    """
    nums = [float(r) for r in rates if _is_number(r)]
    if len(nums) < min_passes:
        return False, "warmup_not_stable"
    if len(nums) < 2:
        return False, "warmup_not_stable"
    a, b = nums[-2], nums[-1]
    denom = max(abs(a), abs(b))
    if denom == 0.0:
        # Both zero: not a stable positive decode rate.
        return False, "warmup_not_stable"
    delta = abs(a - b) / denom
    if delta <= tolerance:
        return True, "warmup_stable"
    return False, "warmup_not_stable"


def classify_engine_state(
    evidence: WarmupEvidence,
    *,
    observed_instance_id: str | None = None,
    min_passes: int = WARMUP_MIN_PASSES,
    tolerance: float = WARMUP_DECODE_RATE_TOLERANCE,
) -> tuple[str, str | None, bool, str]:
    """Classify engine warm proof.

    Returns (engine_state, engine_instance_id, warmup_stable, reason).
    Audit BBA-4: same instance ID (PID+start time from server adapter) + at
    least 2 warmup passes, else engine_state unknown.
    """
    instance_id = resolve_engine_instance_id(evidence)
    stable, stable_reason = warmup_rates_stable(
        evidence.warmup_decode_rates, tolerance=tolerance, min_passes=min_passes)
    if evidence.restart_detected:
        return ENGINE_UNKNOWN, instance_id, stable, "engine_restart_detected"
    if instance_id is None:
        return ENGINE_UNKNOWN, None, stable, "engine_instance_id_missing"
    if observed_instance_id is not None and observed_instance_id != instance_id:
        return ENGINE_UNKNOWN, instance_id, stable, "engine_instance_id_mismatch"
    if evidence.warmup_passes < min_passes:
        return ENGINE_UNKNOWN, instance_id, stable, "warmup_passes_insufficient"
    if not stable:
        # Engine identity/passes present, but Einschwingen failed.
        return ENGINE_UNKNOWN, instance_id, False, stable_reason
    # Identity proven and warmup stable. "first_after_load" vs "process_warm"
    # is a BBA-1/BBA-3 lifecycle label; the gate treats a proven stable warm
    # engine as process_warm unless caller marks first_after_load explicitly.
    return ENGINE_PROCESS_WARM, instance_id, True, "engine_warm_proven"


def classify_prefix_state(
    *,
    stage_index: int,
    cache_n: Any,
    prev_prompt_tokens: Any = None,
    reuse_ratio_min: float = PREFIX_REUSE_RATIO_MIN,
) -> str:
    """Classify prefix/KV state per BBA-3 rule (referenced by BBA-4).

    Audit BBA-3: S1 is prefix-cold (cache_n == 0). From S2: incremental only
    when cache_n >= 0.95 * prompt_tokens of previous stage [V]; below =>
    not_reused; without cache_n => unknown.
    """
    if stage_index <= 0:
        # S1 aligned with growing.py: cold only when cache_n == 0; missing/non-zero
        # cache_n is unknown (nonce/isolation anomaly must not pass as cold).
        if _is_number(cache_n) and float(cache_n) == 0.0:
            return PREFIX_COLD
        return PREFIX_UNKNOWN
    if not _is_number(cache_n):
        return PREFIX_UNKNOWN
    cache_n_f = float(cache_n)
    if not _is_number(prev_prompt_tokens) or float(prev_prompt_tokens) <= 0:
        return PREFIX_UNKNOWN
    threshold = reuse_ratio_min * float(prev_prompt_tokens)
    if cache_n_f >= threshold:
        return PREFIX_INCREMENTAL
    return PREFIX_NOT_REUSED


def classify_storage_state(evidence: OsCacheEvidence | None) -> str:
    """Classify OS-cache storage state.

    Audit BBA-4: "ARC/Pagecache vor und nach Warmup aus dem Adapter sonst
    storage_state unknown; ARC/Pagecache allein nie warm -> Zelle 'unknown
    thermal state', nicht in Warm-Headline)". ARC/pagecache evidence alone never
    proves a warm engine; this function only classifies storage evidence.
    """
    if evidence is None:
        return STORAGE_UNKNOWN
    values = (
        evidence.arc_pre_gib,
        evidence.arc_post_warmup_gib,
        evidence.pagecache_pre_gib,
        evidence.pagecache_post_warmup_gib,
    )
    if not all(_is_number(v) and float(v) >= 0 for v in values):
        return STORAGE_UNKNOWN
    # Evidence present: OS cache was observed before/after warmup. This does NOT
    # by itself make the cell warm (engine proof is required separately).
    return STORAGE_VERIFIED_WARM


def evaluate_warm_proof(
    *,
    warmup: WarmupEvidence,
    stage_index: int,
    cache_n: Any,
    prev_prompt_tokens: Any = None,
    os_cache: OsCacheEvidence | None = None,
    observed_instance_id: str | None = None,
    reuse_ratio_min: float = PREFIX_REUSE_RATIO_MIN,
) -> WarmProof:
    """Evaluate BBA-4 warm proof for one measurement/stage.

    Audit BBA-4: missing evidence => "unknown thermal state", not in warm
    headline. ARC/pagecache alone never proves a warm engine.
    """
    issues: list[str] = []
    engine_state, instance_id, warmup_stable, engine_reason = classify_engine_state(
        warmup, observed_instance_id=observed_instance_id)
    if engine_reason != "engine_warm_proven":
        issues.append(engine_reason)
    if not warmup_stable:
        # Explicit name per audit.
        issues.append("warmup_not_stable")

    prefix_state = classify_prefix_state(
        stage_index=stage_index,
        cache_n=cache_n,
        prev_prompt_tokens=prev_prompt_tokens,
        reuse_ratio_min=reuse_ratio_min,
    )
    if prefix_state == PREFIX_UNKNOWN:
        issues.append("prefix_state_unknown")
    elif prefix_state == PREFIX_NOT_REUSED:
        issues.append("prefix_not_reused")

    storage_state = classify_storage_state(os_cache)
    if storage_state == STORAGE_UNKNOWN:
        issues.append("storage_state_unknown")

    # Thermal/headline decision.
    # Audit: ARC/pagecache alone never proves warm engine; any missing proof =>
    # "unknown thermal state" and excluded from warm headline.
    engine_proven = engine_state in {ENGINE_PROCESS_WARM, ENGINE_FIRST_AFTER_LOAD}
    prefix_known_good = prefix_state in {PREFIX_COLD, PREFIX_INCREMENTAL}
    storage_proven = storage_state == STORAGE_VERIFIED_WARM
    evidence_complete = engine_proven and warmup_stable and prefix_known_good and storage_proven
    thermal_label = THERMAL_VERIFIED if evidence_complete else THERMAL_UNKNOWN
    headline_eligible = evidence_complete
    return WarmProof(
        engine_state=engine_state,
        engine_instance_id=instance_id,
        warmup_stable=warmup_stable,
        warmup_reason=engine_reason,
        prefix_state=prefix_state,
        storage_state=storage_state,
        thermal_label=thermal_label,
        headline_eligible=headline_eligible,
        issues=tuple(issues),
    )


def _uniform_prefix_state(prefix_states: Sequence[Any]) -> tuple[bool, str]:
    states = [str(s) for s in prefix_states]
    if not states:
        return False, PREFIX_UNKNOWN
    first = states[0]
    return all(s == first for s in states), first


def variant_for_profile(
    replicates_min: int,
    replicates_max: int,
    *,
    explicit_variant: GateVariant | str | None = None,
) -> GateVariant:
    """Resolve CV gate variant.

    Audit BBA-4/BBA-2/Hy41: replicates_max==1 implies Variant A (CV not_supplied,
    smoke only) automatically. An explicit override may be passed, but it cannot
    silently turn a 1-run cell into acceptance (gate evaluation enforces that).
    """
    if explicit_variant is not None:
        if isinstance(explicit_variant, GateVariant):
            return explicit_variant
        return GateVariant(str(explicit_variant))
    # Automatic: max==1 can never satisfy acceptance CV proof.
    if int(replicates_max) <= 1:
        return GateVariant.SMOKE_A
    return GateVariant.ACCEPTANCE_B


def evaluate_cv_gate(
    *,
    decode_rates: Sequence[Any],
    prefill_rates: Sequence[Any],
    prefix_states: Sequence[Any],
    variant: GateVariant | str = GateVariant.ACCEPTANCE_B,
    replicates_min: int = 1,
    replicates_max: int = 5,
    completed_rounds: int | None = None,
    warm_proof: WarmProof | None = None,
    cv_acceptance_max: float = CV_ACCEPTANCE_MAX,
    cv_early_stop_max: float = CV_EARLY_STOP_MAX,
    acceptance_min_replicates: int = ACCEPTANCE_MIN_REPLICATES,
    attempt_index: int | None = None,
    attempt_nonces: Sequence[str] = (),
    diagnostic_median: float | None = None,
) -> CellGateResult:
    """Evaluate BBA-4 CV gate for one cell.

    - CV is sample CV (ddof=1) over replicates of the same cell.
    - Decode and prefill CV are evaluated separately.
    - All replicates must share the same prefix_state; mixed states refuse gate
      (cache effect would be measured, not model stability).
    - Variant A / 1 run => not_supplied, smoke only.
    - Adaptive: check only after complete replicate rounds. Stop before 5 only
      when both CV <= 2.5%. 3 runs => screening_pass (not pass). Acceptance
      always needs >=5. No run is discarded.

    Audit-floor enforcement (BBA-4/Hy41): callers may not weaken audit [V]
    thresholds. acceptance_min_replicates is floored to 5; cv_acceptance_max is
    capped at 5%; cv_early_stop_max is capped at 2.5%. Stricter (smaller) CV
    limits are allowed. completed_rounds must cover all measured replicates.
    """
    if not isinstance(variant, GateVariant):
        variant = GateVariant(str(variant))
    n_decode = len([v for v in decode_rates if _is_number(v)])
    n_prefill = len([v for v in prefill_rates if _is_number(v)])
    n = max(n_decode, n_prefill, len(prefix_states))
    if completed_rounds is None:
        completed_rounds = n
    else:
        completed_rounds = int(completed_rounds)

    uniform, prefix_state = _uniform_prefix_state(prefix_states)
    thermal_label = warm_proof.thermal_label if warm_proof else THERMAL_UNKNOWN
    headline_eligible = bool(warm_proof and warm_proof.headline_eligible)

    reasons: list[str] = []
    # --- audit floor enforcement (deterministic, no silent weakening) --------
    if not _is_number(acceptance_min_replicates) or int(acceptance_min_replicates) < ACCEPTANCE_MIN_REPLICATES:
        reasons.append("acceptance_min_replicates_floor_enforced")
        acceptance_min_replicates = ACCEPTANCE_MIN_REPLICATES
    else:
        acceptance_min_replicates = int(acceptance_min_replicates)
    if not _is_number(cv_acceptance_max) or float(cv_acceptance_max) > CV_ACCEPTANCE_MAX:
        reasons.append("cv_acceptance_max_above_audit_ceiling_clamped")
        cv_acceptance_max = CV_ACCEPTANCE_MAX
    else:
        cv_acceptance_max = float(cv_acceptance_max)
    if not _is_number(cv_early_stop_max) or float(cv_early_stop_max) > CV_EARLY_STOP_MAX:
        reasons.append("cv_early_stop_max_above_audit_ceiling_clamped")
        cv_early_stop_max = CV_EARLY_STOP_MAX
    else:
        cv_early_stop_max = float(cv_early_stop_max)
    if replicates_max < ACCEPTANCE_MIN_REPLICATES:
        reasons.append("replicates_max_below_acceptance_floor")
    if completed_rounds < n:
        reasons.append("incomplete_replicate_round")
    rounds_complete = completed_rounds >= n

    decode_cv = sample_cv(decode_rates, metric="decode_rate")
    prefill_cv = sample_cv(prefill_rates, metric="prefill_rate")

    # Hard refusal: mixed prefix states measure cache effect.
    if not uniform:
        reasons.append("mixed_prefix_states_refused")
        return CellGateResult(
            status=STATUS_FAIL,
            variant=variant.value,
            replicates_used=n,
            replicates_min=replicates_min,
            replicates_max=replicates_max,
            prefix_state="mixed",
            prefix_states_uniform=False,
            decode_cv=decode_cv,
            prefill_cv=prefill_cv,
            can_stop_early=False,
            acceptance_eligible=False,
            headline_eligible=False,
            thermal_label=thermal_label,
            reasons=tuple(reasons),
            attempt_index=attempt_index,
            attempt_nonces=tuple(str(x) for x in attempt_nonces),
            diagnostic_median=diagnostic_median,
            diagnostic_median_only=False,
        )

    # Variant A or single run: CV not supplied, smoke only. Never acceptance.
    # Audit BBA-4 acceptance: "1 Run ergibt `not_supplied`".
    if variant == GateVariant.SMOKE_A or n <= 1 or replicates_max <= 1:
        reasons.append("cv_not_supplied_smoke_only")
        status = STATUS_NOT_SUPPLIED
        # A 1-run cannot be acceptance and is not warm-headline evidence.
        return CellGateResult(
            status=status,
            variant=GateVariant.SMOKE_A.value,
            replicates_used=n,
            replicates_min=replicates_min,
            replicates_max=replicates_max,
            prefix_state=prefix_state,
            prefix_states_uniform=True,
            decode_cv=decode_cv,
            prefill_cv=prefill_cv,
            can_stop_early=False,
            acceptance_eligible=False,
            headline_eligible=False,
            thermal_label=thermal_label,
            reasons=tuple(reasons),
            attempt_index=attempt_index,
            attempt_nonces=tuple(str(x) for x in attempt_nonces),
            diagnostic_median=diagnostic_median,
            diagnostic_median_only=False,
        )

    # From here: Variant B with >=2 runs.
    # CV values must be available for a gate decision.
    cv_values = []
    for res in (decode_cv, prefill_cv):
        if res.status != "ok" or res.cv is None:
            reasons.append(f"{res.metric}_cv_unavailable")
        else:
            cv_values.append(res.cv)

    if len(cv_values) != 2:
        # Cannot decide; incomplete/not_supplied depending on count.
        status = STATUS_INCOMPLETE if n < replicates_min else STATUS_FAIL
        reasons.append("cv_gate_not_evaluable")
        return CellGateResult(
            status=status,
            variant=variant.value,
            replicates_used=n,
            replicates_min=replicates_min,
            replicates_max=replicates_max,
            prefix_state=prefix_state,
            prefix_states_uniform=True,
            decode_cv=decode_cv,
            prefill_cv=prefill_cv,
            can_stop_early=False,
            acceptance_eligible=False,
            headline_eligible=False,
            thermal_label=thermal_label,
            reasons=tuple(reasons),
            attempt_index=attempt_index,
            attempt_nonces=tuple(str(x) for x in attempt_nonces),
            diagnostic_median=diagnostic_median,
            diagnostic_median_only=(status == STATUS_INCOMPLETE),
        )

    decode_ok = decode_cv.cv is not None and decode_cv.cv <= cv_acceptance_max
    prefill_ok = prefill_cv.cv is not None and prefill_cv.cv <= cv_acceptance_max
    both_acceptance = decode_ok and prefill_ok
    both_early = (decode_cv.cv is not None and prefill_cv.cv is not None
                  and decode_cv.cv <= cv_early_stop_max and prefill_cv.cv <= cv_early_stop_max)

    # Audit BBA-4: evaluation only after complete replicate rounds.
    if not rounds_complete:
        reasons.append("gate_blocked_incomplete_round")
        return CellGateResult(
            status=STATUS_INCOMPLETE,
            variant=variant.value,
            replicates_used=n,
            replicates_min=replicates_min,
            replicates_max=replicates_max,
            prefix_state=prefix_state,
            prefix_states_uniform=True,
            decode_cv=decode_cv,
            prefill_cv=prefill_cv,
            can_stop_early=False,
            acceptance_eligible=False,
            headline_eligible=False,
            thermal_label=thermal_label,
            reasons=tuple(reasons),
            attempt_index=attempt_index,
            attempt_nonces=tuple(str(x) for x in attempt_nonces),
            diagnostic_median=diagnostic_median,
            diagnostic_median_only=True,
        )

    # Acceptance requires >=5 and both CV <= 5%.
    if n >= acceptance_min_replicates and both_acceptance:
        reasons.append("acceptance_cv_pass")
        return CellGateResult(
            status=STATUS_PASS,
            variant=variant.value,
            replicates_used=n,
            replicates_min=replicates_min,
            replicates_max=replicates_max,
            prefix_state=prefix_state,
            prefix_states_uniform=True,
            decode_cv=decode_cv,
            prefill_cv=prefill_cv,
            can_stop_early=False,
            acceptance_eligible=True,
            headline_eligible=headline_eligible,
            thermal_label=thermal_label,
            reasons=tuple(reasons),
            attempt_index=attempt_index,
            attempt_nonces=tuple(str(x) for x in attempt_nonces),
            diagnostic_median=diagnostic_median,
            diagnostic_median_only=False,
        )

    # Adaptive early stop before 5: only when both CV <= 2.5% after complete round.
    if n < acceptance_min_replicates and both_early and n >= SCREENING_MIN_REPLICATES:
        # 3/4 stable runs = screening_pass, not pass.
        reasons.append("screening_pass_early_stop")
        return CellGateResult(
            status=STATUS_SCREENING_PASS,
            variant=variant.value,
            replicates_used=n,
            replicates_min=replicates_min,
            replicates_max=replicates_max,
            prefix_state=prefix_state,
            prefix_states_uniform=True,
            decode_cv=decode_cv,
            prefill_cv=prefill_cv,
            can_stop_early=True,
            acceptance_eligible=False,
            headline_eligible=headline_eligible,
            thermal_label=thermal_label,
            reasons=tuple(reasons),
            attempt_index=attempt_index,
            attempt_nonces=tuple(str(x) for x in attempt_nonces),
            diagnostic_median=diagnostic_median,
            diagnostic_median_only=False,
        )

    # Not enough replicates yet / not stable enough yet.
    if n < replicates_max:
        reasons.append("more_replicates_needed")
        # Not a final pass/fail; caller should continue.
        status = STATUS_INCOMPLETE
        return CellGateResult(
            status=status,
            variant=variant.value,
            replicates_used=n,
            replicates_min=replicates_min,
            replicates_max=replicates_max,
            prefix_state=prefix_state,
            prefix_states_uniform=True,
            decode_cv=decode_cv,
            prefill_cv=prefill_cv,
            can_stop_early=False,
            acceptance_eligible=False,
            headline_eligible=False,
            thermal_label=thermal_label,
            reasons=tuple(reasons),
            attempt_index=attempt_index,
            attempt_nonces=tuple(str(x) for x in attempt_nonces),
            diagnostic_median=diagnostic_median,
            diagnostic_median_only=True,
        )

    # Reached max replicates without meeting acceptance.
    if both_acceptance:
        # both_acceptance but n < acceptance_min_replicates is impossible here
        # because of the >=5 branch above; keep defensive.
        reasons.append("acceptance_cv_pass")
        status = STATUS_PASS
        acceptance_eligible = n >= acceptance_min_replicates
    else:
        reasons.append("cv_above_acceptance_limit")
        status = STATUS_FAIL
        acceptance_eligible = False
    return CellGateResult(
        status=status,
        variant=variant.value,
        replicates_used=n,
        replicates_min=replicates_min,
        replicates_max=replicates_max,
        prefix_state=prefix_state,
        prefix_states_uniform=True,
        decode_cv=decode_cv,
        prefill_cv=prefill_cv,
        can_stop_early=False,
        acceptance_eligible=acceptance_eligible,
        headline_eligible=False,
        thermal_label=thermal_label,
        reasons=tuple(reasons),
        attempt_index=attempt_index,
        attempt_nonces=tuple(str(x) for x in attempt_nonces),
        diagnostic_median=diagnostic_median,
        diagnostic_median_only=(status == STATUS_INCOMPLETE),
    )


def cascade_stage_statuses(
    stages: Sequence[Any],
    *,
    failed_stage: Any,
    failure_status: str = STATUS_FAIL,
) -> dict[Any, str]:
    """Mark higher stages of the same session as not_attempted_upstream_invalid.

    Audit BBA-4: "Schlägt eine Stufe fehl, erhalten die höheren Stufen derselben
    Session `not_attempted_upstream_invalid`."
    The failed stage itself gets `failure_status`; lower stages are not changed.
    """
    result: dict[Any, str] = {}
    found = False
    for stage in stages:
        if stage == failed_stage:
            result[stage] = failure_status
            found = True
            continue
        if found:
            result[stage] = STATUS_NOT_ATTEMPTED_UPSTREAM_INVALID
    if not found:
        raise ValueError(f"failed_stage {failed_stage!r} not in session stages {list(stages)!r}")
    return result


def decide_after_stage_failure(
    *,
    stages: Sequence[Any],
    failed_stage: Any,
    attempt_index: int,
    max_restarts: int = MAX_SESSION_RESTARTS,
    engine_crash: bool = False,
    restart_detected: bool = False,
    attempt_nonces: Sequence[str] = (),
) -> CascadeDecision:
    """Decide cascade/restart/abort after a stage failure.

    Audit BBA-4:
    - Failure => higher stages same session not_attempted_upstream_invalid.
    - Session repeated at most once with new nonce from S1; both attempts visible.
    - Engine crash => run aborted.
    - Restart detected => end session, repeat warmup, new session from S1.
    """
    nonces = tuple(str(x) for x in attempt_nonces)
    if engine_crash:
        return CascadeDecision(
            status=STATUS_ABORTED,
            repeat_session=False,
            restart_from_stage=None,
            new_nonce_required=False,
            aborted=True,
            reasons=("engine_crash_abort_run",),
            attempt_index=attempt_index,
            attempt_nonces=nonces,
        )

    reasons = ["stage_failed"]
    if restart_detected:
        reasons.append("engine_restart_detected")

    # attempt_index is 0-based for attempts already made; retry allowed when < max_restarts.
    repeat = attempt_index < max_restarts
    if repeat:
        reasons.append("repeat_session_from_s1")
        return CascadeDecision(
            status=STATUS_NOT_ATTEMPTED_UPSTREAM_INVALID,
            repeat_session=True,
            restart_from_stage=stages[0] if stages else None,
            new_nonce_required=True,
            aborted=False,
            reasons=tuple(reasons),
            attempt_index=attempt_index,
            attempt_nonces=nonces,
        )
    reasons.append("retry_budget_exhausted")
    return CascadeDecision(
        status=STATUS_INCOMPLETE,
        repeat_session=False,
        restart_from_stage=None,
        new_nonce_required=False,
        aborted=False,
        reasons=tuple(reasons),
        attempt_index=attempt_index,
        attempt_nonces=nonces,
    )


def cell_status_after_retry_exhausted(
    *,
    complete_replicates: int,
    expected_replicates: int,
) -> str:
    """Cell status when retry budget is exhausted.

    Audit BBA-4: "Fehlt danach ein Replikat, ist die Zelle `incomplete`; der
    Median der übrigen ist nur diagnostisch".
    """
    if complete_replicates <= 0:
        return STATUS_INCOMPLETE
    if complete_replicates < expected_replicates:
        return STATUS_INCOMPLETE
    return STATUS_FAIL


def median_diagnostic(values: Sequence[Any]) -> float | None:
    """Median of available values for diagnostics only.

    Audit BBA-4: "der Median der übrigen ist nur diagnostisch" (incomplete cell).
    No new statistics library.
    """
    nums = sorted(float(v) for v in values if _is_number(v))
    if not nums:
        return None
    mid = len(nums) // 2
    if len(nums) % 2 == 1:
        return nums[mid]
    return (nums[mid - 1] + nums[mid]) / 2.0


def should_stop_adaptive(
    gate: CellGateResult,
    *,
    completed_rounds: int,
    replicates_min: int,
    replicates_max: int,
) -> bool:
    """Whether the adaptive replicate loop may stop.

    Audit BBA-4: "Prüfung nur nach vollständigen Replikatrunden. Stopp vor 5 nur,
    wenn beide CV ≤ 2,5 %. 3 Runs = screening_pass nicht pass. Acceptance immer
    >=5. Kein Run wird verworfen."
    """
    completed_rounds = int(completed_rounds)
    # Audit floor: do not stop on incomplete rounds / inconsistent counters.
    if completed_rounds < replicates_min:
        return False
    if completed_rounds < gate.replicates_used:
        return False
    if gate.status == STATUS_PASS:
        return completed_rounds >= gate.replicates_used
    if gate.status == STATUS_SCREENING_PASS and gate.can_stop_early:
        # Only allowed when computed after complete round and >=3 and <5 handled
        # by evaluate_cv_gate; also never stop below replicates_min.
        return completed_rounds >= replicates_min and completed_rounds >= gate.replicates_used
    if completed_rounds >= replicates_max:
        return True
    return False

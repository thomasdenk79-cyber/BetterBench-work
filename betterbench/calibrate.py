"""Engine calibration and remaining-time estimate (BBA-5).

After warmup two cold prefill probes are sent: 4k and 16k context, each with
128 output tokens.  Rates come exclusively from the server's raw engine
``timings`` block:

* prefill rate: ``timings.prompt_n / timings.prompt_per_second``
* decode rate: ``timings.predicted_n / timings.predicted_ms`` (or
  ``predicted_per_second`` when supplied instead)
* fixed cost: measured client wall time minus the two engine durations

If any required timing field is missing the estimate is honestly
``estimate_unavailable`` rather than guessed from client clocks.  Calibration
probes are kept separate from smart-run measurements (``kind:
calibration_probe``) and never enter ``sessions[]`` or ``cells[]``.

The estimate re-runs after every completed calibration stage; stages above
the largest calibrated context (16k) are marked ``extrapolated: true``.
"""
from __future__ import annotations

import math
import random

from .client import stream_chat
from .corpus import nonce as make_nonce
from .prefill import _filler, format_nonce_tag

CALIBRATION_PROMPTS = (4096, 16384)
CALIBRATION_OUTPUT_TOKENS = 128
CALIBRATED_MAX_TOKENS = max(CALIBRATION_PROMPTS)
WARMUP_TARGET_TOKENS = 256
WARMUP_OUTPUT_TOKENS = 8
ESTIMATE_OK = "ok"
ESTIMATE_UNAVAILABLE = "estimate_unavailable"
_ESTIMATE_OK = ESTIMATE_OK
_ESTIMATE_UNAVAILABLE = ESTIMATE_UNAVAILABLE
_CHARS_PER_TOKEN = 4


def _valid_int(value) -> int | None:
    if isinstance(value, int) and not isinstance(value, bool) and value > 0:
        return value
    return None


def _valid_num(value) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        v = float(value)
    except OverflowError:
        return None
    return v if math.isfinite(v) and v >= 0 else None


def _parse_tokens(value) -> int:
    if isinstance(value, bool):
        raise ValueError(f"invalid stage: {value!r}")
    if isinstance(value, int):
        if value <= 0:
            raise ValueError(f"stage tokens must be > 0, got {value!r}")
        return value
    if isinstance(value, str):
        text = value.strip().lower()
        mult = 1
        if text.endswith("k"):
            mult, text = 1024, text[:-1]
        elif text.endswith("m"):
            mult, text = 1024 * 1024, text[:-1]
        try:
            n = int(text)
        except ValueError:
            raise ValueError(f"invalid stage: {value!r}") from None
        if n <= 0:
            raise ValueError(f"stage tokens must be > 0, got {value!r}")
        return n * mult
    raise ValueError(f"invalid stage: {value!r}")


def _stage_label(tokens: int) -> str:
    if tokens % 1024 == 0:
        return f"{tokens // 1024}k"
    return str(tokens)


def _rate_evidence(sample: dict) -> tuple[dict | None, list[str]]:
    """Extract prefill/decode/fixed durations from one probe sample."""
    missing: list[str] = []
    label = sample.get("stage", "?")
    if not sample.get("ok", True):
        missing.append(f"sample {label}: probe_failed")
    timings = sample.get("timings")
    if not isinstance(timings, dict):
        missing.append(f"sample {label}: timings")
        return None, missing
    prompt_n = _valid_int(timings.get("prompt_n"))
    prompt_tps = _valid_num(timings.get("prompt_per_second"))
    if prompt_n is None:
        missing.append(f"sample {label}: timings.prompt_n")
    if prompt_tps is None or prompt_tps <= 0:
        missing.append(f"sample {label}: timings.prompt_per_second")
    predicted_n = _valid_int(timings.get("predicted_n"))
    predicted_ms = _valid_num(timings.get("predicted_ms"))
    predicted_tps = _valid_num(timings.get("predicted_per_second"))
    decode_tps = None
    decode_s = None
    if predicted_n is None:
        missing.append(f"sample {label}: timings.predicted_n")
    if predicted_ms is not None and predicted_ms > 0 and predicted_n:
        decode_s = predicted_ms / 1000.0
        decode_tps = predicted_n / decode_s
    elif predicted_tps is not None and predicted_tps > 0 and predicted_n:
        decode_tps = predicted_tps
        decode_s = predicted_n / decode_tps
    else:
        missing.append(f"sample {label}: timings.predicted_ms/decode_rate")
    wall_s = _valid_num(sample.get("wall_s"))
    if wall_s is None:
        wall_ms = _valid_num(sample.get("wall_ms"))
        if wall_ms is not None:
            wall_s = wall_ms / 1000.0
    if wall_s is None:
        missing.append(f"sample {label}: wall_ms")
    if missing:
        return None, missing
    prefill_s = prompt_n / prompt_tps
    fixed_s = wall_s - prefill_s - decode_s
    return {
        "prompt_n": prompt_n,
        "prefill_s": prefill_s,
        "prefill_tps": prompt_tps,
        "predicted_n": predicted_n,
        "decode_s": decode_s,
        "decode_tps": decode_tps,
        "fixed_s": fixed_s,
    }, []


def estimate_from_samples(samples: list[dict], stages, *,
                          output_tokens: int = CALIBRATION_OUTPUT_TOKENS,
                          replicates: int = 1, categories=1,
                          calibrated_max_tokens: int = CALIBRATED_MAX_TOKENS
                          ) -> dict:
    """Estimate prefill/decode/fixed cost and per-stage runtime.

    ``samples`` are the calibration probe records from
    :func:`run_calibration`.  Rates come only from each sample's engine
    ``timings``; fixed cost is measured wall time minus the engine durations.
    Fixed cost is added once per request in every stage and is never scaled by
    a rate.
    """
    parsed_stages = sorted(_parse_tokens(s) for s in stages)
    if not parsed_stages:
        raise ValueError("at least one stage is required")
    labels = [_stage_label(t) for t in parsed_stages]
    cat_count = len(categories) if isinstance(categories, (list, tuple)) else int(categories)
    if cat_count < 1:
        raise ValueError("categories must be >= 1")
    if not isinstance(replicates, int) or isinstance(replicates, bool) or replicates < 1:
        raise ValueError("replicates must be an integer >= 1")
    if not isinstance(output_tokens, int) or isinstance(output_tokens, bool) or output_tokens < 1:
        raise ValueError("output_tokens must be an integer >= 1")

    stage_entries = [{
        "stage": label,
        "target_context_tokens": target,
        "estimated_s": None,
        "extrapolated": target > calibrated_max_tokens,
    } for label, target in zip(labels, parsed_stages)]

    result = {
        "kind": "calibration_estimate",
        "status": _ESTIMATE_UNAVAILABLE,
        "missing": [],
        "prefill_tps": None,
        "decode_tps": None,
        "fixed_s": None,
        "stages": stage_entries,
        "total_s": None,
        "total_minutes": None,
        "longest_expected_ttft_s": None,
        "request_timeout_s_required": None,
        "calibrated_max_tokens": calibrated_max_tokens,
        "output_tokens": output_tokens,
        "replicates": replicates,
        "categories": cat_count,
        "samples_used": 0,
    }
    if not samples:
        result["missing"] = ["samples"]
        return result

    missing: list[str] = []
    evidences: list[dict] = []
    for sample in samples:
        if not isinstance(sample, dict):
            missing.append("sample: not an object")
            continue
        ev, sample_missing = _rate_evidence(sample)
        if sample_missing:
            missing.extend(sample_missing)
        elif ev is not None:
            evidences.append(ev)
    if not evidences or missing:
        result["missing"] = sorted(set(missing)) if missing else ["samples"]
        return result

    total_prompt_n = sum(e["prompt_n"] for e in evidences)
    total_prefill_s = sum(e["prefill_s"] for e in evidences)
    total_predicted_n = sum(e["predicted_n"] for e in evidences)
    total_decode_s = sum(e["decode_s"] for e in evidences)
    if total_prefill_s <= 0 or total_decode_s <= 0:
        result["missing"] = ["non_positive_engine_time"]
        return result
    prefill_tps = total_prompt_n / total_prefill_s
    decode_tps = total_predicted_n / total_decode_s
    fixed_values = [e["fixed_s"] for e in evidences]
    fixed_s = max(0.0, sum(fixed_values) / len(fixed_values))

    for entry, target in zip(stage_entries, parsed_stages):
        entry["estimated_s"] = (
            fixed_s + target / prefill_tps + output_tokens / decode_tps)
    total_s = sum(e["estimated_s"] for e in stage_entries) * replicates * cat_count
    longest_ttft = fixed_s + max(parsed_stages) / prefill_tps
    result.update({
        "status": _ESTIMATE_OK,
        "missing": [],
        "prefill_tps": prefill_tps,
        "decode_tps": decode_tps,
        "fixed_s": fixed_s,
        "total_s": total_s,
        "total_minutes": total_s / 60.0,
        "longest_expected_ttft_s": longest_ttft,
        "request_timeout_s_required": 2.0 * longest_ttft,
        "samples_used": len(evidences),
    })
    return result


def format_estimate(estimate: dict) -> str:
    """Human-readable estimate: per-stage span, extrapolation and total."""
    if estimate.get("status") != _ESTIMATE_OK:
        missing = ", ".join(estimate.get("missing") or [])
        return f"estimate_unavailable: {missing or 'missing engine timings'}"
    lines = [
        "calibration estimate: "
        f"prefill={estimate['prefill_tps']:.1f} tok/s, "
        f"decode={estimate['decode_tps']:.1f} tok/s, "
        f"fixed={estimate['fixed_s'] * 1000.0:.1f} ms",
    ]
    for entry in estimate["stages"]:
        span = entry["estimated_s"]
        marker = "  [extrapolation]" if entry["extrapolated"] else ""
        lines.append(
            f"  stage {entry['stage']} "
            f"({entry['target_context_tokens']} tok): {span:.2f} s{marker}")
    lines.append(
        f"  total: {estimate['total_s']:.2f} s "
        f"({estimate['total_minutes']:.2f} min)")
    return "\n".join(lines)


def _probe_body(target_tokens: int, nonce: str, task: str) -> str:
    prefix = format_nonce_tag(nonce)
    task_chars = len(task) + 2
    filler_chars = max(
        0, target_tokens * _CHARS_PER_TOKEN - len(prefix) - task_chars)
    filler = _filler(filler_chars, f"cal-{nonce}-{target_tokens}") \
        if filler_chars else ""
    body = f"{prefix}{filler}"
    if body:
        body = f"{body}\n\n{task}"
    else:
        body = task
    return body


async def run_calibration(endpoint: str, model: str, *,
                          probe_stages=CALIBRATION_PROMPTS,
                          output_tokens: int = CALIBRATION_OUTPUT_TOKENS,
                          warmup: bool = True,
                          plan_stages=None,
                          stages=None,
                          plan_output_tokens: int = 256,
                          replicates: int = 1, categories=1,
                          temperature: float = 0.0, top_p: float = 0.95,
                          top_k: int | None = 20, seed: int | None = None,
                          timeout: float = 600.0, api_key: str | None = None,
                          extra_body: dict | None = None,
                          rng: random.Random | None = None,
                          log=None) -> dict:
    """Run warmup plus cold 4k/16k probes and re-estimate after each stage."""
    rng = rng or random.Random()
    probes = list(probe_stages)
    if plan_stages is not None:
        planned = list(plan_stages)
    elif stages is not None:
        planned = list(stages)
    else:
        planned = probes

    warmup_info = None
    if warmup:
        w_nonce = make_nonce(rng)
        task = "Reply with the single word: ok."
        w_body = _probe_body(WARMUP_TARGET_TOKENS, w_nonce, task)
        w_res = await stream_chat(
            endpoint, model, [{"role": "user", "content": w_body}],
            max_tokens=WARMUP_OUTPUT_TOKENS, temperature=temperature,
            top_p=top_p, top_k=top_k, seed=seed, category="calibration",
            prompt_id="calibration-warmup", extra_body=extra_body,
            timeout=timeout, api_key=api_key,
        )
        warmup_info = {
            "ok": bool(w_res.ok),
            "error": None if w_res.ok else w_res.error,
        }

    samples: list[dict] = []
    estimates: list[dict] = []
    task = "Reply with the single word: ok."
    for target in probes:
        p_nonce = make_nonce(rng)
        body = _probe_body(int(target), p_nonce, task)
        result = await stream_chat(
            endpoint, model, [{"role": "user", "content": body}],
            max_tokens=output_tokens, temperature=temperature,
            top_p=top_p, top_k=top_k, seed=seed, category="calibration",
            prompt_id=f"calibration-{_stage_label(int(target))}",
            extra_body=extra_body, timeout=timeout, api_key=api_key,
        )
        timings = dict(result.timings) if isinstance(result.timings, dict) else None
        sample = {
            "kind": "calibration_probe",
            "stage": _stage_label(int(target)),
            "target_context_tokens": int(target),
            "ok": bool(result.ok),
            "error": None if result.ok else result.error,
            "prompt_tokens": result.prompt_tokens,
            "completion_tokens": result.completion_tokens,
            "ttft_ms": result.ttft_ms,
            "wall_ms": result.wall_ms,
            "timings": timings,
        }
        samples.append(sample)
        est = estimate_from_samples(
            samples, planned, output_tokens=plan_output_tokens,
            replicates=replicates, categories=categories)
        estimates.append({
            "after_stage": sample["stage"],
            "target_context_tokens": int(target),
            "estimate": est,
        })
        if log:
            log(f"[calibrate] after {sample['stage']}:\n{format_estimate(est)}")

    if estimates:
        final = estimates[-1]["estimate"]
    else:
        final = estimate_from_samples(
            [], planned, output_tokens=plan_output_tokens,
            replicates=replicates, categories=categories)
    return {
        "kind": "calibration",
        "schema": "calibration/1",
        "warmup": warmup_info,
        "samples": samples,
        "estimates": estimates,
        "estimate": final,
    }


def longest_expected_ttft_s(estimate: dict, stages=None) -> float | None:
    """Expected TTFT (prefill + fixed overhead) of the longest stage."""
    if not isinstance(estimate, dict) or estimate.get("status") != _ESTIMATE_OK:
        return None
    prefill_tps = estimate.get("prefill_tps")
    fixed_s = estimate.get("fixed_s")
    if not isinstance(prefill_tps, (int, float)) or prefill_tps <= 0:
        return None
    if not isinstance(fixed_s, (int, float)) or fixed_s < 0:
        return None
    if stages is None:
        targets = [e.get("target_context_tokens") for e in estimate.get("stages", [])]
        targets = [t for t in targets if isinstance(t, int)]
    else:
        targets = [_parse_tokens(s) for s in stages]
    if not targets:
        return None
    return float(fixed_s) + max(targets) / float(prefill_tps)


def resolve_request_timeout_s(profile=None, *, explicit: float | None = None,
                              fallback: float | None = None
                              ) -> tuple[float | None, str]:
    """Resolve the timeout that is checked against expected TTFT (BBA-5).

    Contract with BBA-2 ``smart_profile`` (Merge-Auflage): a profile mapping
    or object exposing ``request_timeout_s`` is authoritative.  This branch
    has no ``smart_profile`` module yet, so the field is read structurally
    (dict key or attribute) instead of importing it.  Explicit CLI overrides
    win only when the profile carries no timeout; the config fallback is the
    last resort for label-only profiles.
    """
    if profile is not None:
        value = (profile.get("request_timeout_s")
                 if isinstance(profile, dict)
                 else getattr(profile, "request_timeout_s", None))
        if value is not None:
            try:
                return float(value), "profile.request_timeout_s"
            except (TypeError, ValueError):
                return None, "profile.request_timeout_s"
    if explicit is not None:
        try:
            return float(explicit), "--request-timeout-s"
        except (TypeError, ValueError):
            return None, "--request-timeout-s"
    if fallback is not None:
        try:
            return float(fallback), "config.timeout_s"
        except (TypeError, ValueError):
            return None, "config.timeout_s"
    return None, "unset"


def validate_request_timeout(timeout_s: float, estimate: dict, stages=None
                             ) -> list[str]:
    """Check ``request_timeout_s > 2 * longest expected TTFT``."""
    issues: list[str] = []
    if (not isinstance(timeout_s, (int, float)) or isinstance(timeout_s, bool)
            or not math.isfinite(float(timeout_s)) or timeout_s <= 0):
        issues.append(f"request_timeout_s must be a positive number, got {timeout_s!r}")
        return issues
    if not isinstance(estimate, dict) or estimate.get("status") != _ESTIMATE_OK:
        issues.append(
            "estimate_unavailable: request_timeout_s cannot be verified "
            "against expected TTFT")
        return issues
    ttft = longest_expected_ttft_s(estimate, stages)
    if ttft is None:
        issues.append("estimate_unavailable: longest expected TTFT unknown")
        return issues
    required = 2.0 * ttft
    if float(timeout_s) <= required:
        issues.append(
            f"request_timeout_s ({float(timeout_s):.3f}s) must exceed twice "
            f"the longest expected TTFT ({required:.3f}s)")
    return issues


def check_max_minutes(estimate: dict, max_minutes: float) -> list[str]:
    """Abort rule: estimated total runtime must not exceed ``--max-minutes``."""
    issues: list[str] = []
    if (not isinstance(max_minutes, (int, float)) or isinstance(max_minutes, bool)
            or not math.isfinite(float(max_minutes)) or max_minutes <= 0):
        issues.append(f"--max-minutes must be a positive number, got {max_minutes!r}")
        return issues
    if not isinstance(estimate, dict) or estimate.get("status") != _ESTIMATE_OK:
        issues.append(
            "estimate_unavailable: cannot verify --max-minutes without "
            "calibration estimate")
        return issues
    total_s = estimate.get("total_s")
    if not isinstance(total_s, (int, float)) or not math.isfinite(float(total_s)):
        issues.append("estimate_unavailable: --max-minutes cannot be verified")
        return issues
    if float(total_s) > float(max_minutes) * 60.0:
        issues.append(
            f"estimated runtime {float(total_s):.1f}s "
            f"({float(total_s) / 60.0:.2f} min) exceeds --max-minutes "
            f"{float(max_minutes):.2f}; run not started")
    return issues


# Convenience aliases
calibrate = run_calibration
estimate = estimate_from_samples
estimate_runtime = estimate_from_samples

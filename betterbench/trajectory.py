"""Canonical General/Standard trajectory for the single ``smart-run`` runner (B3).

This is a schedule extension of the existing runner primitives, not a second
framework: it calls the same module-level ``growing.stream_chat`` seam, emits
the same ``smart-run/1`` document shape (plus root ``events[]`` /
``measurements[]`` echoes) and reuses the power/report contracts.

Trajectory rules (OWNER CONTRACT @ 555b61a):
* A1 starts at C1 and walks ordered category blocks (prose, struct, conv, raw).
* When the last admitted agent completes its first successful compaction, the
  next agent A{n+1} is admitted immediately while earlier agents keep running
  with their compacted history.
* Every turn is measured; compaction is a charged measured turn itself.
* Missing telemetry/capability stays ``unknown`` + reason; no proxies.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import math
import random
import time
from pathlib import Path

from . import growing
from .prefill import _filler
from .client import is_context_length_error
from .corpus import nonce as make_nonce
from .smart_schema import new_document, RC_FILL_SENTINEL

TRAJECTORY_SOURCE_VERSION = 1
DEFAULT_BLOCKS = ["prose", "struct", "conv", "raw"]


def _num(value, default=None):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return default
    v = float(value)
    return v if math.isfinite(v) else default


def _positive_int(value, default=None):
    if isinstance(value, bool) or not isinstance(value, int):
        return default
    return value if value > 0 else default


def load_trajectory_profile(profile):
    """Declarative profile as dict or path; overrides are merged by caller."""
    if profile is None:
        return {}
    if isinstance(profile, dict):
        return dict(profile.get("trajectory", profile))
    text = str(profile)
    p = Path(text)
    if p.is_file():
        data = json.loads(p.read_text(encoding="utf-8"))
        return dict(data.get("trajectory", data)) if isinstance(data, dict) else {}
    return {"profile": text}


def resolve_trajectory_config(profile=None, overrides: dict | None = None) -> dict:
    """Resolve profile + explicit keyword overrides (kwargs win)."""
    raw = load_trajectory_profile(profile)
    merged = dict(raw)
    if isinstance(overrides, dict):
        merged.update({k: v for k, v in overrides.items() if v is not None})
    aliases = {
        "cx": ("cx", "max_agents", "agents", "max_concurrency"),
        "blocks": ("blocks", "block_categories", "categories", "block_order"),
        "block_increment_tokens": ("block_increment_tokens", "block_tokens",
                                   "block_increment", "increment_tokens",
                                   "block_size_tokens"),
        "initial_context_tokens": ("initial_context_tokens", "start_tokens",
                                   "initial_tokens", "start"),
        "hard_limit_tokens": ("hard_limit_tokens", "hard_limit", "max_context_tokens", "H"),
        "reserve_output_tokens": ("reserve_output_tokens", "max_tokens_reserve", "R"),
        "reserve_summary_tokens": ("reserve_summary_tokens", "summary_reserve_tokens", "S"),
        "requested_trigger_tokens": ("requested_trigger_tokens", "trigger_tokens",
                                     "requested_trigger", "trigger"),
        "compact_to_tokens": ("compact_to_tokens", "compact_to", "target_compact_tokens"),
        "max_cycles_per_agent": ("max_cycles_per_agent", "max_compactions",
                                 "cycles_per_agent", "max_cycles"),
        "max_total_turns": ("max_total_turns", "turn_budget", "total_turn_budget"),
        "max_total_tokens": ("max_total_tokens", "token_budget"),
        "time_budget_s": ("time_budget_s", "budget_s", "max_seconds"),
        "max_running": ("max_running", "server_max_running", "slots"),
        "weights": ("weights", "block_weights", "category_weights"),
    }
    out = {}
    overrides = overrides if isinstance(overrides, dict) else {}
    for canon, names in aliases.items():
        for name in names:
            if name in overrides and overrides[name] is not None:
                out[canon] = overrides[name]
                break
        else:
            for name in names:
                if name in merged and merged[name] is not None:
                    out[canon] = merged[name]
                    break
    for name in ("max_running", "server_max_running", "slots"):
        if name in overrides and overrides[name] is None:
            out["max_running"] = None
            break
    else:
        for name in ("max_running", "server_max_running", "slots"):
            if name in merged and merged[name] is None:
                out["max_running"] = None
                break
    for key, value in merged.items():
        if key not in out:
            out[key] = value
    out["cx"] = _positive_int(out.get("cx"), 3)
    blocks = out.get("blocks") or DEFAULT_BLOCKS
    if isinstance(blocks, str):
        blocks = [b.strip() for b in blocks.split(",") if b.strip()]
    if not isinstance(blocks, (list, tuple)) or not blocks:
        raise ValueError("trajectory blocks must be a non-empty list")
    blocks = [str(b) for b in blocks]
    for b in blocks:
        if b not in growing.CATEGORY_TASKS:
            raise ValueError(f"unknown trajectory block category: {b!r}")
    out["blocks"] = blocks
    for key, default in (
        ("block_increment_tokens", 50000),
        ("initial_context_tokens", 0),
        ("hard_limit_tokens", 262144),
        ("reserve_output_tokens", 1024),
        ("reserve_summary_tokens", 1024),
        ("compact_to_tokens", 16384),
        ("max_cycles_per_agent", 2),
    ):
        val = _positive_int(out.get(key), None)
        if key == "initial_context_tokens":
            if out.get(key) is None:
                val = default
            elif not isinstance(out.get(key), int) or isinstance(out.get(key), bool) or out[key] < 0:
                val = default
        if val is None:
            val = default
        out[key] = int(out[key] if key == "initial_context_tokens" and isinstance(out.get(key), int) and not isinstance(out.get(key), bool) and out[key] >= 0 else val)
    for key in ("max_total_turns", "max_total_tokens"):
        if out.get(key) is not None:
            v = _positive_int(out[key], None)
            if v is None:
                raise ValueError(f"{key} must be a positive integer")
            out[key] = v
    if out.get("time_budget_s") is not None:
        v = _num(out["time_budget_s"])
        if v is None or v <= 0:
            raise ValueError("time_budget_s must be positive")
        out["time_budget_s"] = v
    H = out["hard_limit_tokens"]
    R = out["reserve_output_tokens"]
    S = out["reserve_summary_tokens"]
    requested = _positive_int(out.get("requested_trigger_tokens"), None)
    if requested is None:
        requested = max(1, H - max(R, S))
    out["requested_trigger_tokens"] = requested
    out["effective_trigger_tokens"] = min(requested, H - max(R, S))
    out["compact_to_tokens_requested"] = out["compact_to_tokens"]
    out["compact_to_tokens"] = min(out["compact_to_tokens"],
                                   max(1, out["effective_trigger_tokens"] - 1))
    out["weights"] = out.get("weights") if isinstance(out.get("weights"), dict) else None
    out["seed"] = int(out.get("seed", 0)) if isinstance(out.get("seed", 0), int) else 0
    return out


def _filler_text(tokens: int, label: str) -> str:
    """Deterministic visible turn content sized in words (no chars/4 estimate)."""
    n = max(1, int(tokens))
    words = [f"{label}-{i % 97}" for i in range(n)]
    return " ".join(words)


class _Recorder:
    def __init__(self, clock):
        self.clock = clock or time.monotonic
        self.origin_s = self.clock()
        self.origin_ns = int(round(self.origin_s * 1e9))
        self.events: list[dict] = []
        self.peak_active_decode = 0
        self.active_decode = 0
        self.clock_id = "monotonic_ns:seam"

    def now_s(self) -> float:
        return self.clock() - self.origin_s

    def now_ms(self) -> float:
        return max(0.0, (self.clock() - self.origin_s) * 1000.0)

    def now_ns(self) -> int:
        return int(round((self.clock() - self.origin_s) * 1e9))

    def abs_now_ns(self) -> int:
        return int(round(self.clock() * 1e9))

    def emit(self, event: str, **fields) -> dict:
        rec = {
            "seq": len(self.events),
            "t_ns": self.now_ns(),
            "clock_id": self.clock_id,
            "agent_id": None,
            "session_id": None,
            "generation": None,
            "event": event,
        }
        rec.update(fields)
        self.events.append(rec)
        return rec


def _get(result, name, default=None):
    if isinstance(result, dict):
        return result.get(name, default)
    return getattr(result, name, default)


def _result_error(result) -> str:
    err = _get(result, "error")
    return str(err) if err else ""


def _is_refusal(result) -> bool:
    """Explicit admission/pressure refusal signals only (never generic text)."""
    code = _get(result, "status_code")
    if code in (429, 503, 507):
        return True
    text = _result_error(result).lower()
    return any(tok in text for tok in (
        "refus", "oom", "out of memory", "out_of_memory", "overloaded",
        "too many requests", "basalt_kv_refused", "507", "429"))


def _capability(capability_provider, category: str) -> dict:
    """Tri-state RAW/spec capability evidence; never inferred from category."""
    if capability_provider is None:
        return {"state": "unknown", "reason": "capability_provider missing",
                "spec_mode": "unknown"}
    try:
        raw = capability_provider() if callable(capability_provider) else capability_provider
    except Exception as exc:  # provider failure is unknown, never verified
        return {"state": "unknown", "reason": f"capability_provider error: {exc}",
                "spec_mode": "unknown"}
    if isinstance(raw, str):
        raw = {"raw": raw}
    if not isinstance(raw, dict):
        return {"state": "unknown", "reason": "capability_provider returned non-object",
                "spec_mode": "unknown"}
    state = None
    reason = raw.get("reason")
    for key in ("raw", "spec_off", "spec_off_state", "state", "raw_spec"):
        val = raw.get(key)
        if isinstance(val, dict):
            state = val.get("state") or val.get("status")
            reason = val.get("reason", reason)
        elif isinstance(val, str) and val.lower() in ("verified", "unsupported", "unknown"):
            state = val.lower()
        if state:
            break
    if state not in ("verified", "unsupported", "unknown"):
        state = "unknown"
        reason = reason or "capability state missing"
    if state == "verified" and raw.get("verified") is not True \
            and raw.get("spec_off_verified") is not True:
        state = "unknown"
        reason = "unverified capability claim (verified=true missing)"
    if category != "raw":
        spec_mode = "default"
    elif state == "verified":
        spec_mode = "spec_off_verified"
    else:
        spec_mode = state
    return {"state": state, "reason": reason, "spec_mode": spec_mode,
            "raw": raw}


def _telemetry_source(provider) -> object:
    """Describe the telemetry provider honestly (no invented sample data)."""
    if provider is None:
        return "not supplied"
    if hasattr(provider, "describe") and callable(provider.describe):
        try:
            desc = provider.describe()
            if isinstance(desc, (str, dict)):
                return desc
        except Exception as exc:
            return f"describe error: {exc}"
    if isinstance(provider, str):
        return provider
    return "provider"


def _telemetry_document(provider) -> dict | None:
    """Export collected samples/probes for the document (timestamp + source).

    Providers such as :class:`betterbench.server_kv.BasaltTelemetryProvider`
    expose ``export_document()``; a simple provider with a ``samples`` list is
    exported as a minimal series so the evidence is still present.
    """
    if provider is None:
        return None
    exporter = getattr(provider, "export_document", None)
    if callable(exporter):
        try:
            doc = exporter()
            if isinstance(doc, dict):
                return doc
        except Exception as exc:
            return {"schema": "server-kv-telemetry/1", "available": False,
                    "reason": f"telemetry export error: {exc}",
                    "samples": [], "probes": []}
    samples = getattr(provider, "samples", None)
    if isinstance(samples, list):
        return {
            "schema": "server-kv-telemetry/1",
            "available": bool(samples),
            "reason": None if samples else "no telemetry samples collected",
            "provider": _telemetry_source(provider),
            "samples": list(samples),
            "probes": [],
        }
    return None


def _observe_telemetry(provider, recorder: _Recorder, max_age_s: float = 5.0) -> dict:
    """Normalize one server telemetry sample; unknown for missing/stale/ambiguous."""
    if provider is None:
        return {"status": "unknown", "reason": "telemetry_provider missing",
                "value": None, "kv_used": None, "kv_capacity": None,
                "kv_free": None, "kv_free_derived": False,
                "kv_free_reason": "telemetry_provider missing",
                "kv_free_source": None,
                "source": None, "unit": None, "scope": None, "t_ns": None,
                "demand_hit_rate": None, "expert_resident_bytes": None}
    try:
        if hasattr(provider, "sample") and callable(provider.sample):
            if getattr(provider, "accepts_clock_id", False):
                raw = provider.sample(
                    recorder.abs_now_ns(),
                    clock_id=getattr(recorder, "clock_id", None))
            else:
                raw = provider.sample(recorder.abs_now_ns())
        elif callable(provider):
            raw = provider(recorder.abs_now_ns())
        else:
            raw = provider
    except Exception as exc:
        reason = f"telemetry_provider error: {exc}"
        return {"status": "unknown", "reason": reason,
                "kv_used": None, "kv_capacity": None,
                "kv_free": None, "kv_free_derived": False,
                "kv_free_reason": reason, "kv_free_source": None,
                "source": None, "unit": None, "scope": None, "t_ns": None,
                "demand_hit_rate": None, "expert_resident_bytes": None}
    if not isinstance(raw, dict):
        reason = "telemetry sample is not an object"
        return {"status": "unknown", "reason": reason,
                "kv_used": None, "kv_capacity": None,
                "kv_free": None, "kv_free_derived": False,
                "kv_free_reason": reason, "kv_free_source": None,
                "source": None, "unit": None, "scope": None, "t_ns": None,
                "demand_hit_rate": None, "expert_resident_bytes": None}
    reason = raw.get("reason")
    if raw.get("available") is False or raw.get("stale") is True:
        reason = reason or ("stale telemetry" if raw.get("stale") else "telemetry unavailable")
    used = _num(raw.get("kv_used", raw.get("used",
                  raw.get("kv_used_tokens", raw.get("used_tokens",
                  raw.get("value"))))))
    cap = _num(raw.get("kv_capacity", raw.get("capacity",
                 raw.get("kv_capacity_tokens", raw.get("capacity_tokens")))))
    free = _num(raw.get("kv_free", raw.get("kv_free_tokens", raw.get("free"))))
    free_derived_raw = raw.get("kv_free_derived")
    free_derived = (free_derived_raw
                    if isinstance(free_derived_raw, bool) else False)
    free_reason = raw.get("kv_free_reason")
    free_source = raw.get("kv_free_source")
    source = raw.get("source")
    unit = raw.get("unit")
    scope = raw.get("scope")
    t_ns = raw.get("t_ns", raw.get("timestamp_ns"))
    if isinstance(t_ns, (int, float)) and not isinstance(t_ns, bool):
        t_ns = int(t_ns)
    else:
        t_ns = None
    expert_b = _num(raw.get("expert_resident_bytes", raw.get("expert_resident")))
    unavailable = raw.get("available") is False or raw.get("stale") is True
    if unavailable:
        fallback = ("stale telemetry sample" if raw.get("stale") is True
                    else "telemetry unavailable")
        return {"status": "unknown",
                "reason": reason or fallback,
                "value": used, "kv_used": used, "kv_capacity": cap,
                "kv_free": free, "kv_free_derived": free_derived,
                "kv_free_reason": free_reason or reason or fallback,
                "kv_free_source": free_source,
                "source": source, "unit": unit, "scope": scope,
                "t_ns": t_ns, "expert_resident_bytes": expert_b,
                "demand_hit_rate": None,
                "stale": bool(raw.get("stale") is True), "raw": raw}
    if used is None or cap is None or not source or not unit or not scope or t_ns is None:
        missing = [name for name, val in (("value", used), ("capacity", cap),
                   ("source", source), ("unit", unit), ("scope", scope),
                   ("t_ns", t_ns)) if val is None or val == ""]
        why = reason or ("missing telemetry fields: " + ", ".join(missing))
        return {"status": "unknown", "reason": why,
                "value": used, "kv_used": used, "kv_capacity": cap,
                "kv_free": free, "kv_free_derived": free_derived,
                "kv_free_reason": free_reason or why,
                "kv_free_source": free_source,
                "source": source,
                "unit": unit, "scope": scope, "t_ns": t_ns,
                "expert_resident_bytes": expert_b, "demand_hit_rate": None,
                "raw": raw}
    if cap <= 0:
        why = reason or "non-positive capacity"
        return {"status": "unknown", "reason": why,
                "value": used, "kv_used": used, "kv_capacity": cap,
                "kv_free": free, "kv_free_derived": free_derived,
                "kv_free_reason": free_reason or why,
                "kv_free_source": free_source,
                "source": source,
                "unit": unit, "scope": scope, "t_ns": t_ns,
                "expert_resident_bytes": expert_b, "demand_hit_rate": None,
                "raw": raw}
    # unit/scope mismatch against declared expectation, if supplied
    exp_unit = raw.get("expected_unit")
    exp_scope = raw.get("expected_scope")
    if (exp_unit is not None and exp_unit != unit) or (
            exp_scope is not None and exp_scope != scope):
        why = reason or "unit/scope mismatch"
        return {"status": "unknown", "reason": why,
                "value": used, "kv_used": used, "kv_capacity": cap,
                "kv_free": free, "kv_free_derived": free_derived,
                "kv_free_reason": free_reason or why,
                "kv_free_source": free_source,
                "source": source,
                "unit": unit, "scope": scope, "t_ns": t_ns,
                "expert_resident_bytes": expert_b, "demand_hit_rate": None,
                "raw": raw}
    now_ns = recorder.abs_now_ns()
    if abs(now_ns - t_ns) > max_age_s * 1e9:
        why = reason or "stale telemetry sample"
        return {"status": "unknown", "reason": why,
                "value": used, "kv_used": used, "kv_capacity": cap,
                "kv_free": free, "kv_free_derived": free_derived,
                "kv_free_reason": free_reason or why,
                "kv_free_source": free_source,
                "source": source,
                "unit": unit, "scope": scope, "t_ns": t_ns,
                "expert_resident_bytes": expert_b, "demand_hit_rate": None,
                "raw": raw}
    ratio = used / cap  # preserve >1 anomalies, never clamp
    return {"status": "anomaly" if ratio > 1 else "ok",
            "reason": reason, "value": used, "kv_used": used,
            "kv_capacity": cap,
            "kv_free": free, "kv_free_derived": free_derived,
            "kv_free_reason": free_reason, "kv_free_source": free_source,
            "source": source, "unit": unit,
            "scope": scope, "t_ns": t_ns, "ratio": ratio,
            "expert_resident_bytes": expert_b,
            "demand_hit_rate": None, "raw": raw}


def _plan_for_agent(cfg: dict, agent_index: int) -> list[dict]:
    """Deterministic per-agent block plan (independent of asyncio scheduling)."""
    seed = cfg["seed"]
    rng = random.Random(f"{seed}:A{agent_index}")
    blocks = cfg["blocks"]
    weights = cfg.get("weights")
    cycles = cfg["max_cycles_per_agent"]
    planned_blocks = max(1, cycles * len(blocks) + 1)
    plan = []
    for i in range(planned_blocks):
        if isinstance(weights, dict) and weights:
            cats = [b for b in blocks if _num(weights.get(b), 0) and weights.get(b) > 0]
            wts = [float(weights[b]) for b in cats]
            category = rng.choices(cats, weights=wts, k=1)[0] if cats else blocks[i % len(blocks)]
        else:
            category = blocks[i % len(blocks)]
        plan.append({"index": i, "cycle": i // len(blocks) + 1,
                     "block": i + 1, "category": category})
    return plan


def _valid_measurement(agent_id: str, session_id: str, ordinal: int, *,
                       generation: int, cycle: int, block: int, turn: int,
                       category: str, stage: str, kind: str, spec_mode: str,
                       target_tokens: int, prev_prompt_tokens: int | None,
                       result, start_ms: float, end_ms: float,
                       active_start: int, peak_active: int,
                       telemetry: dict, output_tokens: int,
                       engine_instance_id: str, engine_state: str,
                       storage_state: str, prefix_state: str,
                       extra_missing: list[str] | None = None) -> dict:
    timings = _get(result, "timings")
    timings = dict(timings) if isinstance(timings, dict) else None
    cache_n, prompt_n, prefill_rate = growing._timings_evidence(timings)
    prompt_tokens = growing._valid_int(_get(result, "prompt_tokens"))
    completion_tokens = growing._valid_int(_get(result, "completion_tokens"))
    ttft_ms = growing._valid_num(_get(result, "ttft_ms"))
    wall_ms = growing._valid_num(_get(result, "wall_ms"))
    finish_reason = _get(result, "finish_reason")
    if not isinstance(finish_reason, str) or not finish_reason.strip():
        finish_reason = None
    delta = None
    if prompt_tokens is not None and prev_prompt_tokens is not None:
        delta = max(0, prompt_tokens - prev_prompt_tokens)
    elif prompt_tokens is not None and prev_prompt_tokens is None:
        delta = prompt_tokens
    missing: list[str] = []
    def need(name, val):
        if val is None:
            missing.append(name)
        return val
    need("prompt_tokens", prompt_tokens)
    need("delta_context_tokens", delta)
    need("cache_n", cache_n)
    need("prompt_n", prompt_n)
    missing.append("max_tokens") if output_tokens is None else None
    need("completion_tokens", completion_tokens)
    need("finish_reason", finish_reason)
    need("ttft_ms", ttft_ms)
    need("wall_ms", wall_ms)
    need("timings", timings if timings is not None else None)
    if timings is None and "timings" not in missing:
        missing.append("timings")
    if timings is None and "cache_n" not in missing:
        missing.append("cache_n")
    if timings is None and "prompt_n" not in missing:
        missing.append("prompt_n")
    if extra_missing:
        for x in extra_missing:
            if x not in missing:
                missing.append(x)
    missing = sorted(set(missing))
    status = "ok" if _get(result, "ok") else "error"
    # A turn with result.ok=True but empty assistant text must not stay a
    # silent "ok": mark it unknown + empty_response instead of guessing.
    raw_text = _get(result, "text")
    empty_response = bool(_get(result, "ok")) and not (
        isinstance(raw_text, str) and raw_text.strip())
    empty_response_reason = (
        "result.ok=true but assistant text is empty; marked unknown "
        "(no placeholder text)" if empty_response else None)
    if empty_response:
        status = "unknown"
    m = {
        "session_id": session_id,
        "agent_id": agent_id,
        "replicate": ordinal,
        "category": category,
        "stage": stage,
        "kind": kind,
        "turn": turn,
        "cycle": cycle,
        "block": block,
        "generation": generation,
        "spec_mode": spec_mode,
        "target_context_tokens": max(1, int(target_tokens)),
        "peer_group": "solo",
        "client_count": max(1, int(active_start or 1)),
        "prompt_tokens": prompt_tokens,
        "delta_context_tokens": delta,
        "cache_n": cache_n,
        "prompt_n": prompt_n,
        "max_tokens": output_tokens,
        "completion_tokens": completion_tokens,
        "finish_reason": finish_reason,
        "ttft_ms": ttft_ms,
        "wall_ms": wall_ms,
        "timings": timings,
        "start_monotonic_ms": start_ms,
        "end_monotonic_ms": max(start_ms, end_ms),
        "engine_instance_id": engine_instance_id or "unknown",
        "engine_state": engine_state if engine_state in ("first_after_load", "process_warm", "unknown") else "unknown",
        "prefix_state": prefix_state if prefix_state in ("cold", "incremental", "not_reused", "unknown") else "unknown",
        "storage_state": storage_state if storage_state in ("verified_warm", "unverified", "unknown") else "unknown",
        "status": status,
        "empty_response": empty_response,
        "empty_response_reason": empty_response_reason,
        "missing": missing,
        "active_decode_at_start": active_start,
        "peak_active_decode": peak_active,
        "telemetry": telemetry,
        "prompt_id": _get(result, "prompt_id"),
    }
    # Only list known present fields in missing; helper above handles nullables.
    m["missing"] = [x for x in missing if x in m]
    return m


async def run_trajectory(endpoint: str, model: str, *,
                         profile=None, **kwargs) -> dict:
    """Run the event-driven General/Standard trajectory (B3).

    Accepts profile (dict/path/label) plus explicit keyword overrides.  Calls
    the same ``growing.stream_chat`` global and emits ``smart-run/1`` with
    root ``events[]`` and ``measurements[]`` echoes.
    """
    trajectory_cfg = kwargs.pop("trajectory", None)
    if isinstance(trajectory_cfg, dict):
        merged = dict(trajectory_cfg)
        merged.update(kwargs)
        kwargs = merged
    cfg = resolve_trajectory_config(profile, kwargs)
    endpoint = endpoint
    model = model
    profile_label = cfg.get("profile") or (
        profile if isinstance(profile, str) else "trajectory-general")
    output_tokens = _positive_int(cfg.get("output_tokens"), 256) or 256
    temperature = float(cfg.get("temperature", 0.0))
    top_p = float(cfg.get("top_p", 0.95))
    top_k = cfg.get("top_k", 20)
    timeout = float(cfg.get("timeout", 600.0))
    api_key = cfg.get("api_key")
    extra_body = cfg.get("extra_body") if isinstance(cfg.get("extra_body"), dict) else None
    seed = int(cfg.get("seed", 0) or 0)
    clock = cfg.get("clock") if callable(cfg.get("clock")) else None
    recorder = _Recorder(clock)
    capability_provider = cfg.get("capability_provider")
    telemetry_provider = cfg.get("telemetry_provider")
    cancel_event = cfg.get("cancel_event")
    if isinstance(cancel_event, dict):
        pass
    if cancel_event is None:
        cancel_event = asyncio.Event()
    cancellation_flag = cfg.get("cancel_flag") if callable(cfg.get("cancel_flag")) else None
    model_window = _positive_int(cfg.get("model_window_tokens"),
                                 _positive_int(cfg.get("model_max_context"), None))
    H = cfg["hard_limit_tokens"]
    if model_window is not None:
        H = min(H, model_window)
    R = cfg["reserve_output_tokens"]
    S = cfg["reserve_summary_tokens"]
    requested_trigger = cfg["requested_trigger_tokens"]
    effective_trigger = min(requested_trigger, H - max(R, S))
    compact_to_requested = cfg.get("compact_to_tokens_requested",
                                   cfg["compact_to_tokens"])
    compact_to = cfg["compact_to_tokens"]
    if compact_to >= effective_trigger:
        compact_to = max(1, effective_trigger - 1)
    block_inc = cfg["block_increment_tokens"]
    initial_ctx = cfg["initial_context_tokens"]
    cx = cfg["cx"]

    preflight_issues: list[str] = []
    if H <= max(R, S):
        preflight_issues.append(f"H={H} <= max(R,S)={max(R,S)}")
    if effective_trigger <= compact_to or compact_to <= 0:
        preflight_issues.append(
            f"compact_to={compact_to} must be < effective_trigger={effective_trigger}")
    if initial_ctx >= H:
        preflight_issues.append(f"initial context {initial_ctx} >= H={H}")
    if cancel_event is not None and hasattr(cancel_event, "is_set") and cancel_event.is_set():
        preflight_issues.append("cancelled before start")
    mr = _positive_int(cfg.get("max_running"), None) if not isinstance(
        cfg.get("max_running"), bool) else None
    if mr is None:
        preflight_issues.append(
            "config gate: max_running not supplied/None; refusing to measure")
    elif mr < cx:
        preflight_issues.append(
            f"config gate: max_running={mr} < CX={cx}; refusing to measure")

    cap = _capability(capability_provider, "raw")
    doc = new_document()
    doc["events"] = []
    doc["measurements"] = []
    doc["status"] = "complete"
    doc["partial_reason"] = None
    doc["run"] = {
        "rc_fill": None,
        "profile": profile_label,
        "growing_source_version": growing.GROWING_SOURCE_VERSION,
        "trajectory_source_version": TRAJECTORY_SOURCE_VERSION,
        "schema_version": "smart-run/1",
        "mode": "trajectory",
        "category_templates": growing.category_templates_descriptor(),
        "stages": [{"stage": str(initial_ctx + block_inc),
                    "target_context_tokens": initial_ctx + block_inc}],
        "categories": list(cfg["blocks"]),
        "blocks": list(cfg["blocks"]),
        "block_categories": list(cfg["blocks"]),
        "block_increment_tokens": block_inc,
        "initial_context_tokens": initial_ctx,
        "hard_limit_tokens": H,
        "hard_limit_tokens_requested": cfg["hard_limit_tokens"],
        "model_window_tokens": model_window,
        "reserve_output_tokens": R,
        "reserve_summary_tokens": S,
        "requested_trigger_tokens": requested_trigger,
        "effective_trigger_tokens": effective_trigger,
        "compact_to_tokens": compact_to,
        "compact_to_requested_tokens": compact_to_requested,
        "cx": cx,
        "max_agents": cx,
        "max_running": cfg.get("max_running"),
        "seed": seed,
        "weights": cfg.get("weights"),
        "stop_policy": {
            "max_cycles_per_agent": cfg["max_cycles_per_agent"],
            "max_total_turns": cfg.get("max_total_turns"),
            "max_total_tokens": cfg.get("max_total_tokens"),
            "time_budget_s": cfg.get("time_budget_s"),
        },
        "block_plan": {},
        "capability_decision": cap,
        "capability": cap,
        "raw_spec_mode": cap["spec_mode"],
        "spec_control_arm": cfg.get("spec_control_arm"),
        "telemetry_source": _telemetry_source(telemetry_provider),
        "output_tokens": output_tokens,
        "replicates": 1,
        "peer_group": "solo",
        "client_count": 1,
        "loop_order": "admission_on_first_compaction>blocks_ordered",
        "prefill_rate_columns": {},
        "resumed": False,
        "clock_id": recorder.clock_id,
        "wall_start": recorder.now_s(),
        "preflight": {"ok": not preflight_issues,
                      "issues": list(preflight_issues)},
    }
    recorder.emit("run_started", run_id=None, model=model, endpoint=endpoint,
                  cx=cx, H=H, R=R, S=S, effective_trigger=effective_trigger,
                  compact_to=compact_to, block_increment=block_inc)
    if preflight_issues:
        doc["status"] = "skipped"
        doc["run"]["status"] = "skipped"
        doc["run"]["preflight"]["reason"] = "; ".join(preflight_issues)
        recorder.emit("admission_stopped", reason="; ".join(preflight_issues))
        recorder.emit("run_ended", status="skipped", reason="; ".join(preflight_issues))
        doc["events"] = recorder.events
        doc["run"]["wall_end"] = recorder.now_s()
        doc["run"]["duration_s"] = max(0.0, recorder.now_s() - doc["run"]["wall_start"])
        tele_doc = _telemetry_document(telemetry_provider)
        if tele_doc is not None:
            doc["telemetry"] = tele_doc
        from . import fairness
        fairness.attach_fairness(doc)
        return doc

    stop_reason: list[str] = []
    admin_lock = {"closed": False, "reason": None, "trigger_event_seq": None}
    sessions: list[dict] = []
    sessions_by_id: dict[str, dict] = {}
    measurements_root: list[dict] = []
    cells_map: dict[tuple[str, str], list[dict]] = {}
    tasks: dict[str, asyncio.Task] = {}
    admitted: list[str] = []
    stats = {"total_turns": 0, "total_tokens": 0}

    def is_cancelled() -> bool:
        if cancel_event is not None and hasattr(cancel_event, "is_set") and cancel_event.is_set():
            return True
        if cancellation_flag is not None:
            try:
                return bool(cancellation_flag())
            except Exception:
                return False
        return False

    def budget_reason() -> str | None:
        if is_cancelled():
            return "cancelled"
        if admin_lock["closed"]:
            return "admission_closed"
        if cfg.get("max_total_turns") is not None and stats["total_turns"] >= cfg["max_total_turns"]:
            return "turn_budget_exhausted"
        if cfg.get("max_total_tokens") is not None and stats["total_tokens"] >= cfg["max_total_tokens"]:
            return "token_budget_exhausted"
        if cfg.get("time_budget_s") is not None and recorder.now_s() >= cfg["time_budget_s"]:
            return "time_budget_exhausted"
        if stop_reason:
            return stop_reason[0]
        return None

    def end_session(session: dict, reason: str):
        if session.get("_ended"):
            return
        session["_ended"] = True
        session["status"] = "completed" if reason == "completed" else "stopped"
        session["stop_reason"] = reason
        session["generation_final"] = session["_generation"]
        session.pop("_generation", None)
        session.pop("_messages", None)
        recorder.emit("session_ended", agent_id=session["agent_id"],
                      session_id=session["session_id"],
                      generation=session["generation_final"],
                      compactions=len(session.get("compactions") or []),
                      reason=reason)

    def admit_agent(trigger_event: dict | None = None, reason: str | None = None):
        if admin_lock["closed"]:
            return None
        if len(admitted) >= cx:
            recorder.emit("admission_stopped", reason="max_agents_reached",
                          trigger_event_seq=trigger_event["seq"] if trigger_event else None)
            return None
        ordinal = len(admitted) + 1
        agent_id = f"A{ordinal}"
        session_id = f"{agent_id}-session-{seed}"
        nonce = make_nonce(random.Random(f"{seed}:{agent_id}:{recorder.now_ns()}"))
        plan = _plan_for_agent(cfg, ordinal)
        sys_text = f"Agent {agent_id} trajectory session."
        seed_msgs = [{"role": "system", "content": sys_text}]
        if initial_ctx > 0:
            seed_chars = max(0, int(round(initial_ctx * 4.0)) - len(sys_text))
            if seed_chars > 0:
                seed_msgs.append({
                    "role": "user",
                    "content": _filler(seed_chars, f"{seed}:{agent_id}:seed"),
                })
        session = {
            "session_id": session_id,
            "agent_id": agent_id,
            "replicate": ordinal,
            "category": "mixed",
            "nonce": nonce,
            "attempt_index": 0,
            "engine_instance_id": cfg.get("engine_instance_id") or "unknown",
            "engine_state": cfg.get("engine_state") or "process_warm",
            "storage_state": cfg.get("storage_state") or "unknown",
            "generation": 0,
            "generation_initial": 0,
            "compactions": [],
            "measurements": [],
            "block_plan": plan,
            "rng_seed": f"{seed}:{agent_id}",
            "status": "active",
            "started_event_seq": None,
            "_generation": 0,
            "_messages": seed_msgs,
            "_context_tokens": max(0, initial_ctx),
            "_chars_per_token": 4.0,
            "_plan_index": 0,
            "_turn": 0,
            "_last_prompt_tokens": None,
            "_compactions_failed_once": False,
            "_ended": False,
        }
        session["started_event_seq"] = len(recorder.events)
        sessions.append(session)
        sessions_by_id[agent_id] = session
        admitted.append(agent_id)
        doc["run"]["block_plan"][agent_id] = plan
        ev = recorder.emit("session_admitted", agent_id=agent_id,
                           session_id=session_id, generation=0,
                           trigger_event_seq=(trigger_event["seq"] if trigger_event else None),
                           trigger_agent_id=(trigger_event.get("agent_id")
                                             if trigger_event else None),
                           reason=reason, initial_context_tokens=initial_ctx,
                           rng_seed=session["rng_seed"], cx_target=cx)
        tasks[agent_id] = asyncio.create_task(_agent_loop(session))
        return ev

    async def _agent_loop(session: dict) -> None:
        agent_id = session["agent_id"]
        session_id = session["session_id"]
        ordinal = session["replicate"]
        try:
            while True:
                reason = budget_reason()
                if reason:
                    end_session(session, reason)
                    return
                if (session["_generation"] >= cfg["max_cycles_per_agent"]
                        and not session.get("_deferred_pending")):
                    end_session(session, "completed")
                    return
                plan = session["block_plan"]
                if session["_plan_index"] >= len(plan):
                    # Extend plan deterministically if cycles need more blocks.
                    session["block_plan"] = _plan_for_agent(
                        dict(cfg, max_cycles_per_agent=session["_generation"] + 2),
                        ordinal)
                    plan = session["block_plan"]
                item = plan[session["_plan_index"]]
                category = item["category"]
                cycle = item["cycle"]
                block_no = item["block"]
                turn_no = session["_turn"] + 1
                # Trigger compaction BEFORE sending a block that would cross
                # the effective trigger (candidate crosses -> compact/defer).
                ctx = session["_context_tokens"]
                need_compact = (ctx >= effective_trigger
                                or ctx + block_inc > H)
                if need_compact and session["_compactions_failed_once"]:
                    end_session(session, "compaction_failed_no_progress")
                    return
                if need_compact:
                    ok = await _do_compaction(session, turn_no)
                    if not ok:
                        session["_compactions_failed_once"] = True
                        # retry deferred block exactly once against old history
                    else:
                        session["_compactions_failed_once"] = False
                        # Only the first successful compaction of the most
                        # recently admitted agent opens the next admission.
                        if (session["_generation"] == 1 and admitted
                                and agent_id == admitted[-1]):
                            if len(admitted) < cx:
                                admit_agent(trigger_event=recorder.events[-1],
                                            reason="first_compaction_of_last_admitted")
                            else:
                                recorder.emit("admission_stopped",
                                              reason="max_agents_reached",
                                              trigger_event_seq=recorder.events[-1]["seq"])
                    reason = budget_reason()
                    if reason:
                        end_session(session, reason)
                        return
                    session["_deferred_pending"] = True
                # send one block turn
                session["_turn"] = turn_no
                session["_plan_index"] += 1
                stats["total_turns"] += 1
                ctx_before = session["_context_tokens"]
                target_tokens = max(1, ctx_before + block_inc)
                messages = list(session["_messages"])
                prefix = f"[{agent_id} c{cycle} b{block_no} {category}] "
                existing_chars = growing._content_chars(messages)
                target_chars = int(round(target_tokens * session["_chars_per_token"]))
                need_chars = max(0, target_chars - existing_chars - len(prefix))
                user_text = prefix + _filler(
                    need_chars,
                    f"{seed}:{agent_id}:{cycle}:{block_no}:{session['_turn'] + 1}")
                messages.append({"role": "user", "content": user_text})
                prompt_id = f"{agent_id}-{category}-c{cycle}-b{block_no}-t{turn_no}"
                capability = _capability(capability_provider, category)
                spec_mode = capability["spec_mode"]
                if is_cancelled():
                    end_session(session, "cancelled")
                    return
                result, tele, meas = await _measured_call(
                    session, messages, prompt_id=prompt_id, category=category,
                    kind="productive", target_tokens=target_tokens,
                    cycle=cycle, block=block_no, turn=turn_no,
                    spec_mode=spec_mode, output_tokens=output_tokens,
                    temperature=temperature, top_p=top_p, top_k=top_k,
                    timeout=timeout, api_key=api_key, extra_body=extra_body,
                    seed=seed, endpoint=endpoint, model=model)
                if _is_refusal(result):
                    admin_lock["closed"] = True
                    admin_lock["reason"] = _result_error(result) or "refusal"
                    recorder.emit("refusal", agent_id=agent_id,
                                  session_id=session_id, reason=admin_lock["reason"])
                    recorder.emit("admission_stopped", reason="refusal",
                                  agent_id=agent_id)
                    end_session(session, "refusal")
                    return
                ok = bool(_get(result, "ok"))
                if not ok:
                    err = _result_error(result)
                    if is_context_length_error(err) or "context" in err.lower():
                        end_session(session, "context_limit")
                    else:
                        end_session(session, "error")
                    return
                # commit history and use server-reported token usage postflight
                ans = _get(result, "text")
                if not isinstance(ans, str):
                    ans = ""
                session["_messages"] = messages + [{"role": "assistant", "content": ans}]
                pt = growing._valid_int(_get(result, "prompt_tokens"))
                ct = growing._valid_int(_get(result, "completion_tokens"))
                if pt is not None and pt > 0:
                    rendered_chars = growing._content_chars(messages)
                    observed = rendered_chars / pt
                    if 0.5 <= observed <= 20.0:
                        session["_chars_per_token"] = observed
                    session["_context_tokens"] = pt + (ct or 0)
                else:
                    session["_context_tokens"] = ctx_before + block_inc
                session["_last_prompt_tokens"] = pt
                session["_deferred_pending"] = False
                if meas.get("context_off_target"):
                    recorder.emit("context_off_target", agent_id=agent_id,
                                  session_id=session_id, prompt_id=prompt_id,
                                  target_tokens=target_tokens, prompt_tokens=pt)
                if not meas.get("postflight_headroom_ok", True):
                    recorder.emit("postflight_headroom_violation",
                                  agent_id=agent_id, session_id=session_id,
                                  prompt_id=prompt_id, prompt_tokens=pt,
                                  completion_tokens=ct, hard_limit=H)
                    end_session(session, "postflight_headroom_violation")
                    return
                stats["total_tokens"] += (ct or 0)
                if is_cancelled():
                    end_session(session, "cancelled")
                    return
                if session["_generation"] >= cfg["max_cycles_per_agent"]:
                    end_session(session, "completed")
                    return
        except asyncio.CancelledError:
            recorder.emit("cancellation_observed", agent_id=agent_id,
                          session_id=session_id)
            end_session(session, "cancelled")
            raise
        except Exception as exc:
            recorder.emit("session_error", agent_id=agent_id,
                          session_id=session_id, error=f"{type(exc).__name__}: {exc}")
            end_session(session, "error")

    async def _measured_call(session: dict, messages: list[dict], *,
                             prompt_id: str, category: str, kind: str,
                             target_tokens: int, cycle: int, block: int,
                             turn: int, spec_mode: str, output_tokens: int,
                             temperature: float, top_p: float, top_k,
                             timeout: float, api_key, extra_body, seed: int,
                             endpoint: str, model: str):
        agent_id = session["agent_id"]
        session_id = session["session_id"]
        gen = session["_generation"]
        recorder.active_decode += 1
        peak = max(recorder.peak_active_decode, recorder.active_decode)
        recorder.peak_active_decode = peak
        active_start = recorder.active_decode
        recorder.emit("turn_started", agent_id=agent_id,
                      session_id=session_id, generation=gen,
                      turn=turn, cycle=cycle, block=block,
                      category=category, kind=kind, prompt_id=prompt_id,
                      spec_mode=spec_mode, active_decode=recorder.active_decode)
        start_ms = recorder.now_ms()
        tele = _observe_telemetry(telemetry_provider, recorder)
        try:
            result = await growing.stream_chat(
                endpoint, model, messages,
                max_tokens=output_tokens,
                temperature=temperature, top_p=top_p, top_k=top_k,
                seed=seed, timeout=timeout, api_key=api_key,
                category=category, prompt_id=prompt_id,
                extra_body=extra_body, capture_text=True)
        except asyncio.CancelledError:
            recorder.active_decode -= 1
            raise
        except Exception as exc:
            recorder.active_decode -= 1
            class _Err:
                ok = False
                error = f"{type(exc).__name__}: {exc}"
                timings = None
                prompt_tokens = None
                completion_tokens = None
                ttft_ms = None
                wall_ms = None
                finish_reason = None
                text = ""
                prompt_id = prompt_id
            result = _Err()
        end_ms = recorder.now_ms()
        recorder.active_decode = max(0, recorder.active_decode - 1)
        actual_pt = growing._valid_int(_get(result, "prompt_tokens"))
        actual_ct = growing._valid_int(_get(result, "completion_tokens"))
        context_off_target = bool(
            actual_pt is not None and target_tokens > 0
            and abs(actual_pt - target_tokens) / target_tokens
            > growing._CONTEXT_OFF_TARGET_LIMIT)
        postflight_headroom_ok = bool(
            actual_pt is None
            or (actual_pt <= H and actual_pt + (actual_ct or 0) <= H))
        prefix_state = "cold" if gen == 0 and kind == "productive" and turn == 1 else (
            "incremental" if gen > 0 or kind == "productive" else "unknown")
        measurement = _valid_measurement(
            agent_id, session_id, session["replicate"], generation=gen,
            cycle=cycle, block=block, turn=turn, category=category,
            stage=category if kind == "productive" else "compaction",
            kind=kind, spec_mode=spec_mode, target_tokens=target_tokens,
            prev_prompt_tokens=session["_last_prompt_tokens"],
            result=result, start_ms=start_ms, end_ms=end_ms,
            active_start=active_start, peak_active=peak, telemetry=tele,
            output_tokens=output_tokens if kind == "productive" else target_tokens,
            engine_instance_id=session["engine_instance_id"],
            engine_state=session["engine_state"],
            storage_state=session["storage_state"],
            prefix_state=prefix_state,
            extra_missing=(["prompt_tokens"] if _get(result, "prompt_tokens") is None else []))
        measurement["prompt_id"] = prompt_id
        measurement["category"] = category
        measurement["context_off_target"] = context_off_target
        measurement["postflight_headroom_ok"] = postflight_headroom_ok
        session["measurements"].append(measurement)
        measurements_root.append(measurement)
        cells_map.setdefault((category, measurement["stage"]), []).append(measurement)
        recorder.emit("turn_completed", agent_id=agent_id,
                      session_id=session_id, generation=gen,
                      turn=turn, cycle=cycle, block=block,
                      category=category, kind=kind, prompt_id=prompt_id,
                      status=measurement["status"],
                      prompt_tokens=measurement["prompt_tokens"],
                      completion_tokens=measurement["completion_tokens"],
                      wall_ms=measurement["wall_ms"],
                      context_off_target=context_off_target,
                      postflight_headroom_ok=postflight_headroom_ok,
                      active_decode=recorder.active_decode,
                      peak_active_decode=peak,
                      telemetry_status=tele.get("status"),
                      telemetry_reason=tele.get("reason"))
        return result, tele, measurement

    async def _do_compaction(session: dict, turn_no: int) -> bool:
        agent_id = session["agent_id"]
        session_id = session["session_id"]
        gen_before = session["_generation"]
        pre_tokens = session["_context_tokens"]
        pre_history = list(session["_messages"])
        compact_messages = pre_history + [{
            "role": "user",
            "content": ("Summarize the conversation into a compact working "
                        f"context of about {compact_to} tokens."),
        }]
        prompt_id = f"{agent_id}-compact-{len(session['compactions']) + 1}-g{gen_before}"
        recorder.emit("compaction_started", agent_id=agent_id,
                      session_id=session_id, generation=gen_before,
                      pre_tokens=pre_tokens, prompt_id=prompt_id)
        if is_cancelled():
            session["compactions"].append({
                "generation_before": gen_before, "generation_after": gen_before,
                "pre_tokens": pre_tokens, "post_tokens": pre_tokens,
                "compact_to": compact_to, "status": "cancelled",
                "reason": "cancelled", "prompt_id": prompt_id})
            end_session(session, "cancelled")
            return False
        result, tele, meas = await _measured_call(
            session, compact_messages, prompt_id=prompt_id,
            category="compaction", kind="compaction",
            target_tokens=max(1, pre_tokens), cycle=0, block=0,
            turn=turn_no, spec_mode="default", output_tokens=compact_to,
            temperature=temperature, top_p=top_p, top_k=top_k,
            timeout=timeout, api_key=api_key, extra_body=extra_body,
            seed=seed, endpoint=endpoint, model=model)
        summary = _get(result, "text")
        ok = (bool(_get(result, "ok")) and not _is_refusal(result)
              and isinstance(summary, str) and bool(summary.strip()))
        if not ok:
            reason = _result_error(result) or (
                "empty summary from model" if _get(result, "ok")
                else "compaction failed")
            session["compactions"].append({
                "generation_before": gen_before,
                "generation_after": gen_before,
                "pre_tokens": pre_tokens, "post_tokens": pre_tokens,
                "compact_to": compact_to, "discarded_tokens": 0,
                "summary_input_tokens": _get(result, "prompt_tokens"),
                "summary_output_tokens": _get(result, "completion_tokens"),
                "status": "failed", "reason": reason,
                "prompt_id": prompt_id})
            recorder.emit("compaction_failed", agent_id=agent_id,
                          session_id=session_id, generation=gen_before,
                          reason=reason, prompt_id=prompt_id,
                          pre_tokens=pre_tokens)
            if _is_refusal(result):
                admin_lock["closed"] = True
                admin_lock["reason"] = reason
                recorder.emit("refusal", agent_id=agent_id, session_id=session_id,
                              reason=reason)
                recorder.emit("admission_stopped", reason="refusal")
            return False
        if not isinstance(summary, str) or not summary.strip():
            raise RuntimeError("compaction summary validated empty after ok")
        system_msgs = [m for m in pre_history if m.get("role") == "system"]
        session["_messages"] = system_msgs + [{
            "role": "user",
            "content": f"[compact g{gen_before + 1}] {summary}",
        }]
        session["_context_tokens"] = min(compact_to, max(1, compact_to))
        session["_generation"] = gen_before + 1
        session["generation"] = session["_generation"]
        discarded = max(0, pre_tokens - compact_to)
        entry = {
            "generation_before": gen_before,
            "generation_after": session["_generation"],
            "pre_tokens": pre_tokens,
            "post_tokens": compact_to,
            "compact_to": compact_to,
            "discarded_tokens": discarded,
            "summary_input_tokens": _get(result, "prompt_tokens"),
            "summary_output_tokens": _get(result, "completion_tokens"),
            "status": "succeeded",
            "prompt_id": prompt_id,
        }
        session["compactions"].append(entry)
        ev = recorder.emit("compaction_succeeded", agent_id=agent_id,
                           session_id=session_id,
                           generation_before=gen_before,
                           generation=session["_generation"],
                           pre_tokens=pre_tokens, post_tokens=compact_to,
                           discarded_tokens=discarded,
                           prompt_id=prompt_id)
        entry["event_seq"] = ev["seq"]
        return True

    # --- run orchestration -------------------------------------------------
    try:
        admit_agent(trigger_event=None, reason="start")
        while tasks:
            reason = budget_reason()
            if reason:
                if not stop_reason:
                    stop_reason.append(reason)
                # Cooperative stop: agents finish their current measured turn
                # and observe the cancel/admission boundary themselves; never
                # abort a running stream_chat task mid-request.
            done, _ = await asyncio.wait(set(tasks.values()),
                                         return_when=asyncio.FIRST_COMPLETED)
            for sid, t in list(tasks.items()):
                if t in done:
                    try:
                        t.result()
                    except asyncio.CancelledError:
                        pass
                    tasks.pop(sid, None)
            if not tasks:
                break
    except asyncio.CancelledError:
        recorder.emit("cancellation_observed", agent_id=None, session_id=None)
        admin_lock["closed"] = True
        for t in tasks.values():
            t.cancel()
        await asyncio.gather(*tasks.values(), return_exceptions=True)
        doc["status"] = "partial"
        doc["partial_reason"] = "cancelled"

    for session in sessions:
        if not session.get("_ended"):
            end_session(session, "cancelled" if is_cancelled() else "completed")
    if is_cancelled() or any(s.get("stop_reason") == "cancelled" for s in sessions):
        doc["status"] = "partial"
        doc["partial_reason"] = doc.get("partial_reason") or "cancelled"
    if doc.get("status") == "complete" and any(
            s.get("stop_reason") == "postflight_headroom_violation" for s in sessions):
        doc["status"] = "partial"
        doc["partial_reason"] = "postflight_headroom_violation"
    # root measurements echo in chronological start order
    measurements_root.sort(key=lambda m: (m.get("start_monotonic_ms") or 0,
                                          m.get("session_id") or ""))
    doc["sessions"] = sessions
    doc["measurements"] = measurements_root
    doc["events"] = recorder.events
    # minimal valid cells per (category, stage) matching measurements
    cells = []
    for (cat, stage), ms in cells_map.items():
        first = ms[0]
        cells.append({
            "category": cat,
            "stage": stage,
            "target_context_tokens": first["target_context_tokens"],
            "replicate_count": len(ms),
            "rc_fill": RC_FILL_SENTINEL,
            "prefix_state": first.get("prefix_state", "unknown"),
            "status": "pass" if all(m.get("status") == "ok" for m in ms) else "incomplete",
        })
    doc["cells"] = cells
    final_reason = stop_reason[0] if stop_reason else (
        "refusal" if admin_lock["closed"] else "completed")
    if admin_lock["closed"]:
        recorder.emit("admission_stopped", reason="refusal",
                      reason_detail=admin_lock["reason"])
    recorder.emit("run_ended", status=doc.get("status", "complete"),
                  reason=final_reason, events=len(recorder.events),
                  measurements=len(measurements_root),
                  active_decode_peak=recorder.peak_active_decode)
    doc["events"] = recorder.events
    doc["run"]["wall_end"] = recorder.now_s()
    doc["run"]["duration_s"] = max(0.0, doc["run"]["wall_end"] - doc["run"]["wall_start"])
    doc["run"]["peak_active_decode"] = recorder.peak_active_decode
    doc["run"]["stop_reason"] = final_reason
    doc["run"]["event_count"] = len(recorder.events)
    doc["run"]["admitted_agents"] = list(admitted)
    if admin_lock["closed"]:
        doc["status"] = "partial"
        doc["partial_reason"] = f"refusal: {admin_lock['reason']}"
    tele_doc = _telemetry_document(telemetry_provider)
    if tele_doc is not None:
        doc["telemetry"] = tele_doc
    from . import fairness
    fairness.attach_fairness(doc)
    return doc


def summarize_trajectory(doc: dict) -> dict:
    """Matched wall-clock reductions + P0-5 fairness summary (honest gaps).

    Aggregate throughput uses the shared wall clock (run_started to run_ended),
    never the sum of per-turn durations.  Compaction/summary tokens are kept
    separate from productive output tokens; ``useful_completions_per_s`` is a
    completions/s rate from verified useful turns, while the old token rate
    lives under the honest name ``productive_output_tokens_per_s``.  Server
    KV/expert residency stays unknown when telemetry samples are unknown.
    """
    from . import fairness
    run = doc.get("run") or {}
    measurements = doc.get("measurements") or []
    if not measurements:
        for s in doc.get("sessions") or []:
            measurements.extend(s.get("measurements") or [])
    fair = fairness.fairness_summary(
        doc, power_series=doc.get("power_series"))
    unknown_kv = sum(1 for m in measurements
                     if (m.get("telemetry") or {}).get("status") == "unknown")
    wall_s = fair.get("wall_s")
    out = {
        "wall_s": wall_s,
        "productive_turns": fair.get("productive_turns"),
        "compaction_turns": fair.get("compaction_turns"),
        "productive_completion_tokens": fair.get("productive_completion_tokens"),
        "compaction_summary_tokens": fair.get("compaction_summary_tokens"),
        "useful_completions_per_s": fair.get("useful_completions_per_s"),
        "productive_output_tokens_per_s": fair.get(
            "productive_output_tokens_per_s"),
        "all_tokens_per_s": (
            (fair.get("productive_completion_tokens", 0)
             + fair.get("compaction_summary_tokens", 0)) / wall_s
            if wall_s else None),
        "per_agent": fair.get("per_agent"),
        "telemetry_unknown_turns": unknown_kv,
        "server_kv_status": ("unknown" if unknown_kv == len(measurements) and measurements
                             else ("partial" if unknown_kv else "reported")),
        "server_kv_reason": ("no valid telemetry samples" if unknown_kv else None),
    }
    out.update(fair)
    return out

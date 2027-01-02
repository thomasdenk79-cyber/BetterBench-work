"""Growing-loop runner for the ``smart-run/1`` protocol (BBA-3).

One session walks a category through ascending context stages S1..Sx.  Every
stage appends a new user turn consisting of exactly enough filler to hit the
stage's target context plus the category task; the server's own assistant
reply is replayed byte-for-byte between turns.  Because each (replicate,
category) pair gets a fresh session nonce, S1 is prefix-cold even on a warm
engine, while later stages should show incremental prefix reuse.

Loop order is fixed:

    1. replicate (outer)
    2. category (middle, rotated by one position per replicate)
    3. stage (inner, always ascending)

The runner never estimates evidence it does not have.  ``cache_n``,
``prompt_n`` and ``prompt_per_second`` come only from the server's raw
``timings`` block; without ``timings`` the measurement carries ``null`` plus a
``missing[]`` entry and ``prefix_state`` stays ``unknown``.  The prefill-rate
column is named ``incremental_prefill_tps`` from S2 on and applies to
``prompt_n`` (the newly processed part), never to the full prompt.

The document places ``cells[]`` at the root (beside ``run`` and ``sessions``),
as fixed by BBA-1.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import math
import random
import re
import time
from pathlib import Path

from . import checkpoint as checkpoint_mod
from . import cell_gate as gate_mod
from .cell_gate import (
    ACCEPTANCE_MIN_REPLICATES,
    MAX_SESSION_RESTARTS,
    SCREENING_MIN_REPLICATES,
    STATUS_INCOMPLETE,
    STATUS_NOT_ATTEMPTED_UPSTREAM_INVALID,
    STATUS_PASS,
    STATUS_SCREENING_PASS,
    GateVariant,
    OsCacheEvidence,
    WarmupEvidence,
    decide_after_stage_failure,
    evaluate_cv_gate,
    evaluate_warm_proof,
    median_diagnostic,
)
from .client import is_context_length_error, stream_chat
from .corpus import nonce as make_nonce
from .prefill import _filler, format_nonce_tag
from .smart_schema import (
    RC_FILL_SENTINEL,
    new_document,
)

GROWING_SOURCE_VERSION = 1
CATEGORY_TEMPLATE_VERSION = 2  # v2: added code category template
INCREMENTAL_COLUMN = "incremental_prefill_tps"
COLD_COLUMN = "prefill_tps"
S1_PREFIX_ANOMALY_STATUS = "anomaly_s1_prefix_reuse"
_ENGINE_STATES = ("first_after_load", "process_warm", "unknown")
_STORAGE_STATES = ("verified_warm", "unverified", "unknown")

# Short, versioned category tasks placed behind the filler in every stage's
# user turn.  These are NOT parity fixtures; only their hash enters the
# document so two runs can prove they used the same wording.
CATEGORY_TASKS = {
    "prose": "Continue this passage with two plain sentences.",
    "conv": "Reply to the conversation above in one short sentence.",
    "struct": 'Return one JSON object: {"ok": true, "note": "short"}.',
    "code": "Write a short correct Python function with one example.",
    "raw": "Reply with the single word: ok.",
}

_CONTEXT_OFF_TARGET_LIMIT = 0.05
_PREFIX_REUSE_MIN_SHARE = 0.95
_CHARS_PER_TOKEN = 4


def parse_stage_tokens(value) -> int:
    """Parse a stage as positive token count or ``1k``/``64k``/``250k`` form."""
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


def stage_label(tokens: int) -> str:
    """Canonical stage label: ``4k`` for 4096, else the decimal token count."""
    if tokens % 1024 == 0:
        return f"{tokens // 1024}k"
    return str(tokens)


def category_templates_descriptor() -> dict:
    canonical = json.dumps(CATEGORY_TASKS, sort_keys=True,
                           separators=(",", ":")).encode("utf-8")
    return {
        "version": CATEGORY_TEMPLATE_VERSION,
        "templates": dict(CATEGORY_TASKS),
        "sha256": hashlib.sha256(canonical).hexdigest(),
    }


def rotated_categories(categories: list[str], replicate: int) -> list[str]:
    """Category order for one replicate, rotated one position per replicate."""
    if not categories:
        return []
    offset = (replicate - 1) % len(categories)
    return list(categories[offset:] + categories[:offset])


def _valid_int(value) -> int | None:
    if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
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


def _timings_evidence(timings) -> tuple[int | None, int | None, float | None]:
    """(cache_n, prompt_n, prompt_per_second) strictly from raw timings."""
    if not isinstance(timings, dict):
        return None, None, None
    cache_n = _valid_int(timings.get("cache_n"))
    prompt_n = _valid_int(timings.get("prompt_n"))
    rate = None
    raw_rate = timings.get("prompt_per_second")
    if (prompt_n is not None and not isinstance(raw_rate, bool)
            and isinstance(raw_rate, (int, float))):
        try:
            r = float(raw_rate)
        except OverflowError:
            r = float("nan")
        if math.isfinite(r):
            rate = r
    return cache_n, prompt_n, rate


def prefix_state_for(stage_index: int, cache_n: int | None,
                     prev_prompt_tokens: int | None) -> str:
    """Honest prefix proof: incremental only at the documented 95% threshold."""
    if cache_n is None:
        return "unknown"
    if stage_index == 0:
        return "cold" if cache_n == 0 else "unknown"
    if prev_prompt_tokens is None or prev_prompt_tokens <= 0:
        return "unknown"
    if cache_n >= _PREFIX_REUSE_MIN_SHARE * prev_prompt_tokens:
        return "incremental"
    return "not_reused"


def _content_chars(messages: list[dict]) -> int:
    return sum(len(str(m.get("content", ""))) for m in messages)


def _approx_context_tokens(messages: list[dict]) -> int:
    return _content_chars(messages) // _CHARS_PER_TOKEN


_CANONICAL_INSTANCE_RE = re.compile(r"^pid:(\d+)@(.+)$")
_LEGACY_INSTANCE_RE = re.compile(r"^pid-(\d+)-start-(.+)$")


def canonical_engine_instance_id(value) -> str:
    """Normalise an engine instance id to the cell_gate contract.

    ``cell_gate._parse_pid_start_instance_id`` accepts only
    ``pid:<pid>@<start_time>`` with pid > 0 and a non-empty start time.  The
    older growing-side spelling ``pid-<pid>-start-<start_time>`` is converted
    to that canonical form; opaque strings are left untouched so the gate can
    reject them honestly instead of treating them as warm evidence.
    """
    if not isinstance(value, str) or not value.strip():
        return "unknown"
    text = value.strip()
    m = _CANONICAL_INSTANCE_RE.fullmatch(text)
    if m and int(m.group(1)) > 0 and m.group(2).strip():
        return f"pid:{int(m.group(1))}@{m.group(2).strip()}"
    m = _LEGACY_INSTANCE_RE.fullmatch(text)
    if m and int(m.group(1)) > 0 and m.group(2).strip():
        return f"pid:{int(m.group(1))}@{m.group(2).strip()}"
    return text


def resolve_adapter_evidence(adapter_evidence: dict | None,
                             engine_instance_id: str = "unknown",
                             engine_state: str = "unknown",
                             storage_state: str = "unknown") -> tuple[str, str, str]:
    """Resolve BBA-4 adapter evidence into honest smart-run/1 state fields.

    ``adapter_evidence=None`` keeps today's explicit defaults (all ``unknown``
    unless the caller supplied one).  Known keys are ``engine_instance_id``,
    ``engine_state``, ``storage_state``; the instance id may alternatively be
    supplied as ``pid`` plus ``start_time``/``started_at`` and is emitted in
    the canonical cell_gate format ``pid:<pid>@<start_time>``.
    Unrecognised or invalid states stay ``unknown`` rather than being invented.
    """
    if not isinstance(adapter_evidence, dict):
        return canonical_engine_instance_id(engine_instance_id), engine_state, storage_state
    ev = adapter_evidence
    eid = ev.get("engine_instance_id")
    if not isinstance(eid, str) or not eid.strip():
        pid = ev.get("pid")
        start = ev.get("start_time") or ev.get("started_at")
        if (isinstance(pid, int) and not isinstance(pid, bool) and pid > 0
                and isinstance(start, str) and start.strip()):
            eid = f"pid:{pid}@{start.strip()}"
        else:
            eid = engine_instance_id
    eid = canonical_engine_instance_id(eid)
    est = ev.get("engine_state")
    if est not in _ENGINE_STATES:
        est = engine_state if engine_state in _ENGINE_STATES else "unknown"
    sst = ev.get("storage_state")
    if sst not in _STORAGE_STATES:
        sst = storage_state if storage_state in _STORAGE_STATES else "unknown"
    return eid, est, sst


def _warmup_evidence_from_adapter(adapter_evidence: dict | None,
                                  instance_id: str,
                                  *,
                                  restart_detected: bool = False) -> WarmupEvidence:
    """Build WarmupEvidence from adapter evidence; missing fields stay absent."""
    ev = adapter_evidence if isinstance(adapter_evidence, dict) else {}
    passes = ev.get("warmup_passes", 0)
    if not isinstance(passes, int) or isinstance(passes, bool) or passes < 0:
        passes = 0
    raw_rates = ev.get("warmup_decode_rates") or ()
    rates: list[float] = []
    if isinstance(raw_rates, (list, tuple)):
        for v in raw_rates:
            if (isinstance(v, (int, float)) and not isinstance(v, bool)
                    and math.isfinite(float(v))):
                rates.append(float(v))
    eid = instance_id if instance_id and instance_id != "unknown" else None
    return WarmupEvidence(
        warmup_passes=passes,
        warmup_decode_rates=tuple(rates),
        engine_instance_id=eid,
        restart_detected=bool(ev.get("restart_detected", False) or restart_detected),
    )


def _os_cache_evidence_from_adapter(adapter_evidence: dict | None) -> OsCacheEvidence | None:
    if not isinstance(adapter_evidence, dict):
        return None
    nested = adapter_evidence.get("os_cache")
    src = nested if isinstance(nested, dict) else adapter_evidence
    keys = (
        ("arc_pre_gib", "arc_post_warmup_gib", "pagecache_pre_gib",
         "pagecache_post_warmup_gib"),
        ("arc_pre_gib", "arc_post_gib", "pagecache_pre_gib", "pagecache_post_gib"),
    )
    for names in keys:
        if all(isinstance(src.get(k), (int, float))
               and not isinstance(src.get(k), bool) for k in names):
            return OsCacheEvidence(*(float(src[k]) for k in names))
    return None


def _decode_rate_from_timings(timings) -> float | None:
    if not isinstance(timings, dict):
        return None
    pn, pm = timings.get("predicted_n"), timings.get("predicted_ms")
    if (isinstance(pn, (int, float)) and not isinstance(pn, bool)
            and isinstance(pm, (int, float)) and not isinstance(pm, bool)
            and math.isfinite(float(pn)) and math.isfinite(float(pm))
            and float(pn) > 0 and float(pm) > 0):
        return 1000.0 * float(pn) / float(pm)
    return None


def _cv_result_dict(cv) -> dict | None:
    if cv is None:
        return None
    return {
        "metric": cv.metric,
        "n": cv.n,
        "mean": cv.mean,
        "sample_std_ddof1": cv.sample_std_ddof1,
        "cv": cv.cv,
        "status": cv.status,
    }


def _rate_column(stage_index: int) -> str:
    return COLD_COLUMN if stage_index == 0 else INCREMENTAL_COLUMN


class ResumeWarmupFailed(RuntimeError):
    """Raised when the mandatory fresh warmup after resume did not succeed."""


async def _resume_warmup(endpoint: str, model: str, *,
                         temperature: float, top_p: float, top_k: int | None,
                         seed: int | None, timeout: float,
                         api_key: str | None, extra_body: dict | None,
                         rng: random.Random, log=None) -> None:
    """Fresh warmup request after a resumed run (BBA-6).

    Fail-closed: the success criterion is ``result.ok`` exactly like the
    calibration warmup path.  A failed resume warmup aborts before any
    resumed cell is measured; no acceptance cell may come from a run whose
    warmup did not succeed.
    """
    w_nonce = make_nonce(rng)
    body = (f"{format_nonce_tag(w_nonce)}Warmup after resume.\n\n"
            "Reply with the single word: ok.")
    result = await stream_chat(
        endpoint, model, [{"role": "user", "content": body}],
        max_tokens=1, temperature=temperature, top_p=top_p, top_k=top_k,
        seed=seed, category="warmup", prompt_id="resume-warmup",
        extra_body=extra_body, timeout=timeout, api_key=api_key,
    )
    state = "ok" if result.ok else f"failed: {result.error}"
    if log:
        log(f"[smart-run] resume warmup {state}")
    if not result.ok:
        raise ResumeWarmupFailed(
            f"resume warmup failed: {result.error or 'unknown error'}")


async def run_growing(endpoint: str, model: str, stages: list[int],
                      categories: list[str] | None = None, *,
                      replicates: int = 1, output_tokens: int = 256,
                      profile: str | dict | None = None,
                      profile_obj=None,
                      peer_group: str = "solo", client_count: int = 1,
                      temperature: float = 0.0, top_p: float = 0.95,
                      top_k: int | None = 20, seed: int | None = None,
                      timeout: float = 600.0, api_key: str | None = None,
                      extra_body: dict | None = None,
                      engine_instance_id: str = "unknown",
                      engine_state: str = "unknown",
                      storage_state: str = "unknown",
                      adapter_evidence: dict | None = None,
                      profile_hash: str | None = None,
                      binary_sha256: str | None = None,
                      pack_sha256: str | None = None,
                      checkpoint_path: str | Path | None = None,
                      resume: bool = False,
                      measure_client_overhead: bool = False,
                      sampler=None,
                      rng: random.Random | None = None,
                      trajectory: dict | None = None,
                      log=None) -> dict:
    """Run the BBA-3 growing loop and return a ``smart-run/1`` document.

    With ``trajectory`` supplied this same runner path executes the B3
    event-driven General/Standard trajectory (:mod:`betterbench.trajectory`).
    """
    if trajectory is not None:
        from . import trajectory as trajectory_mod
        options = dict(trajectory) if isinstance(trajectory, dict) else {}
        if profile is not None and "profile" not in options:
            options["profile"] = profile
        return await trajectory_mod.run_trajectory(endpoint, model, **options)
    cats = list(categories or list(CATEGORY_TASKS))
    if not cats:
        raise ValueError("at least one category is required")
    for cat in cats:
        if cat not in CATEGORY_TASKS:
            raise ValueError(f"unknown category: {cat!r}")
    if not isinstance(replicates, int) or isinstance(replicates, bool) or replicates < 1:
        raise ValueError("replicates must be an integer >= 1")
    parsed_stages = sorted(parse_stage_tokens(s) for s in stages)
    if not parsed_stages:
        raise ValueError("at least one stage is required")
    labels = [stage_label(t) for t in parsed_stages]
    if len(set(parsed_stages)) != len(parsed_stages):
        raise ValueError("stages must be unique")
    if len(set(labels)) != len(labels):
        raise ValueError("stage labels collide; choose distinct token counts")

    instance_change_events: list[dict] = []
    evidence_provider = adapter_evidence if callable(adapter_evidence) else None
    initial_evidence = evidence_provider() if evidence_provider else adapter_evidence
    engine_instance_id, engine_state, storage_state = resolve_adapter_evidence(
        initial_evidence, engine_instance_id, engine_state, storage_state)
    current_engine_instance_id = engine_instance_id
    os_cache_evidence = _os_cache_evidence_from_adapter(
        initial_evidence if isinstance(initial_evidence, dict) else None)
    identity_profile = profile_obj if profile_obj is not None else profile
    identity = checkpoint_mod.build_identity(
        profile=identity_profile, model=model, endpoint=endpoint,
        binary_sha256=binary_sha256, pack_sha256=pack_sha256,
        profile_hash_value=profile_hash)
    sessions: list[dict] = []
    all_measurements: list[dict] = []
    done_sessions: set[tuple[int, str]] = set()
    resumed = False
    if checkpoint_path is not None:
        if resume:
            loaded, warnings = checkpoint_mod.prepare_resume(
                checkpoint_path, identity)
            for warning in warnings:
                if log:
                    log(f"[smart-run] {warning}")
            sessions = loaded
            for prior in sessions:
                rep, cat = prior.get("replicate"), prior.get("category")
                if isinstance(rep, int) and isinstance(cat, str):
                    done_sessions.add((rep, cat))
                for m in prior.get("measurements", []):
                    if isinstance(m, dict):
                        all_measurements.append(m)
            resumed = True
        else:
            checkpoint_mod.reset_checkpoint(checkpoint_path)
    elif resume:
        raise ValueError("resume requires a checkpoint_path")

    rng = rng or random.Random()
    if resumed:
        await _resume_warmup(
            endpoint, model, temperature=temperature, top_p=top_p,
            top_k=top_k, seed=seed, timeout=timeout, api_key=api_key,
            extra_body=extra_body, rng=rng, log=log)
    doc = new_document()
    doc["run"] = {
        "rc_fill": None,
        "profile": profile,
        "growing_source_version": GROWING_SOURCE_VERSION,
        "category_templates": category_templates_descriptor(),
        "stages": [
            {"stage": lab, "target_context_tokens": tok}
            for lab, tok in zip(labels, parsed_stages)
        ],
        "categories": cats,
        "replicates": replicates,
        "output_tokens": output_tokens,
        "peer_group": peer_group,
        "client_count": client_count,
        "loop_order": "replicate>category_rotated>stage_ascending",
        "prefill_rate_columns": {
            lab: _rate_column(i) for i, lab in enumerate(labels)
        },
        "resumed": resumed,
    }
    if measure_client_overhead:
        sampler_overhead = None
        if sampler is not None:
            try:
                sampler_overhead = sampler.summary().get("overhead")
            except Exception:
                sampler_overhead = None
        doc["run"]["client_overhead"] = {
            "sampler_overhead": sampler_overhead,
            "render_ms": None,
            "render_ms_reason": ("growing rendert keinen Report; "
                                 "report_meta.render_ms misst den Report-Render"),
        }
    prev_end_mono: float | None = None

    for replicate in range(1, replicates + 1):
        for category in rotated_categories(cats, replicate):
            if (replicate, category) in done_sessions:
                continue
            attempt_index = 0
            attempt_nonces_for_session: list[str] = []
            while True:
                if evidence_provider is not None:
                    ev_now = evidence_provider()
                    new_eid, engine_state, storage_state = resolve_adapter_evidence(
                        ev_now, current_engine_instance_id, engine_state, storage_state)
                    if new_eid != current_engine_instance_id:
                        instance_change_events.append({
                            "session_id": (
                                f"r{replicate}-{category}" if attempt_index == 0
                                else f"r{replicate}-{category}-a{attempt_index}"),
                            "replicate": replicate,
                            "category": category,
                            "attempt_index": attempt_index,
                            "from": current_engine_instance_id,
                            "to": new_eid,
                        })
                    current_engine_instance_id = new_eid
                    ev_os = _os_cache_evidence_from_adapter(
                        ev_now if isinstance(ev_now, dict) else None)
                    if ev_os is not None:
                        os_cache_evidence = ev_os
                    adapter_evidence = ev_now if isinstance(ev_now, dict) else adapter_evidence
                session_nonce = make_nonce(rng)
                attempt_nonces_for_session.append(session_nonce)
                session_id = (f"r{replicate}-{category}" if attempt_index == 0
                              else f"r{replicate}-{category}-a{attempt_index}")
                task = CATEGORY_TASKS[category]
                messages: list[dict] = []
                measurements: list[dict] = []
                prev_prompt_actual: int | None = None
                last_answer_tokens = 0
                stopped: dict | None = None
                retry_requested = False
                # Observed characters per server token, bounded by a sane range;
                # updated after every completed stage from the actual prompt_tokens
                # so S2+ filler derives from the real token count rather than a
                # fixed 4-chars/token guess (BBA-3 review (A)).
                chars_per_token = float(_CHARS_PER_TOKEN)

                for stage_index, (target, label) in enumerate(
                        zip(parsed_stages, labels)):
                    # Mid-session engine instance change: end the session honestly
                    # (BBA-4 restart rule), never mix instances silently.
                    if evidence_provider is not None and stage_index > 0:
                        ev_now = evidence_provider()
                        new_eid, engine_state, storage_state = resolve_adapter_evidence(
                            ev_now, current_engine_instance_id, engine_state,
                            storage_state)
                        if new_eid != current_engine_instance_id:
                            change = {
                                "session_id": session_id,
                                "replicate": replicate,
                                "category": category,
                                "stage": label,
                                "attempt_index": attempt_index,
                                "from": current_engine_instance_id,
                                "to": new_eid,
                            }
                            instance_change_events.append(change)
                            decision = decide_after_stage_failure(
                                stages=labels,
                                failed_stage=label,
                                attempt_index=attempt_index,
                                max_restarts=MAX_SESSION_RESTARTS,
                                restart_detected=True,
                                attempt_nonces=tuple(attempt_nonces_for_session),
                            )
                            stopped = {
                                "stage": label,
                                "reason": "engine_instance_change",
                                "error": (
                                    f"engine instance {current_engine_instance_id!r} "
                                    f"changed to {new_eid!r}"),
                                "cascade_status": decision.status,
                                "cascade_reasons": list(decision.reasons),
                            }
                            retry_requested = decision.repeat_session
                            ev_os = _os_cache_evidence_from_adapter(
                                ev_now if isinstance(ev_now, dict) else None)
                            if ev_os is not None:
                                os_cache_evidence = ev_os
                            adapter_evidence = (
                                ev_now if isinstance(ev_now, dict)
                                else adapter_evidence)
                            break
                        current_engine_instance_id = new_eid
                    if stage_index == 0:
                        existing = _approx_context_tokens(messages)
                        need_tokens = target - existing
                        filler_chars = max(0, int(round(need_tokens * _CHARS_PER_TOKEN)))
                        prefix = format_nonce_tag(session_nonce)
                    else:
                        existing = _content_chars(messages) / chars_per_token
                        need_tokens = target - existing
                        task_overhead = len(task) + 2  # "\n\n" separator
                        filler_chars = max(
                            0, int(round(need_tokens * chars_per_token - task_overhead)))
                        prefix = ""
                    filler = _filler(filler_chars, f"{session_nonce}-{stage_index}") \
                        if filler_chars else ""
                    body = f"{prefix}{filler}"
                    if body:
                        body = f"{body}\n\n{task}"
                    else:
                        body = task
                    messages.append({"role": "user", "content": body})
                    request_chars = _content_chars(messages)

                    req_start_mono = time.monotonic()
                    start_ms = req_start_mono * 1000.0
                    between_ms = (max(0.0, (req_start_mono - prev_end_mono) * 1000.0)
                                  if prev_end_mono is not None else None)
                    result = await stream_chat(
                        endpoint, model, list(messages),
                        max_tokens=output_tokens, temperature=temperature,
                        top_p=top_p, top_k=top_k, seed=seed,
                        category=category,
                        prompt_id=f"{session_id}-{label}",
                        extra_body=extra_body, timeout=timeout, api_key=api_key,
                        capture_text=True,
                        **({"measure_overhead": True}
                           if measure_client_overhead else {}),
                    )
                    req_end_mono = time.monotonic()
                    prev_end_mono = req_end_mono
                    end_ms = max(start_ms, req_end_mono * 1000.0)

                    if not result.ok:
                        reason = ("context_limit"
                                  if is_context_length_error(result.error)
                                  else "error")
                        stopped = {
                            "stage": label,
                            "reason": reason,
                            "error": result.error,
                        }
                        if reason == "error":
                            decision = decide_after_stage_failure(
                                stages=labels,
                                failed_stage=label,
                                attempt_index=attempt_index,
                                max_restarts=MAX_SESSION_RESTARTS,
                                attempt_nonces=tuple(attempt_nonces_for_session),
                            )
                            stopped["cascade_status"] = decision.status
                            stopped["cascade_reasons"] = list(decision.reasons)
                            retry_requested = decision.repeat_session
                        if log:
                            log(f"[smart-run] {session_id} stopped at {label}: {reason}")
                        break

                    # Replay the captured answer byte-for-byte on the next turn.
                    answer_text = getattr(result, "text", None)
                    if not isinstance(answer_text, str):
                        answer_text = ""
                    messages.append({"role": "assistant", "content": answer_text})

                    timings = dict(result.timings) if isinstance(result.timings, dict) else None
                    cache_n, prompt_n, prefill_rate = _timings_evidence(timings)
                    prompt_tokens = _valid_int(result.prompt_tokens)
                    completion_tokens = _valid_int(result.completion_tokens)
                    missing: set[str] = set()

                    if prompt_tokens is None:
                        missing.add("prompt_tokens")
                    if completion_tokens is None:
                        missing.add("completion_tokens")
                    if timings is None:
                        missing.add("timings")
                    if cache_n is None:
                        missing.add("cache_n")
                    if prompt_n is None:
                        missing.add("prompt_n")

                    delta_context_tokens = None
                    if prompt_tokens is not None and prev_prompt_actual is not None:
                        delta_context_tokens = max(0, prompt_tokens - prev_prompt_actual)
                    elif prompt_tokens is not None and stage_index == 0:
                        delta_context_tokens = prompt_tokens
                    if delta_context_tokens is None:
                        missing.add("delta_context_tokens")

                    ttft_ms = _valid_num(result.ttft_ms)
                    wall_ms = _valid_num(result.wall_ms)
                    if ttft_ms is None:
                        missing.add("ttft_ms")
                    if wall_ms is None:
                        missing.add("wall_ms")

                    rate_col = _rate_column(stage_index)
                    if prefill_rate is None:
                        missing.add(rate_col)

                    prefix_state = prefix_state_for(
                        stage_index, cache_n, prev_prompt_actual)
                    if prompt_tokens is not None and prompt_tokens > 0:
                        observed = request_chars / prompt_tokens
                        if 0.5 <= observed <= 20.0:
                            chars_per_token = observed
                    status = "ok"
                    off_target = (prompt_tokens is not None and target > 0
                                  and abs(prompt_tokens - target) / target
                                  > _CONTEXT_OFF_TARGET_LIMIT)
                    if stage_index == 0 and cache_n is not None and cache_n > 0:
                        # S1 must be prefix-cold; a non-zero cache_n is a real
                        # isolation/nonce anomaly, not merely "no evidence".
                        status = S1_PREFIX_ANOMALY_STATUS
                    elif off_target:
                        status = "context_off_target"

                    finish_reason = result.finish_reason
                    if not isinstance(finish_reason, str) or not finish_reason.strip():
                        finish_reason = "unknown"

                    measurement = {
                        "session_id": session_id,
                        "replicate": replicate,
                        "category": category,
                        "stage": label,
                        "target_context_tokens": target,
                        "peer_group": peer_group,
                        "client_count": client_count,
                        "prompt_tokens": prompt_tokens,
                        "delta_context_tokens": delta_context_tokens,
                        "cache_n": cache_n,
                        "prompt_n": prompt_n,
                        "max_tokens": output_tokens,
                        "completion_tokens": completion_tokens,
                        "finish_reason": finish_reason,
                        "ttft_ms": ttft_ms,
                        "wall_ms": wall_ms,
                        "timings": timings,
                        "start_monotonic_ms": start_ms,
                        "end_monotonic_ms": end_ms,
                        "engine_instance_id": current_engine_instance_id,
                        "engine_state": engine_state,
                        "prefix_state": prefix_state,
                        "storage_state": storage_state,
                        "status": status,
                        "missing": sorted(missing),
                        rate_col: prefill_rate,
                    }
                    if measure_client_overhead:
                        ov = dict(getattr(result, "client_overhead", None) or {})
                        ov["between_requests_ms"] = between_ms
                        measurement["client_overhead"] = ov
                    measurements.append(measurement)
                    all_measurements.append(measurement)

                    prev_prompt_actual = prompt_tokens
                    last_answer_tokens = completion_tokens or 0
                    if prev_prompt_actual is None:
                        # Keep growth driven by actual answers even when the
                        # server omitted usage; measurement stays null/missing.
                        prev_prompt_actual = None
                        last_answer_tokens = completion_tokens or 0

                session = {
                    "session_id": session_id,
                    "replicate": replicate,
                    "category": category,
                    "nonce": session_nonce,
                    "attempt_index": attempt_index,
                    "engine_instance_id": current_engine_instance_id,
                    "measurements": measurements,
                }
                if stopped is not None:
                    session["stopped"] = stopped
                if checkpoint_path is not None:
                    # Only after the whole session finished; never mid-request.
                    if measure_client_overhead:
                        persist_ms = checkpoint_mod.append_session_timed(
                            checkpoint_path, session, identity)
                        session["client_overhead"] = {
                            "persist_ms": persist_ms,
                            "render_ms": None,
                            "render_ms_reason": ("growing rendert keinen Report; "
                                                 "report_meta.render_ms misst "
                                                 "den Report-Render"),
                        }
                    else:
                        checkpoint_mod.append_session(
                            checkpoint_path, session, identity)
                sessions.append(session)
                if retry_requested:
                    attempt_index += 1
                    continue
                break

    doc["run"]["instance_changes"] = list(instance_change_events)
    doc["sessions"] = sessions

    # Map every session nonce so a cell's attempt metadata is traceable.
    session_nonces_by_measurement = {}
    for session in sessions:
        sid = session.get("session_id")
        session_nonces_by_measurement[sid] = session.get("nonce")

    # cells[] lives at the ROOT of the document (BBA-1), aggregating replicate
    # measurements per (category, stage). BBA-4 gate evaluation is wired here:
    # the cell status/reasons come from cell_gate.evaluate_cv_gate, never from
    # a locally invented verdict.
    cells: list[dict] = []
    label_index = {label: i for i, label in enumerate(labels)}
    for category in cats:
        prev_prompt_by_stage: dict[int, int | None] = {}
        cat_sessions = [s for s in sessions if s.get("category") == category]
        for stage_index, (target, label) in enumerate(
                zip(parsed_stages, labels)):
            group = [m for m in all_measurements
                     if m["category"] == category and m["stage"] == label]
            if not group:
                # BBA-4 cascade: higher stages skipped after an upstream stage
                # stop of the same category get an honest cascade cell
                # (smart_schema exempts not_attempted_upstream_invalid cells
                # from the measurement binding).
                cascade_hits = []
                for s in cat_sessions:
                    stopped = s.get("stopped")
                    if not isinstance(stopped, dict):
                        continue
                    stopped_idx = label_index.get(stopped.get("stage"))
                    if stopped_idx is not None and stopped_idx < stage_index:
                        cascade_hits.append(s)
                if cascade_hits:
                    reps = sorted({
                        s.get("replicate") for s in cascade_hits
                        if isinstance(s.get("replicate"), int)
                    })
                    related = [
                        s for s in cat_sessions
                        if s.get("replicate") in reps
                    ]
                    attempt_idx = max(
                        (s.get("attempt_index", 0)
                         for s in related
                         if isinstance(s.get("attempt_index"), int)
                         and not isinstance(s.get("attempt_index"), bool)),
                        default=0)
                    nonces = []
                    for s in related:
                        nonce = s.get("nonce")
                        if isinstance(nonce, str) and nonce:
                            if nonce not in nonces:
                                nonces.append(nonce)
                    col = _rate_column(stage_index)
                    cells.append({
                        "category": category,
                        "stage": label,
                        "target_context_tokens": target,
                        "replicate_count": max(1, len(cascade_hits)),
                        "rc_fill": RC_FILL_SENTINEL,
                        "prefix_state": "unknown",
                        "prefix_states_uniform": False,
                        "prompt_tokens": [],
                        "cache_n": [],
                        "prompt_n": [],
                        col: [],
                        "statuses": [
                            STATUS_NOT_ATTEMPTED_UPSTREAM_INVALID
                        ] * max(1, len(cascade_hits)),
                        "status": STATUS_NOT_ATTEMPTED_UPSTREAM_INVALID,
                        "gate_reasons": ["upstream_stage_failed"],
                        "attempt_index": attempt_idx,
                        "attempt_nonces": nonces,
                        "instance_change_detected": False,
                        "gate": {
                            "status": STATUS_NOT_ATTEMPTED_UPSTREAM_INVALID,
                            "variant": None,
                            "replicates_used": 0,
                            "replicates_min": 0,
                            "replicates_max": 0,
                            "prefix_state": "unknown",
                            "prefix_states_uniform": False,
                            "decode_cv": None,
                            "prefill_cv": None,
                            "can_stop_early": False,
                            "acceptance_eligible": False,
                            "headline_eligible": False,
                            "thermal_label": "unknown thermal state",
                            "reasons": ["upstream_stage_failed"],
                            "attempt_index": attempt_idx,
                            "attempt_nonces": nonces,
                            "diagnostic_median": None,
                            "diagnostic_median_only": False,
                        },
                        "engine_state": "unknown",
                        "thermal_label": "unknown thermal state",
                        "headline_eligible": False,
                    })
                continue
            col = _rate_column(stage_index)
            states = [m["prefix_state"] for m in group]
            decode_rates = [_decode_rate_from_timings(m.get("timings"))
                            for m in group]
            prefill_rates = [m.get(col) for m in group]
            distinct_instances = {m.get("engine_instance_id") for m in group}
            reps = {m.get("replicate") for m in group}
            related_sessions = [
                s for s in cat_sessions if s.get("replicate") in reps
            ]
            session_instances = {
                s.get("engine_instance_id") for s in related_sessions
                if s.get("engine_instance_id") not in (None, "unknown")
            }
            instance_change_seen = any(
                isinstance(s.get("stopped"), dict)
                and s["stopped"].get("reason") == "engine_instance_change"
                for s in related_sessions
            )
            instance_changed = (
                len(distinct_instances) > 1
                or len(session_instances) > 1
                or instance_change_seen
            )
            # Attempt metadata per cell: all session attempts for the
            # contributing replicates (failed first attempts included) supply
            # the nonces and the highest attempt_index.
            attempt_index_cell = max(
                (s.get("attempt_index", 0) for s in related_sessions
                 if isinstance(s.get("attempt_index"), int)
                 and not isinstance(s.get("attempt_index"), bool)),
                default=0)
            cell_nonces: list[str] = []
            for s in related_sessions:
                nonce = s.get("nonce")
                if isinstance(nonce, str) and nonce and nonce not in cell_nonces:
                    cell_nonces.append(nonce)
            for m in group:
                nonce = session_nonces_by_measurement.get(m.get("session_id"))
                if isinstance(nonce, str) and nonce and nonce not in cell_nonces:
                    cell_nonces.append(nonce)
            attempt_nonces = tuple(cell_nonces)
            warmup_ev = _warmup_evidence_from_adapter(
                adapter_evidence if isinstance(adapter_evidence, dict) else None,
                current_engine_instance_id,
                restart_detected=instance_changed)
            first = group[0]
            prev_prompt = prev_prompt_by_stage.get(stage_index - 1)
            warm_proof = evaluate_warm_proof(
                warmup=warmup_ev,
                stage_index=stage_index,
                cache_n=first.get("cache_n"),
                prev_prompt_tokens=prev_prompt,
                os_cache=os_cache_evidence,
                observed_instance_id=(
                    first.get("engine_instance_id")
                    if first.get("engine_instance_id") not in (None, "unknown")
                    else None),
            )
            variant = (GateVariant.SMOKE_A if len(group) <= 1
                       else GateVariant.ACCEPTANCE_B)
            replicates_min = (SCREENING_MIN_REPLICATES
                              if len(group) >= SCREENING_MIN_REPLICATES
                              else len(group))
            replicates_max = max(ACCEPTANCE_MIN_REPLICATES, len(group))
            gate = evaluate_cv_gate(
                decode_rates=decode_rates,
                prefill_rates=prefill_rates,
                prefix_states=states,
                warm_proof=warm_proof,
                variant=variant,
                replicates_min=replicates_min,
                replicates_max=replicates_max,
                completed_rounds=len(group),
                attempt_index=attempt_index_cell,
                attempt_nonces=attempt_nonces,
                diagnostic_median=median_diagnostic(decode_rates),
            )
            gate_reasons = list(gate.reasons)
            cell_status = gate.status
            acceptance_eligible = gate.acceptance_eligible
            headline_eligible = gate.headline_eligible
            if instance_changed:
                gate_reasons.append("engine_instance_change_detected")
                # BBA-4: never mix engine instances in an acceptance cell.
                if cell_status in (STATUS_PASS, STATUS_SCREENING_PASS):
                    cell_status = STATUS_INCOMPLETE
                acceptance_eligible = False
                headline_eligible = False
            cells.append({
                "category": category,
                "stage": label,
                "target_context_tokens": target,
                "replicate_count": len(group),
                "rc_fill": RC_FILL_SENTINEL,
                "prefix_state": gate.prefix_state,
                "prefix_states_uniform": gate.prefix_states_uniform,
                "prompt_tokens": [m["prompt_tokens"] for m in group],
                "cache_n": [m["cache_n"] for m in group],
                "prompt_n": [m["prompt_n"] for m in group],
                col: [m.get(col) for m in group],
                "statuses": [m["status"] for m in group],
                "status": cell_status,
                "gate_reasons": gate_reasons,
                "attempt_index": gate.attempt_index,
                "attempt_nonces": list(gate.attempt_nonces),
                "instance_change_detected": instance_changed,
                "gate": {
                    "status": cell_status,
                    "variant": gate.variant,
                    "replicates_used": gate.replicates_used,
                    "replicates_min": gate.replicates_min,
                    "replicates_max": gate.replicates_max,
                    "prefix_state": gate.prefix_state,
                    "prefix_states_uniform": gate.prefix_states_uniform,
                    "decode_cv": _cv_result_dict(gate.decode_cv),
                    "prefill_cv": _cv_result_dict(gate.prefill_cv),
                    "can_stop_early": gate.can_stop_early,
                    "acceptance_eligible": acceptance_eligible,
                    "headline_eligible": headline_eligible,
                    "thermal_label": gate.thermal_label,
                    "reasons": gate_reasons,
                    "attempt_index": gate.attempt_index,
                    "attempt_nonces": list(gate.attempt_nonces),
                    "diagnostic_median": gate.diagnostic_median,
                    "diagnostic_median_only": gate.diagnostic_median_only,
                },
                "engine_state": warm_proof.engine_state,
                "thermal_label": warm_proof.thermal_label,
                "headline_eligible": headline_eligible,
            })
            prev_prompt_by_stage[stage_index] = first.get("prompt_tokens")
    doc["cells"] = cells
    return doc


async def smart_run(endpoint: str, model: str, stages: list[int],
                    categories: list[str] | None = None, **kwargs) -> dict:
    """Alias used by the CLI subcommand ``smart-run``."""
    return await run_growing(endpoint, model, stages, categories, **kwargs)


async def run_trajectory(endpoint: str, model: str, **kwargs) -> dict:
    """B3 canonical General/Standard trajectory on the same runner path."""
    return await run_growing(endpoint, model, [], None, trajectory=kwargs)

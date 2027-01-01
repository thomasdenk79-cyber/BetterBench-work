"""Fairness, useful-completions and per-task energy metrics (P0-5).

Definitions are binding (design ``fairness-metriken-design-20261231-hy41.md``):

* ``usefulness_of(m)`` is tri-state ``verified | not_useful | unknown`` with an
  explicit reason.  A turn is only ``verified`` when it is a productive turn
  whose result is ``ok``, finished with ``finish_reason == "stop"``, was not
  context-off-target and satisfies postflight headroom; missing signals are
  ``unknown`` (never guessed), truncation/error/refusal/cancel are
  ``not_useful``.
* The primary fairness index is Jain over
  ``r_i = useful_completions_i / active_agent_time_i`` where active agent time
  comes from ``session_admitted`` -> ``session_ended`` events, restricted to
  matched strata ``(category, cycle, block)`` in which every admitted agent has
  the same positive number of productive turns.  Missing/mismatched strata are
  listed in ``missing_strata`` and never zero-filled.
* Aggregate rates use the shared wall clock ``run_started -> run_ended`` (or
  ``run.duration_s``), never the sum of per-turn durations.  Token types are
  kept separate: productive decode output tokens, compaction summary tokens
  and prompt tokens.
* Energy per useful task uses the full-run power window over all GPU UUIDs and
  is only reported when every GPU is covered with full coverage; a missing GPU
  or partial coverage yields ``None`` + reason.  Per-agent energy is ``None``
  with a reason whenever agents overlap or no verified attribution basis
  exists; shared GPU power is never split proportionally by invention.
"""
from __future__ import annotations

import math
from typing import Any

from . import power

VERIFIED = "verified"
NOT_USEFUL = "not_useful"
UNKNOWN = "unknown"
SHARED_ENERGY_REASON = "shared GPU power not attributable to overlapping agents"


def _num(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        f = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return f if math.isfinite(f) else None


def _int(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value


def _events_measurements(doc: dict) -> tuple[list[dict], list[dict]]:
    events = doc.get("events")
    events = events if isinstance(events, list) else []
    measurements = doc.get("measurements")
    if not isinstance(measurements, list) or not measurements:
        measurements = []
        for sess in doc.get("sessions") or []:
            if isinstance(sess, dict):
                for m in sess.get("measurements") or []:
                    if isinstance(m, dict):
                        measurements.append(m)
    measurements = [m for m in measurements if isinstance(m, dict)]
    return events, measurements


def _session_map(sessions: list | None) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for sess in sessions or []:
        if not isinstance(sess, dict):
            continue
        for key in ("session_id", "agent_id"):
            val = sess.get(key)
            if isinstance(val, str) and val:
                out.setdefault(f"{key}:{val}", sess)
    return out


def _quality_source(m: dict) -> str | None:
    """Provenance of an explicit quality_verified=True (setter/source)."""
    for key in ("quality_verified_source", "quality_source",
                "quality_verified_by"):
        val = m.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return None


# OC-Q-02 source taxonomy: these exact tokens name non-live/test provenance.
# They never verify quality on a document that is not explicitly marked
# synthetic/fixture; a declared real verifier (e.g. "captured_model_text" or
# a named verifier id) is accepted with its provenance.
NON_LIVE_QUALITY_SOURCES = frozenset(
    {"fixture", "synthetic", "mock", "placeholder", "test"})


def _doc_marks_synthetic(m: dict, doc: dict | None) -> bool:
    """True only when the measurement or its run document is explicitly
    marked synthetic/fixture (``synthetic: true`` or a fixture ``source``)."""
    for owner in (m, doc):
        if not isinstance(owner, dict):
            continue
        if owner.get("synthetic") is True:
            return True
        src = owner.get("source")
        if (isinstance(src, str)
                and src.strip().lower() in NON_LIVE_QUALITY_SOURCES):
            return True
    return False


def usefulness_of(m: dict, events: list | None = None,
                  sessions: list | None = None,
                  doc: dict | None = None) -> tuple[str, str]:
    """Classify one turn as ``verified``, ``not_useful`` or ``unknown``.

    ``doc`` supplies the run-document context for the OC-Q-02 source
    taxonomy: a non-live quality source (``fixture``/``synthetic``/…) only
    verifies on a document explicitly marked synthetic/fixture.
    """
    if not isinstance(m, dict):
        return UNKNOWN, "measurement is not an object"
    kind = m.get("kind")
    if kind != "productive":
        return NOT_USEFUL, f"not a productive turn (kind={kind!r})"
    agent = m.get("agent_id")
    session_id = m.get("session_id")

    # Refusal / cancellation / postflight violation flags from events or the
    # owning session make the turn not useful (evidence, not a guess).
    prompt_id = m.get("prompt_id")
    for ev in events or []:
        if not isinstance(ev, dict):
            continue
        etype = ev.get("event")
        if not isinstance(etype, str):
            continue
        ev_prompt = ev.get("prompt_id")
        if (prompt_id is not None and ev_prompt is not None
                and ev_prompt != prompt_id):
            continue
        same_agent = agent is not None and ev.get("agent_id") == agent
        same_session = (session_id is not None
                        and ev.get("session_id") == session_id)
        same_turn = (prompt_id is not None and ev_prompt == prompt_id)
        matched = same_agent or same_session or same_turn
        if etype == "refusal" and matched:
            return NOT_USEFUL, "refusal event for this agent/session"
        if (etype == "admission_stopped" and ev.get("reason") == "refusal"
                and same_agent):
            return NOT_USEFUL, "admission stopped by refusal"
        if etype in ("cancellation_observed", "cancelled", "cancel") and matched:
            return NOT_USEFUL, "cancellation event for this agent/session"
        if etype == "postflight_headroom_violation" and matched:
            return NOT_USEFUL, "postflight_headroom_violation event"
        if etype == "session_error" and matched:
            return NOT_USEFUL, "session_error event for this agent/session"
        if etype == "compaction_failed" and (matched or same_turn):
            return NOT_USEFUL, "compaction_failed event for this agent/session"
        if etype == "context_off_target" and matched:
            return NOT_USEFUL, "context_off_target event"
    for key, sess in _session_map(sessions).items():
        if not isinstance(sess, dict):
            continue
        if key == f"agent_id:{agent}" or key == f"session_id:{session_id}":
            reason = sess.get("stop_reason")
            if reason in ("refusal", "cancelled", "postflight_headroom_violation"):
                return NOT_USEFUL, f"session stop_reason: {reason}"
            if reason == "compaction_failed_no_progress":
                return NOT_USEFUL, "session stopped: compaction_failed_no_progress"

    status = m.get("status")
    finish = m.get("finish_reason")
    finish_text = (finish.strip().lower()
                   if isinstance(finish, str) and finish.strip() else None)
    ctx_off = m.get("context_off_target")
    headroom = m.get("postflight_headroom_ok")
    quality_present = "quality_verified" in m
    quality = m.get("quality_verified") if quality_present else None

    # Proven not-useful signals take precedence over missing-signal unknowns.
    if status == "error":
        return NOT_USEFUL, "measurement status: error"
    if finish_text is not None and finish_text != "stop":
        return NOT_USEFUL, f"finish_reason: {finish_text}"
    if ctx_off is True:
        return NOT_USEFUL, "context_off_target is true"
    if headroom is False:
        return NOT_USEFUL, "postflight_headroom_ok is false"
    if quality is False:
        return NOT_USEFUL, "quality_verified is false"
    if m.get("empty_response") is True:
        return UNKNOWN, "empty_response: result.ok=true but empty assistant text"

    # Missing/unverifiable signals -> unknown (never silently useful).
    if status != "ok":
        if status is None or status == "":
            return UNKNOWN, "measurement status missing"
        if status == "unknown":
            return UNKNOWN, "measurement status unknown"
        return UNKNOWN, f"measurement status not verifiable: {status!r}"
    if finish_text is None:
        return UNKNOWN, "finish_reason missing"
    if "context_off_target" not in m or ctx_off is None:
        return UNKNOWN, "context_off_target missing"
    if not isinstance(ctx_off, bool):
        return UNKNOWN, f"context_off_target invalid: {ctx_off!r}"
    if "postflight_headroom_ok" not in m or headroom is None:
        return UNKNOWN, "postflight_headroom_ok missing"
    if not isinstance(headroom, bool):
        return UNKNOWN, f"postflight_headroom_ok invalid: {headroom!r}"
    if not quality_present:
        return UNKNOWN, "quality_verified missing (no quality verification)"
    if quality is None:
        return UNKNOWN, "quality_verified missing (null)"
    if not isinstance(quality, bool):
        return UNKNOWN, f"quality_verified invalid: {quality!r}"
    if quality is True:
        source = _quality_source(m)
        if not source:
            return UNKNOWN, ("quality_verified true without provenance "
                             "(quality_verified_source missing)")
        # OC-Q-02: non-live/test provenance never verifies on a document
        # that is not explicitly marked synthetic/fixture -> quality stays
        # unknown (None), never silently useful.
        if (source.strip().lower() in NON_LIVE_QUALITY_SOURCES
                and not _doc_marks_synthetic(m, doc)):
            return UNKNOWN, (f"quality_verified true with non-live source "
                             f"{source!r} on a non-synthetic document "
                             f"(quality_verified=None/unknown)")
        return VERIFIED, (f"productive stop with verified context/headroom/"
                          f"quality (source={source})")
    return NOT_USEFUL, "quality_verified is false"


def annotate_measurements(doc: dict) -> None:
    """Attach tri-state usefulness/usefulness_reason to every measurement."""
    events, measurements = _events_measurements(doc)
    sessions = doc.get("sessions") if isinstance(doc.get("sessions"), list) else []
    seen: set[int] = set()
    for m in measurements:
        state, reason = usefulness_of(m, events, sessions, doc)
        m["usefulness"] = state
        m["usefulness_reason"] = reason
        seen.add(id(m))
    for sess in sessions:
        if not isinstance(sess, dict):
            continue
        for m in sess.get("measurements") or []:
            if not isinstance(m, dict) or id(m) in seen:
                continue
            state, reason = usefulness_of(m, events, sessions, doc)
            m["usefulness"] = state
            m["usefulness_reason"] = reason


def _admitted_agents(events: list[dict], doc: dict,
                     measurements: list[dict]) -> list[str]:
    agents: list[str] = []
    for ev in events:
        if not isinstance(ev, dict) or ev.get("event") != "session_admitted":
            continue
        aid = ev.get("agent_id") or ev.get("session_id")
        if isinstance(aid, str) and aid and aid not in agents:
            agents.append(aid)
    if not agents:
        run = doc.get("run") if isinstance(doc.get("run"), dict) else {}
        listed = run.get("admitted_agents")
        if isinstance(listed, list):
            agents = [str(a) for a in listed if isinstance(a, str) and a
                      and str(a) not in agents]
    if not agents:
        for m in measurements:
            aid = m.get("agent_id") or m.get("session_id")
            if isinstance(aid, str) and aid and aid not in agents:
                agents.append(aid)
    return agents


def agent_active_details(events: list[dict],
                        agents: list[str] | None = None) -> dict[str, dict]:
    """Active agent time T_i from session_admitted -> session_ended t_ns."""
    starts: dict[str, int] = {}
    ends: dict[str, int] = {}
    order: list[str] = []
    for ev in events or []:
        if not isinstance(ev, dict):
            continue
        aid = ev.get("agent_id") or ev.get("session_id")
        if not isinstance(aid, str) or not aid:
            continue
        t_ns = ev.get("t_ns")
        if not isinstance(t_ns, (int, float)) or isinstance(t_ns, bool):
            continue
        t_ns = int(t_ns)
        if ev.get("event") == "session_admitted":
            if aid not in starts:
                starts[aid] = t_ns
                order.append(aid)
        elif ev.get("event") == "session_ended":
            if aid not in ends:
                ends[aid] = t_ns
    wanted = list(agents) if agents is not None else order
    out: dict[str, dict] = {}
    for aid in wanted:
        start = starts.get(aid)
        end = ends.get(aid)
        if start is None:
            out[aid] = {"active_s": None, "start_ns": None, "end_ns": end,
                        "reason": "session_admitted event missing"}
        elif end is None:
            out[aid] = {"active_s": None, "start_ns": start, "end_ns": None,
                        "reason": "session_ended event missing"}
        elif end < start:
            out[aid] = {"active_s": None, "start_ns": start, "end_ns": end,
                        "reason": "session_ended precedes session_admitted"}
        else:
            out[aid] = {"active_s": (end - start) / 1e9,
                        "start_ns": start, "end_ns": end, "reason": None}
    return out


def active_agent_intervals(events: list[dict],
                           agents: list[str] | None = None) -> dict[str, float]:
    """Return valid active durations T_i in seconds per agent."""
    details = agent_active_details(events, agents)
    return {aid: d["active_s"] for aid, d in details.items()
            if d.get("active_s") is not None}


def stratum_key(m: dict) -> str:
    cat = m.get("category") or m.get("stage") or "unknown"
    cycle = m.get("cycle")
    block = m.get("block")
    return f"{cat}:c{cycle}:b{block}"


def matched_strata(measurements: list[dict],
                   agents: list[str]) -> tuple[list[str], list[dict]]:
    """Common strata with equal positive productive turn counts per agent."""
    agents = [str(a) for a in agents]
    if not agents:
        return [], []
    counts: dict[str, dict[str, int]] = {}
    order: list[str] = []
    for m in measurements:
        if not isinstance(m, dict) or m.get("kind") != "productive":
            continue
        key = stratum_key(m)
        aid = m.get("agent_id") or m.get("session_id")
        if not isinstance(aid, str) or not aid:
            continue
        if key not in counts:
            counts[key] = {}
            order.append(key)
        counts[key][aid] = counts[key].get(aid, 0) + 1
    matched: list[str] = []
    missing: list[dict] = []
    for key in order:
        per_agent = counts.get(key, {})
        absent = [a for a in agents if per_agent.get(a, 0) <= 0]
        if absent:
            for a in absent:
                missing.append({"agent": a, "stratum": key,
                                "reason": "no productive turn in stratum"})
            continue
        values = {a: per_agent[a] for a in agents}
        if len(set(values.values())) > 1:
            expected = max(values.values())
            for a in agents:
                if values[a] != expected:
                    missing.append({
                        "agent": a, "stratum": key,
                        "reason": (f"turn_count_mismatch: {values[a]} vs "
                                   f"expected {expected}")})
            continue
        matched.append(key)
    return matched, missing


def jain(values: list[float]) -> float | None:
    """Jain fairness index over a non-negative rate vector; None if invalid."""
    vals: list[float] = []
    for v in values or []:
        f = _num(v)
        if f is None or f < 0:
            return None
        vals.append(f)
    if len(vals) < 2:
        return None
    total = sum(vals)
    sq = sum(v * v for v in vals)
    if total <= 0 or sq <= 0:
        return None
    return (total * total) / (len(vals) * sq)


def concurrency_intervals(events: list[dict]) -> list[dict]:
    """Event-derived dwell intervals with their concurrency level c(t)."""
    points: list[tuple[int, int, int]] = []
    for idx, ev in enumerate(events or []):
        if not isinstance(ev, dict):
            continue
        etype = ev.get("event")
        t_ns = ev.get("t_ns")
        if etype not in ("session_admitted", "session_ended"):
            continue
        if not isinstance(t_ns, (int, float)) or isinstance(t_ns, bool):
            continue
        delta = 1 if etype == "session_admitted" else -1
        points.append((int(t_ns), idx, delta))
    if not points:
        return []
    points.sort(key=lambda x: (x[0], x[1]))
    intervals: list[dict] = []
    level = 0
    prev_t = points[0][0]
    i = 0
    while i < len(points):
        t = points[i][0]
        if t > prev_t and level >= 1:
            intervals.append({"start_ns": prev_t, "end_ns": t,
                              "level": level,
                              "duration_s": (t - prev_t) / 1e9})
        while i < len(points) and points[i][0] == t:
            level = max(0, level + points[i][2])
            i += 1
        prev_t = t
    return intervals


def _parse_power_series(doc: dict, power_series: dict | None) -> dict | None:
    if isinstance(power_series, dict):
        return power_series
    ps = doc.get("power_series")
    return ps if isinstance(ps, dict) else None


def _full_run_window(doc: dict, series: dict | None) -> tuple[float | None,
                                                              float | None]:
    pe = doc.get("power_energy")
    if isinstance(pe, dict):
        total = pe.get("total")
        if isinstance(total, dict):
            start = _num(total.get("start"))
            end = _num(total.get("end"))
            if start is not None and end is not None and end > start:
                return start, end
    if not isinstance(series, dict):
        return None, None
    start = _num(series.get("t0_epoch_s"))
    dur = _num(series.get("duration_s"))
    if start is not None and dur is not None and dur > 0:
        return start, start + dur
    return None, None


def _decode_tokens_seconds(m: dict) -> tuple[float | None, float | None]:
    if m.get("status") != "ok":
        return None, None
    tokens = _num(m.get("completion_tokens"))
    wall = _num(m.get("wall_ms"))
    ttft = _num(m.get("ttft_ms"))
    if tokens is None or tokens <= 0 or wall is None or ttft is None:
        return None, None
    decode_s = (wall - ttft) / 1000.0
    if decode_s <= 0:
        return None, None
    return tokens, decode_s


def _wall_s(doc: dict, events: list[dict]) -> float | None:
    run = doc.get("run") if isinstance(doc.get("run"), dict) else {}
    wall = _num(run.get("duration_s"))
    if wall is not None and wall >= 0:
        return wall
    start = end = None
    for ev in events:
        if not isinstance(ev, dict):
            continue
        t_ns = _num(ev.get("t_ns"))
        if t_ns is None:
            continue
        if ev.get("event") == "run_started" and start is None:
            start = t_ns
        elif ev.get("event") == "run_ended":
            end = t_ns
    if start is not None and end is not None and end >= start:
        return (end - start) / 1e9
    return None


def _energy_summary(doc: dict, series: dict | None, n_useful: int) -> dict:
    out = {
        "energy_per_useful_task_j": None,
        "energy_j": None,
        "energy_coverage_fraction": None,
        "energy_basis": None,
        "energy_reason": None,
        "energy_gpus_missing": [],
    }
    if not isinstance(series, dict) or not series.get("available"):
        out["energy_reason"] = (
            series.get("reason") if isinstance(series, dict) else
            "no power series supplied (all_gpus_covered=false)")
        return out
    start, end = _full_run_window(doc, series)
    if start is None or end is None:
        out["energy_reason"] = "full-run epoch window unavailable (power t0/duration missing)"
        return out
    win = power.energy_windows(series, {"full_run": {
        "start": start, "end": end,
        "tokens": n_useful if n_useful > 0 else None,
        "token_basis": "useful_completions"}})["full_run"]
    energy_j = _num(win.get("energy_j"))
    duration = _num(win.get("duration_s"))
    covered = _num(win.get("covered_s"))
    coverage = (max(0.0, min(1.0, covered / duration))
                if covered is not None and duration and duration > 0 else None)
    out["energy_j"] = energy_j
    out["energy_coverage_fraction"] = coverage
    out["energy_gpus_missing"] = list(win.get("gpus_missing") or [])
    if energy_j is None:
        out["energy_reason"] = win.get("reason") or "no power energy in window"
        return out
    if win.get("all_gpus_covered") is not True:
        out["energy_reason"] = ("gpus_missing: "
                                + ", ".join(out["energy_gpus_missing"] or ["unknown"]))
        return out
    if coverage is None or coverage < 0.999999:
        out["energy_reason"] = (f"power coverage incomplete "
                                f"(coverage_fraction={coverage})")
        return out
    if n_useful <= 0:
        out["energy_reason"] = "no useful completions (N_useful=0)"
        return out
    out["energy_per_useful_task_j"] = energy_j / n_useful
    out["energy_basis"] = "measured_wall_gpu"
    return out


def _per_agent_energy(doc: dict, series: dict | None, agents: list[str],
                      lifetimes: dict[str, dict],
                      intervals: list[dict]) -> dict[str, dict]:
    # An agent is isolated only when no concurrency interval above 1 overlaps
    # its active interval.  Overlap -> shared GPU power is never allocated.
    max_level = max([i["level"] for i in intervals] or [0])
    detailed = agent_active_details(doc.get("events") or [], agents)
    out: dict[str, dict] = {}
    run = doc.get("run") if isinstance(doc.get("run"), dict) else {}
    offset = _num(run.get("wall_offset_s"))
    for aid in agents:
        d = detailed.get(aid, {})
        if d.get("active_s") is None:
            out[aid] = {"agent_id": aid, "energy_j": None, "basis": None,
                        "reason": d.get("reason") or "active time unknown"}
            continue
        if max_level > 1:
            out[aid] = {"agent_id": aid, "energy_j": None, "basis": None,
                        "reason": SHARED_ENERGY_REASON}
            continue
        if not isinstance(series, dict) or not series.get("available"):
            out[aid] = {"agent_id": aid, "energy_j": None, "basis": None,
                        "reason": "no GPU power series available"}
            continue
        start_s = end_s = None
        if offset is not None:
            start_s = offset + d["start_ns"] / 1e9
            end_s = offset + d["end_ns"] / 1e9
        elif len(agents) == 1:
            start_s, end_s = _full_run_window(doc, series)
        if start_s is None or end_s is None or end_s <= start_s:
            out[aid] = {"agent_id": aid, "energy_j": None, "basis": None,
                        "reason": ("per-agent energy requires verified epoch "
                                   "mapping for isolated intervals")}
            continue
        win = power.energy_windows(series, {"agent": {
            "start": start_s, "end": end_s}})["agent"]
        e = _num(win.get("energy_j"))
        dur = _num(win.get("duration_s"))
        cov = _num(win.get("covered_s"))
        coverage = (max(0.0, min(1.0, cov / dur))
                    if cov is not None and dur and dur > 0 else None)
        if e is None or win.get("all_gpus_covered") is not True \
                or coverage is None or coverage < 0.999999:
            out[aid] = {"agent_id": aid, "energy_j": None, "basis": None,
                        "reason": ("isolated per-agent energy unavailable: "
                                   + (win.get("reason")
                                      or f"gpus_missing={win.get('gpus_missing')}"
                                      or f"coverage_fraction={coverage}"))}
            continue
        out[aid] = {"agent_id": aid, "energy_j": e,
                    "basis": "measured_wall_gpu_isolated", "reason": None}
    return out


def _ttfa_summary(measurements: list[dict]) -> dict:
    vals: list[float] = []
    n_negative = 0
    for m in measurements:
        if not isinstance(m, dict):
            continue
        v = _num(m.get("ttfa_ms"))
        if v is None:
            continue
        if v < 0:
            n_negative += 1
            continue
        vals.append(v)
    if n_negative:
        return {"value": None,
                "reason": f"negative ttfa_ms rejected ({n_negative} measurement(s) < 0)",
                "ttfa_n": 0}
    n = len(vals)
    if n == 0:
        return {"value": None, "reason": "ttfa_ms not captured in trajectory measurements",
                "ttfa_n": 0}
    return {"value": sum(vals) / n, "unit": "ms", "ttfa_n": n,
            "basis": "mean of measurements[].ttfa_ms"}


def _itl_summary(measurements: list[dict]) -> dict:
    gaps: list[float] = []
    n_turns = 0
    n_negative = 0
    chunkings: set[str] = set()
    used_keys: set[str] = set()
    for m in measurements:
        if not isinstance(m, dict):
            continue
        n_turns += 1
        chunking = m.get("chunking")
        if isinstance(chunking, str) and chunking.strip():
            chunkings.add(chunking.strip())
        # client.py copies update_gaps_ms into raw_delivery_gaps_ms; take
        # exactly ONE array per measurement so no gap is double counted.
        key = "update_gaps_ms"
        raw = m.get(key)
        if not (isinstance(raw, list) and raw):
            key = "raw_delivery_gaps_ms"
            raw = m.get(key)
        if isinstance(raw, list):
            used_keys.add(key)
            for g in raw:
                if isinstance(g, (int, float)) and not isinstance(g, bool):
                    if g < 0:
                        n_negative += 1
                    else:
                        gaps.append(float(g))
    n_gaps = len(gaps)
    # itl_ms reported only when chunking == "per_token"
    if chunkings != {"per_token"}:
        reason = ("itl_ms reported only when chunking == per_token"
                  if chunkings else
                  "itl_ms not captured (chunking missing)")
        return {"value": None, "reason": reason, "n_gaps": n_gaps,
                "n_turns": n_turns, "chunking": sorted(chunkings)}
    if n_negative:
        return {"value": None,
                "reason": f"negative update gap rejected ({n_negative} gap(s) < 0)",
                "n_gaps": n_gaps, "n_turns": n_turns,
                "chunking": sorted(chunkings)}
    if not gaps:
        return {"value": None,
                "reason": "itl_ms not captured (update_gaps_ms/raw_delivery_gaps_ms absent)",
                "n_gaps": 0, "n_turns": n_turns}
    basis = ("mean of all measurements[].update_gaps_ms"
             if used_keys == {"update_gaps_ms"} else
             "mean of all measurements[].update_gaps_ms "
             "(raw_delivery_gaps_ms fallback where update_gaps_ms absent)")
    return {"value": sum(gaps) / len(gaps), "unit": "ms",
            "n_gaps": n_gaps, "n_turns": n_turns, "basis": basis}


def fairness_summary(doc: dict, *, power_series: dict | None = None) -> dict:
    """Compute the P0-5 fairness/usefulness/energy block for one run."""
    doc = doc if isinstance(doc, dict) else {}
    events, measurements = _events_measurements(doc)
    sessions = doc.get("sessions") if isinstance(doc.get("sessions"), list) else []
    agents = _admitted_agents(events, doc, measurements)
    run = doc.get("run") if isinstance(doc.get("run"), dict) else {}

    states: dict[int, tuple[str, str]] = {}
    for m in measurements:
        states[id(m)] = usefulness_of(m, events, sessions, doc)
    q_present = q_true = q_attributed = q_unattributed = 0
    q_false = q_missing = q_null = 0
    q_sources: list[str] = []
    for m in measurements:
        if not isinstance(m, dict):
            continue
        if "quality_verified" not in m:
            q_missing += 1
            continue
        q_present += 1
        qv = m.get("quality_verified")
        if qv is True:
            q_true += 1
            src = _quality_source(m)
            if src:
                q_attributed += 1
                if src not in q_sources:
                    q_sources.append(src)
            else:
                q_unattributed += 1
        elif qv is False:
            q_false += 1
        elif qv is None:
            q_null += 1

    matched, missing = matched_strata(measurements, agents)
    matched_set = set(matched)
    active = agent_active_details(events, agents)

    per_agent: dict[str, dict] = {}
    for aid in agents:
        per_agent[aid] = {
            "agent_id": aid,
            "useful_completions": 0,
            "useful_completions_total": 0,
            "productive_turns_matched": 0,
            "active_s": active.get(aid, {}).get("active_s"),
            "active_reason": active.get(aid, {}).get("reason"),
            "useful_rate": None,
            "useful_rate_reason": None,
            "mean_tpot_ms": None,
            "decode_tps": None,
            "turns": 0,
            "tokens": 0,
            "errors": 0,
            "unknown_turns": 0,
            "not_useful_turns": 0,
            "not_useful_reasons": [],
            "unknown_reasons": [],
        }

    unknown_reasons_all: list[str] = []
    unknown_turns_total = 0
    useful_total = 0
    prod_ok_tokens = 0
    prod_prefill_tokens = 0
    comp_tokens = 0
    productive_turns = 0
    compaction_turns = 0
    decode_by_agent: dict[str, list[float]] = {a: [0.0, 0.0] for a in agents}
    decode_by_level: dict[int, list[float]] = {}

    for m in measurements:
        aid = m.get("agent_id") or m.get("session_id")
        state, reason = states.get(id(m), (UNKNOWN, "usefulness not evaluated"))
        kind = m.get("kind")
        if kind == "productive":
            productive_turns += 1
        elif kind == "compaction":
            compaction_turns += 1
        if kind == "productive" and m.get("status") == "ok":
            ct = _num(m.get("completion_tokens"))
            if ct is not None:
                prod_ok_tokens += ct
            pt = _num(m.get("prompt_tokens"))
            if pt is not None:
                prod_prefill_tokens += pt
        if kind == "compaction" and m.get("status") == "ok":
            ct = _num(m.get("completion_tokens"))
            if ct is not None:
                comp_tokens += ct
        if state == UNKNOWN:
            unknown_turns_total += 1
            if reason and reason not in unknown_reasons_all:
                unknown_reasons_all.append(reason)
        if isinstance(aid, str) and aid in per_agent:
            pa = per_agent[aid]
            pa["turns"] += 1
            ct = _num(m.get("completion_tokens"))
            if ct is not None and kind == "productive":
                pa["tokens"] += int(ct)
            if kind == "productive" and m.get("status") != "ok":
                pa["errors"] += 1
            if state == UNKNOWN:
                pa["unknown_turns"] += 1
                if reason and reason not in pa["unknown_reasons"]:
                    pa["unknown_reasons"].append(reason)
            elif state == NOT_USEFUL:
                pa["not_useful_turns"] += 1
                if reason and reason not in pa["not_useful_reasons"]:
                    pa["not_useful_reasons"].append(reason)
            elif state == VERIFIED and kind == "productive":
                useful_total += 1
                pa["useful_completions_total"] += 1
                key = stratum_key(m)
                if key in matched_set:
                    pa["useful_completions"] += 1
            if kind == "productive" and m.get("status") == "ok":
                if stratum_key(m) in matched_set:
                    pa["productive_turns_matched"] += 1
                toks, secs = _decode_tokens_seconds(m)
                if toks is not None and secs is not None:
                    if stratum_key(m) in matched_set:
                        decode_by_agent[aid][0] += toks
                        decode_by_agent[aid][1] += secs
                    t_ns = _num(m.get("start_monotonic_ms"))
                    if t_ns is not None:
                        t_ns *= 1e6
                        for iv in concurrency_intervals(events):
                            if iv["start_ns"] <= t_ns < iv["end_ns"]:
                                acc = decode_by_level.setdefault(iv["level"], [0.0, 0.0])
                                acc[0] += toks
                                acc[1] += secs
                                break

    # Per-agent useful rates (matched strata), Jain over r_i.
    rates: list[float | None] = []
    rate_reasons: list[str] = []
    for aid in agents:
        pa = per_agent[aid]
        if not matched:
            pa["useful_rate_reason"] = "no common strata"
        elif pa["active_s"] is None:
            pa["useful_rate_reason"] = (pa["active_reason"]
                                        or "active agent time unknown")
        elif pa["active_s"] <= 0:
            pa["useful_rate_reason"] = "active agent time is zero"
        else:
            pa["useful_rate"] = pa["useful_completions"] / pa["active_s"]
        rates.append(pa["useful_rate"])
        if pa["useful_rate"] is None:
            rate_reasons.append(f"{aid}: {pa['useful_rate_reason']}")
    index_reason = None
    if len(agents) < 2:
        index_reason = "fewer than 2 admitted agents"
    elif not matched:
        index_reason = "no common strata"
    elif any(r is None for r in rates):
        index_reason = "useful rate unavailable for: " + "; ".join(rate_reasons)
    elif all(r == 0 for r in rates if r is not None):
        index_reason = "all useful rates are zero"
    jain_useful = None if index_reason else jain([r for r in rates if r is not None])
    if jain_useful is None and index_reason is None:
        index_reason = "Jain index undefined (zero sum or invalid rates)"
    if index_reason and index_reason not in unknown_reasons_all:
        unknown_reasons_all.append(index_reason)

    # Secondary Jain over per-agent decode rate (1/mean TPOT) on matched strata.
    decode_rates: list[float | None] = []
    tpot_reason = None
    for aid in agents:
        pa = per_agent[aid]
        toks, secs = decode_by_agent[aid]
        if secs > 0 and toks > 0:
            dtps = toks / secs
            pa["decode_tps"] = dtps
            pa["mean_tpot_ms"] = 1000.0 / dtps
            decode_rates.append(dtps)
        else:
            decode_rates.append(None)
    if len(agents) < 2:
        tpot_reason = "fewer than 2 admitted agents"
    elif not matched:
        tpot_reason = "no common strata"
    elif any(r is None for r in decode_rates):
        missing_d = [a for a, r in zip(agents, decode_rates) if r is None]
        tpot_reason = "decode timing missing for: " + ", ".join(missing_d)
    jain_tpot = None if tpot_reason else jain([r for r in decode_rates if r is not None])
    if jain_tpot is None and tpot_reason is None:
        tpot_reason = "Jain TPOT index undefined"
    if tpot_reason and tpot_reason not in unknown_reasons_all:
        unknown_reasons_all.append(tpot_reason)

    numeric_rates = [r for r in rates if r is not None]
    min_max_ratio = (min(numeric_rates) / max(numeric_rates)
                     if numeric_rates and max(numeric_rates) > 0 else None)

    wall = _wall_s(doc, events)
    if useful_total <= 0:
        useful_per_s = None
        if "no useful completions (N_useful=0)" not in unknown_reasons_all:
            unknown_reasons_all.append("no useful completions (N_useful=0)")
    else:
        useful_per_s = (useful_total / wall if wall and wall > 0 else None)
    if useful_per_s is not None:
        useful_per_s_reason = None
    elif wall is None or wall <= 0:
        useful_per_s_reason = "wall clock duration unavailable"
    elif useful_total <= 0 and q_present > 0 and q_true == 0:
        useful_per_s_reason = (
            f"no verified useful turns (quality_verified true=0 of "
            f"{q_present} present)")
    else:
        useful_per_s_reason = "no useful completions (N_useful=0)"
    prod_tokens_per_s = (prod_ok_tokens / wall if wall and wall > 0 else None)
    comp_tokens_per_s = (comp_tokens / wall if wall and wall > 0 else None)
    prefill_tokens_per_s = (prod_prefill_tokens / wall if wall and wall > 0 else None)
    wall_rate_reason = ("wall clock duration unavailable"
                        if wall is None or wall <= 0 else None)
    prod_tokens_reason = wall_rate_reason or (
        None if prod_ok_tokens > 0 else "no productive completion tokens measured")
    comp_tokens_reason = wall_rate_reason or (
        None if comp_tokens > 0 else "no compaction summary tokens measured")
    prefill_tokens_reason = wall_rate_reason or (
        None if prod_prefill_tokens > 0 else "no productive prompt_tokens measured")
    if wall is None or wall <= 0:
        if "wall clock duration unavailable" not in unknown_reasons_all:
            unknown_reasons_all.append("wall clock duration unavailable")

    # Scaling C1..CX from dwell intervals; unobserved levels stay None+reason.
    intervals = concurrency_intervals(events)
    observed_max = max([iv["level"] for iv in intervals] or [0])
    configured = _int(run.get("cx")) or _int(run.get("max_running")) or 0
    max_level = max([observed_max, configured, len(agents)] or [0])
    scaling: dict[str, dict] = {}
    for lv in range(1, max_level + 1):
        dwell = sum(iv["duration_s"] for iv in intervals
                    if iv["level"] == lv)
        if dwell <= 0:
            scaling[str(lv)] = {
                "level": lv, "useful_rate_c": None, "dwell_s": None,
                "useful_completions": None, "decode_rate_c": None,
                "useful_rate_c_reason": "level not observed",
                "decode_rate_c_reason": "level not observed",
                "status": "not_observed", "reason": "level not observed"}
            continue
        useful_c = 0
        for m in measurements:
            if m.get("kind") != "productive":
                continue
            if states.get(id(m), (None, ""))[0] != VERIFIED:
                continue
            t_ns = _num(m.get("start_monotonic_ms"))
            if t_ns is None:
                continue
            t_ns *= 1e6
            for iv in intervals:
                if iv["level"] == lv and iv["start_ns"] <= t_ns < iv["end_ns"]:
                    useful_c += 1
                    break
        dec = decode_by_level.get(lv)
        decode_rate_c = (dec[0] / dec[1] if dec and dec[1] > 0 else None)
        useful_rate_c = (useful_c / dwell if useful_c > 0 else None)
        useful_rate_reason = (
            None if useful_c > 0
            else "no verified useful completions at this level")
        scaling[str(lv)] = {
            "level": lv,
            "useful_rate_c": useful_rate_c,
            "useful_rate_c_reason": useful_rate_reason,
            "dwell_s": dwell,
            "useful_completions": useful_c,
            "decode_rate_c": decode_rate_c,
            "decode_rate_c_reason": (None if decode_rate_c is not None
                                     else "no decode timing for this level"),
            "status": "observed",
            "reason": None,
        }

    series = _parse_power_series(doc, power_series)
    energy = _energy_summary(doc, series, useful_total)
    per_agent_energy = _per_agent_energy(doc, series, agents, active, intervals)
    for aid in agents:
        if aid in per_agent:
            pa = per_agent[aid]
            pe = per_agent_energy.get(aid) or {}
            pa["energy_j"] = pe.get("energy_j")
            pa["energy_basis"] = pe.get("basis")
            pa["energy_reason"] = pe.get("reason")
    if energy["energy_reason"] and energy["energy_reason"] not in unknown_reasons_all:
        unknown_reasons_all.append(energy["energy_reason"])

    event_clock_ids = sorted({
        str(ev.get("clock_id")) for ev in events
        if isinstance(ev, dict) and ev.get("clock_id")})
    last_event_clock = None
    for ev in reversed(events):
        if isinstance(ev, dict) and ev.get("clock_id"):
            last_event_clock = str(ev.get("clock_id"))
            break
    series_source = None
    if isinstance(series, dict):
        series_source = (series.get("source") or series.get("format")
                         or series.get("source_path") or "power_series")
    energy_scope = ("all GPUs (UUID) full wall window"
                    if energy["energy_j"] is not None
                    else f"unavailable: {energy['energy_reason']}")
    provenance = {
        "active_time": {
            "source": "events[].session_admitted/session_ended t_ns",
            "clock_id": last_event_clock,
            "event_clock_ids": event_clock_ids,
        },
        "wall_clock": {
            "source": ("run.duration_s" if _num(run.get("duration_s")) is not None
                       else "events[].run_started/run_ended t_ns"),
            "clock_id": last_event_clock,
        },
        "energy": {
            "source": series_source,
            "basis": energy["energy_basis"],
            "window_epoch_s": (list(_full_run_window(doc, series))
                               if isinstance(series, dict) else [None, None]),
            "domain": "unix_epoch_s (power CSV timestamps)",
        },
        "usefulness": {
            "source": ("measurements[].{kind,status,finish_reason,"
                       "context_off_target,postflight_headroom_ok,"
                       "quality_verified} + events[] refusal/cancel/"
                       "postflight/compaction_failed"),
            "verified_source": (
                "none" if q_attributed == 0 and q_true == 0
                else ("unknown" if q_attributed == 0
                      else ", ".join(q_sources))),
            "verified_source_detail": (
                "no measurement carries explicit quality_verified=True with "
                "provenance; verified share is honestly 0"
                if q_attributed == 0 and q_true == 0 else
                ("quality_verified=True present without "
                 "quality_verified_source; not counted as verified"
                 if q_attributed == 0 else
                 f"attributed quality_verified=True from: {', '.join(q_sources)}")),
            "quality_verified_counts": {
                "present": q_present, "true": q_true,
                "true_with_source": q_attributed,
                "true_without_source": q_unattributed,
                "false": q_false, "null": q_null, "missing_key": q_missing,
            },
            "quality_verified_sources": q_sources,
        },
    }
    denominators = {
        "wall_s": wall,
        "n_admitted": len(agents),
        "matched_strata_count": len(matched),
        "unknown_turns_count": unknown_turns_total,
        "energy_scope": energy_scope,
    }
    return {
        "fairness_index_useful_rate": jain_useful,
        "fairness_index_useful_rate_reason": index_reason,
        "fairness_index_tpot_rate": jain_tpot,
        "fairness_index_tpot_rate_reason": tpot_reason,
        "min_max_ratio": min_max_ratio,
        "per_agent": per_agent,
        "per_agent_energy": per_agent_energy,
        "useful_completions_per_s": useful_per_s,
        "useful_completions_per_s_reason": useful_per_s_reason,
        "useful_completions_per_s_basis": "N_useful / wall_s (completions/s)",
        "productive_output_tokens_per_s": prod_tokens_per_s,
        "productive_output_tokens_per_s_reason": prod_tokens_reason,
        "productive_output_tokens_per_s_basis": (
            "sum completion_tokens(productiv, status ok) / wall_s (tok/s)"),
        "compaction_summary_tokens_per_s": comp_tokens_per_s,
        "compaction_summary_tokens_per_s_reason": comp_tokens_reason,
        "prefill_tokens_per_s": prefill_tokens_per_s,
        "prefill_tokens_per_s_reason": prefill_tokens_reason,
        "useful_completions_total": useful_total,
        "productive_completion_tokens": prod_ok_tokens,
        "compaction_summary_tokens": comp_tokens,
        "productive_turns": productive_turns,
        "compaction_turns": compaction_turns,
        "wall_s": wall,
        "energy_per_useful_task_j": energy["energy_per_useful_task_j"],
        "energy_j": energy["energy_j"],
        "energy_coverage_fraction": energy["energy_coverage_fraction"],
        "energy_basis": energy["energy_basis"],
        "energy_reason": energy["energy_reason"],
        "energy_gpus_missing": energy["energy_gpus_missing"],
        "matched_strata": matched,
        "missing_strata": missing,
        "scaling_by_concurrency": scaling,
        "unknown_reasons": sorted(set(unknown_reasons_all)),
        "denominators": denominators,
        "provenance": provenance,
        "ttfa_ms": _ttfa_summary(measurements),
        "itl_ms": _itl_summary(measurements),
    }


def attach_fairness(doc: dict, *, power_series: dict | None = None) -> dict:
    """Annotate measurements and attach the fairness block + run denominators."""
    annotate_measurements(doc)
    fair = fairness_summary(
        doc, power_series=power_series if power_series is not None
        else doc.get("power_series"))
    doc["fairness"] = fair
    if isinstance(doc.get("run"), dict):
        doc["run"]["fairness_denominators"] = fair["denominators"]
    return fair


def peer_load_fairness(doc: dict, *,
                       power_series: dict | None = None) -> dict:
    """Fairness block for a ``peer-load/1`` document (client turns).

    The peer-load driver has one turn per request and one agent per client
    (``peer-client-<client>``).  Every request is projected to a productive
    measurement; the peer-load schema carries no ``context_off_target``,
    ``postflight_headroom_ok`` or ``quality_verified`` signal, so those stay
    missing and every turn is honestly ``unknown`` (never verified).  No
    ``session_admitted``/``session_ended`` events exist in ``peer-load/1``,
    therefore per-agent active time and the useful-rate Jain index stay
    ``None`` with a reason; the secondary TPOT Jain is computed from
    per-request timing when present.  The original document is not mutated.
    """
    run = doc.get("run") if isinstance(doc.get("run"), dict) else {}
    requests = doc.get("requests") if isinstance(doc.get("requests"), list) else []
    measurements: list[dict] = []
    for rec in requests:
        if not isinstance(rec, dict):
            continue
        client = rec.get("client")
        agent_id = f"peer-client-{client}" if client is not None else "peer-client-unknown"
        ok = rec.get("ok")
        status = "ok" if ok is True else ("error" if ok is False else None)
        measurements.append({
            "agent_id": agent_id,
            "session_id": agent_id,
            "kind": "productive",
            "category": "peer",
            "cycle": 0,
            "block": 0,
            "stage": run.get("stage"),
            "status": status,
            "finish_reason": rec.get("finish_reason"),
            "prompt_tokens": rec.get("prompt_tokens"),
            "completion_tokens": rec.get("completion_tokens"),
            "ttft_ms": rec.get("ttft_ms"),
            "wall_ms": rec.get("wall_ms"),
            "source": "peer_load.requests[]",
            # Deliberately no context_off_target / postflight_headroom_ok /
            # quality_verified: peer-load does not measure or verify them.
        })
    view_run = dict(run)
    if _num(view_run.get("duration_s")) is None:
        wall_ms = _num(view_run.get("common_wall_ms"))
        if wall_ms is not None and wall_ms >= 0:
            view_run["duration_s"] = wall_ms / 1000.0
    view = {
        "schema": "peer-load/1",
        "run": view_run,
        "measurements": measurements,
        "events": [],
        "sessions": [],
        "power_energy": doc.get("power_energy"),
        "power_series": (power_series if power_series is not None
                         else doc.get("power_series")),
    }
    fair = fairness_summary(
        view, power_series=power_series if power_series is not None
        else doc.get("power_series"))
    fair["source_schema"] = "peer-load/1"
    fair["mapping"] = {
        "turns": ("peer_load.requests[] -> one productive turn per request; "
                  "agent_id=peer-client-<client>, category=peer, cycle=0, block=0"),
        "verification": ("peer-load/1 has no context_off_target/"
                         "postflight_headroom_ok/quality_verified fields; "
                         "missing signals stay missing -> usefulness unknown, "
                         "never verified"),
        "active_time": ("no session_admitted/session_ended events in "
                        "peer-load/1; per-agent active time stays unknown"),
    }
    return fair

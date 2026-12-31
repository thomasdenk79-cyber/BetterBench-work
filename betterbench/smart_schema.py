"""Dependency-free structural validation of the ``smart-run/1`` protocol.

The smart-run document has four levels::

    run -> sessions[] -> measurements[] (one request) -> cells[] (aggregate)

This module only checks structure and honesty rules.  It returns a list of
human-readable issue strings; an empty list means the document is valid.  It
never raises on malformed input (style of ``schema_check.validate_results``).

Honesty rules enforced here:

* A missing measurement value is ``null`` plus a matching entry in
  ``missing[]``; it is never silently zero, absent without a label, or listed
  in ``missing[]`` while a value is supplied.
* ``engine_state``, ``prefix_state`` and ``storage_state`` use fixed value
  sets; an unknown string is an issue, while the explicit literal ``unknown``
  is the only allowed "no evidence" state.
* Per cell, RC-fill is only the literal
  ``not_supplied_until_basalt_change``.  A cumulative numeric value may occur
  at most once directly under ``run``, never per phase and never in a cell.
* PLE-hot is only a snapshot object with ``pre``/``post``/``delta`` and
  ``scope: "snapshot"``; without ``pre`` the ``delta`` stays empty, and a
  phase-keyed mapping is rejected.
"""
from __future__ import annotations

import math
from typing import Any

SMART_SCHEMA_ID = "smart-run/1"
RC_FILL_SENTINEL = "not_supplied_until_basalt_change"

ENGINE_STATES = ("first_after_load", "process_warm", "unknown")
PREFIX_STATES = ("cold", "incremental", "not_reused", "unknown")
STORAGE_STATES = ("verified_warm", "unverified", "unknown")

RC_FILL_KEYS = ("rc_fill", "rc_fill_pct", "ple_rc_fill_pct")
# Broader alias set used to catch nested/renamed RC-fill bypasses inside
# cells, sessions and measurements.  ``rc_fill`` itself is only valid as the
# cell-level sentinel (or once as a cumulative scalar under run).
RC_ALIAS_KEYS = RC_FILL_KEYS + (
    "rc_pct", "rc_fill_percent", "ple_rc_fill", "ple_rc_fill_percent",
)
PLE_HOT_KEYS = ("ple_hot", "ple_hot_pct")
_MAX_DEPTH = 200

_ASSIGNMENT_FIELDS = (
    "session_id", "replicate", "category", "stage", "target_context_tokens",
    "peer_group", "client_count",
)
_TOKEN_FIELDS = (
    "prompt_tokens", "delta_context_tokens", "cache_n", "prompt_n",
    "max_tokens", "completion_tokens", "finish_reason",
)
_TIME_FIELDS = (
    "ttft_ms", "wall_ms", "timings", "start_monotonic_ms", "end_monotonic_ms",
)
_STATE_FIELDS = (
    "engine_instance_id", "engine_state", "prefix_state", "storage_state",
    "status", "missing",
)
REQUIRED_MEASUREMENT_FIELDS = (
    _ASSIGNMENT_FIELDS + _TOKEN_FIELDS + _TIME_FIELDS + _STATE_FIELDS
)

# Fields that may be null when named in missing[].
_NULLABLE_FIELDS = frozenset((
    "prompt_tokens", "delta_context_tokens", "cache_n", "prompt_n",
    "max_tokens", "completion_tokens", "finish_reason",
    "ttft_ms", "wall_ms", "timings", "start_monotonic_ms", "end_monotonic_ms",
    "engine_instance_id",
))


def new_document() -> dict:
    """Return a minimal valid ``smart-run/1`` document."""
    return {
        "schema": SMART_SCHEMA_ID,
        "run": {"rc_fill": None},
        "sessions": [],
        "cells": [],
    }


def _is_text(v: Any) -> bool:
    return isinstance(v, str) and v.strip() != ""


def _is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _is_num(v: Any) -> bool:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return False
    try:
        return math.isfinite(v)
    except OverflowError:
        return False


def _is_pct(v: Any) -> bool:
    return _is_num(v) and 0.0 <= float(v) <= 100.0


def _is_stage(v: Any) -> bool:
    return _is_text(v) or (_is_int(v) and v >= 0)


def _is_ple_hot_key(key: Any) -> bool:
    return isinstance(key, str) and key.lower().startswith("ple_hot")


def _check_ple_hot(value: Any, path: str, issues: list[str]) -> None:
    if value is None:
        return
    if not isinstance(value, dict):
        issues.append(
            f"{path}: must be a snapshot object with pre/post/delta and "
            f"scope 'snapshot', not a phase value"
        )
        return
    extra = sorted(set(value) - {"pre", "post", "delta", "scope"}, key=str)
    if extra:
        issues.append(
            f"{path}: only pre/post/delta/scope allowed, got {extra!r}"
        )
    if value.get("scope") != "snapshot":
        issues.append(f"{path}.scope must be 'snapshot'")
    for key in ("pre", "post", "delta"):
        if key not in value or value[key] is None:
            continue
        if not _is_pct(value[key]):
            issues.append(f"{path}.{key}: must be a finite percentage in [0, 100]")
    pre = value.get("pre")
    delta = value.get("delta")
    if pre is None and delta is not None:
        issues.append(f"{path}.delta must be empty when pre is missing")


def _walk_ple_hot(obj: Any, path: str, issues: list[str], *,
                  _active: set[int] | None = None, _depth: int = 0) -> None:
    if _active is None:
        _active = set()
    if isinstance(obj, (dict, list)):
        if _depth > _MAX_DEPTH:
            issues.append(f"{path}: nesting too deep for PLE-hot validation")
            return
        oid = id(obj)
        if oid in _active:
            issues.append(f"{path}: cyclic reference in PLE-hot structure")
            return
        _active.add(oid)
    try:
        if isinstance(obj, dict):
            for key, value in obj.items():
                if _is_ple_hot_key(key):
                    _check_ple_hot(value, f"{path}.{key}" if path else str(key),
                                   issues)
            for key, value in obj.items():
                if _is_ple_hot_key(key):
                    continue
                child = f"{path}.{key}" if path else str(key)
                _walk_ple_hot(value, child, issues, _active=_active,
                              _depth=_depth + 1)
        elif isinstance(obj, list):
            for i, value in enumerate(obj):
                _walk_ple_hot(value, f"{path}[{i}]", issues, _active=_active,
                              _depth=_depth + 1)
    finally:
        if isinstance(obj, (dict, list)):
            _active.discard(id(obj))


def _collect_rc_fill(obj: Any, path: str, found: list[tuple[str, Any]],
                     issues: list[str] | None = None, *,
                     _active: set[int] | None = None, _depth: int = 0) -> None:
    if _active is None:
        _active = set()
    if isinstance(obj, (dict, list)):
        if _depth > _MAX_DEPTH:
            if issues is not None:
                issues.append(f"{path}: nesting too deep for RC-fill validation")
            return
        oid = id(obj)
        if oid in _active:
            if issues is not None:
                issues.append(f"{path}: cyclic reference in RC-fill structure")
            return
        _active.add(oid)
    try:
        if isinstance(obj, dict):
            for key, value in obj.items():
                p = f"{path}.{key}" if path else str(key)
                if key in RC_ALIAS_KEYS:
                    found.append((p, value))
                else:
                    _collect_rc_fill(value, p, found, issues, _active=_active,
                                     _depth=_depth + 1)
        elif isinstance(obj, list):
            for i, value in enumerate(obj):
                _collect_rc_fill(value, f"{path}[{i}]", found, issues,
                                 _active=_active, _depth=_depth + 1)
    finally:
        if isinstance(obj, (dict, list)):
            _active.discard(id(obj))


def _check_nested_rc(obj: Any, path: str, issues: list[str], *,
                     _active: set[int] | None = None, _depth: int = 0) -> None:
    """Reject any RC-fill key nested below a cell/session/measurement."""
    if _active is None:
        _active = set()
    if isinstance(obj, (dict, list)):
        if _depth > _MAX_DEPTH:
            issues.append(f"{path}: nesting too deep for RC-fill validation")
            return
        oid = id(obj)
        if oid in _active:
            issues.append(f"{path}: cyclic reference in RC-fill structure")
            return
        _active.add(oid)
    try:
        if isinstance(obj, dict):
            for key, value in obj.items():
                p = f"{path}.{key}" if path else str(key)
                if key in RC_ALIAS_KEYS:
                    issues.append(
                        f"{p}: RC-fill is only allowed as "
                        f"rc_fill={RC_FILL_SENTINEL!r} directly in a cell or "
                        f"once as a cumulative number under run, got {value!r}"
                    )
                    continue
                _check_nested_rc(value, p, issues, _active=_active,
                                 _depth=_depth + 1)
        elif isinstance(obj, list):
            for i, value in enumerate(obj):
                _check_nested_rc(value, f"{path}[{i}]", issues,
                                 _active=_active, _depth=_depth + 1)
    finally:
        if isinstance(obj, (dict, list)):
            _active.discard(id(obj))


NOT_ATTEMPTED_STATUS = "not_attempted_upstream_invalid"


def _is_cascade_cell(cell: dict) -> bool:
    """True when a cell is explicitly marked as skipped by an upstream failure.

    BBA-4 cascade cells carry no measurement for the skipped stage; the status
    (single ``status`` or the ``statuses`` aggregate list used by growing.py)
    must name ``not_attempted_upstream_invalid`` and no other status may claim
    a real result.
    """
    status = cell.get("status")
    statuses = cell.get("statuses")
    vals: list[Any] = []
    if status is not None:
        vals.append(status)
    if isinstance(statuses, list):
        vals.extend(statuses)
    return bool(vals) and all(v == NOT_ATTEMPTED_STATUS for v in vals)


def _check_cell(cell: Any, path: str, issues: list[str],
                measurements_by_key: dict[tuple[Any, Any], list[dict]] | None = None
                ) -> None:
    if not isinstance(cell, dict):
        issues.append(f"{path}: must be an object")
        return
    if "rc_fill" not in cell:
        issues.append(
            f"{path}.rc_fill missing (must be {RC_FILL_SENTINEL!r})"
        )
    value = cell.get("rc_fill")
    if "rc_fill" in cell and value != RC_FILL_SENTINEL:
        if _is_num(value):
            issues.append(
                f"{path}.rc_fill must not be a numeric value in a cell; "
                f"use {RC_FILL_SENTINEL!r}"
            )
        else:
            issues.append(
                f"{path}.rc_fill must be {RC_FILL_SENTINEL!r}, got {value!r}"
            )
    # Reject alias/phase forms of RC-fill at cell top level and nested.
    for key, val in cell.items():
        if key == "rc_fill":
            continue
        if key in RC_ALIAS_KEYS:
            issues.append(
                f"{path}.{key}: cell RC-fill is only allowed as rc_fill="
                f"{RC_FILL_SENTINEL!r}, got {val!r}"
            )
    for key, val in cell.items():
        if key in RC_ALIAS_KEYS:
            continue
        _check_nested_rc(val, f"{path}.{key}", issues)
    if "replicate_count" in cell:
        rc = cell["replicate_count"]
        if not (_is_int(rc) and rc >= 1):
            issues.append(f"{path}.replicate_count: must be an integer >= 1")
    cat = cell.get("category")
    stage = cell.get("stage")
    if cat is not None and not _is_text(cat):
        issues.append(f"{path}.category: must be a non-empty string")
    if stage is not None and not _is_stage(stage):
        issues.append(f"{path}.stage: must be a non-empty string or integer >= 0")
    if "category" not in cell:
        issues.append(f"{path}.category missing")
    if "stage" not in cell:
        issues.append(f"{path}.stage missing")
    if (isinstance(cat, str) and _is_stage(stage)
            and measurements_by_key is not None):
        matches = measurements_by_key.get((cat, stage))
        if not matches:
            if not _is_cascade_cell(cell):
                issues.append(
                    f"{path}: cell category/stage ({cat!r}, {stage!r}) has no "
                    f"measurement"
                )
        elif "target_context_tokens" in cell:
            tgt = cell["target_context_tokens"]
            if not (_is_int(tgt) and tgt > 0):
                issues.append(
                    f"{path}.target_context_tokens: must be an integer > 0")
            elif not any(m.get("target_context_tokens") == tgt for m in matches):
                issues.append(
                    f"{path}.target_context_tokens {tgt!r} does not match any "
                    f"measurement for ({cat!r}, {stage!r})"
                )
    _walk_ple_hot(cell, path, issues)


def _check_measurement(m: Any, path: str, issues: list[str], *,
                       parent_session_id: str | None = None) -> None:
    if not isinstance(m, dict):
        issues.append(f"{path}: must be an object")
        return

    raw_missing = m.get("missing")
    missing: set[str] = set()
    if not isinstance(raw_missing, list):
        issues.append(f"{path}.missing must be a list of field names")
    else:
        for item in raw_missing:
            if not _is_text(item):
                issues.append(f"{path}.missing[] entries must be non-empty strings")
            elif item in missing:
                issues.append(f"{path}.missing[] repeats {item!r}")
            else:
                missing.add(item)

    for key in REQUIRED_MEASUREMENT_FIELDS:
        if key == "missing":
            continue
        fpath = f"{path}.{key}"
        if key not in m:
            issues.append(
                f"{fpath}: missing key (use null plus a missing[] entry)"
            )
            continue
        value = m[key]
        if value is None:
            if key not in _NULLABLE_FIELDS:
                issues.append(f"{fpath}: must not be null")
            elif key not in missing:
                issues.append(f"{fpath}: null value must be listed in missing[]")
            continue
        if key in missing:
            issues.append(f"{fpath}: value supplied but listed in missing[]")

        if key == "session_id":
            if not _is_text(value):
                issues.append(f"{fpath}: must be a non-empty string")
            elif parent_session_id is not None and value != parent_session_id:
                issues.append(
                    f"{fpath}: {value!r} does not match session_id "
                    f"{parent_session_id!r}"
                )
        elif key == "replicate":
            if not (_is_int(value) and value >= 1):
                issues.append(f"{fpath}: must be an integer >= 1")
        elif key in ("category", "peer_group", "status", "engine_instance_id"):
            if not _is_text(value):
                issues.append(f"{fpath}: must be a non-empty string")
        elif key == "stage":
            if not _is_stage(value):
                issues.append(f"{fpath}: must be a non-empty string or integer >= 0")
        elif key == "target_context_tokens":
            if not (_is_int(value) and value > 0):
                issues.append(f"{fpath}: must be an integer > 0")
        elif key == "client_count":
            if not (_is_int(value) and value >= 1):
                issues.append(f"{fpath}: must be an integer >= 1")
        elif key in ("prompt_tokens", "delta_context_tokens", "cache_n",
                     "prompt_n", "max_tokens", "completion_tokens"):
            if not (_is_int(value) and value >= 0):
                issues.append(f"{fpath}: must be an integer >= 0")
        elif key == "finish_reason":
            if not _is_text(value):
                issues.append(f"{fpath}: must be a non-empty string")
        elif key in ("ttft_ms", "wall_ms", "start_monotonic_ms",
                     "end_monotonic_ms"):
            if not (_is_num(value) and value >= 0):
                issues.append(f"{fpath}: must be a finite number >= 0")
        elif key == "timings":
            if not isinstance(value, dict):
                issues.append(f"{fpath}: must be an object with raw timings")
        elif key == "engine_state":
            if value not in ENGINE_STATES:
                issues.append(
                    f"{fpath}: must be one of {list(ENGINE_STATES)!r}, got {value!r}"
                )
        elif key == "prefix_state":
            if value not in PREFIX_STATES:
                issues.append(
                    f"{fpath}: must be one of {list(PREFIX_STATES)!r}, got {value!r}"
                )
        elif key == "storage_state":
            if value not in STORAGE_STATES:
                issues.append(
                    f"{fpath}: must be one of {list(STORAGE_STATES)!r}, got {value!r}"
                )

    # listed missing entries must refer to an existing null field.
    for name in sorted(missing):
        if name in REQUIRED_MEASUREMENT_FIELDS:
            if name in m and m[name] is not None:
                continue  # already reported as supplied above
            continue
        if name not in m:
            issues.append(
                f"{path}.missing[] names unknown field {name!r}"
            )
        elif m[name] is not None:
            issues.append(
                f"{path}.{name}: value supplied but listed in missing[]"
            )

    start = m.get("start_monotonic_ms")
    end = m.get("end_monotonic_ms")
    if _is_num(start) and _is_num(end) and end < start:
        issues.append(
            f"{path}: end_monotonic_ms must not precede start_monotonic_ms"
        )


def validate_smart_run(doc: Any) -> list[str]:
    """Return the issue list for one ``smart-run/1`` document ([] = valid)."""
    issues: list[str] = []
    if not isinstance(doc, dict):
        return [f"document is {type(doc).__name__}, expected object"]
    if doc.get("schema") != SMART_SCHEMA_ID:
        issues.append(
            f"schema must be {SMART_SCHEMA_ID!r}, got {doc.get('schema')!r}"
        )

    run = doc.get("run")
    if not isinstance(run, dict):
        issues.append("run must be an object")
        run = None
    sessions = doc.get("sessions")
    if not isinstance(sessions, list):
        issues.append("sessions must be a list")
        sessions = None
    cells = doc.get("cells")
    if not isinstance(cells, list):
        issues.append("cells must be a list")
        cells = None

    if run is not None:
        # Cumulative RC-fill at most once under run; no per-phase mapping.
        rc_found: list[tuple[str, Any]] = []
        _collect_rc_fill(run, "run", rc_found, issues)
        numeric = []
        for p, value in rc_found:
            if value is None:
                continue
            if isinstance(value, dict):
                issues.append(
                    f"{p}: cumulative RC-fill must be one scalar value under "
                    f"run, not a per-phase mapping"
                )
            elif _is_num(value):
                if not _is_pct(value):
                    issues.append(f"{p}: RC-fill percentage must be in [0, 100]")
                numeric.append((p, value))
            else:
                issues.append(
                    f"{p}: run-level RC-fill must be a cumulative number or "
                    f"null, got {value!r}"
                )
        if len(numeric) > 1:
            names = ", ".join(p for p, _ in numeric)
            issues.append(
                f"run: cumulative RC-fill appears {len(numeric)} times "
                f"({names}); at most one is allowed"
            )
        _walk_ple_hot(run, "run", issues)

    measurements_by_key: dict[tuple[Any, Any], list[dict]] = {}
    if sessions is not None:
        for i, session in enumerate(sessions):
            spath = f"sessions[{i}]"
            if not isinstance(session, dict):
                issues.append(f"{spath}: must be an object")
                continue
            sid = session.get("session_id")
            if not _is_text(sid):
                issues.append(f"{spath}.session_id: must be a non-empty string")
                sid = None
            measurements = session.get("measurements")
            if not isinstance(measurements, list):
                issues.append(f"{spath}.measurements must be a list")
                measurements = []
            _walk_ple_hot(session, spath, issues)
            _check_nested_rc(session, spath, issues)
            session_last_start: float | None = None
            for j, m in enumerate(measurements):
                mpath = f"{spath}.measurements[{j}]"
                _check_measurement(
                    m, mpath, issues,
                    parent_session_id=sid,
                )
                if isinstance(m, dict):
                    cat, stg = m.get("category"), m.get("stage")
                    if (_is_text(cat)
                            and (isinstance(stg, (str, int))
                                 and not isinstance(stg, bool))):
                        key = (cat, stg)
                        measurements_by_key.setdefault(key, []).append(m)
                    start = m.get("start_monotonic_ms")
                    if _is_num(start):
                        if (session_last_start is not None
                                and start < session_last_start):
                            issues.append(
                                f"{mpath}.start_monotonic_ms {start!r} runs "
                                f"backwards relative to the previous "
                                f"measurement ({session_last_start!r})"
                            )
                        session_last_start = float(start)

    events = doc.get("events")
    if events is not None:
        if not isinstance(events, list):
            issues.append("events must be a list")
        else:
            prev_seq = None
            prev_t = None
            for i, ev in enumerate(events):
                epath = f"events[{i}]"
                if not isinstance(ev, dict):
                    issues.append(f"{epath}: must be an object")
                    continue
                seq = ev.get("seq")
                if not _is_int(seq) or seq < 0:
                    issues.append(f"{epath}.seq: must be an integer >= 0")
                elif prev_seq is not None and seq <= prev_seq:
                    issues.append(
                        f"{epath}.seq: {seq!r} must be strictly increasing "
                        f"after {prev_seq!r}"
                    )
                if isinstance(seq, int) and not isinstance(seq, bool):
                    prev_seq = seq
                t_ns = ev.get("t_ns")
                if t_ns is not None and _is_num(t_ns):
                    if prev_t is not None and t_ns < prev_t:
                        issues.append(
                            f"{epath}.t_ns: {t_ns!r} runs backwards")
                    prev_t = float(t_ns)
                if not _is_text(ev.get("event")):
                    issues.append(f"{epath}.event: must be a non-empty string")

    if cells is not None:
        for i, cell in enumerate(cells):
            _check_cell(cell, f"cells[{i}]", issues,
                        measurements_by_key=measurements_by_key)

    return issues

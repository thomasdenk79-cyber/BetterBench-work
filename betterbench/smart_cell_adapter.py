"""BBA-8 adapter: ``smart-run/1`` cells -> planner-native cell_plan input.

This is the bridge for the documented integration gap I (BBA-8 review) and
A5 (BBA-10 review): ``smart_schema`` cells carry ``category``/``stage`` and
aggregate measurement fields, while ``cell_plan.plan_cells()`` expects flat
cells with ``topic`` plus the 12 load-key fields (including ``tool``).  The
adapter is a pure translation/validation layer; it does not change
``cell_plan`` behaviour and never starts engines.

Mapping rules (all fail-closed; rejected cells carry an explicit reason):

* ``topic`` — **required explicit parameter**, validated against the
  canonical ``cell_plan`` topic register (``TOPIC_REGISTER``,
  ``is_buffered_allowed_topic``, ``is_issue_ref_topic``): the register sets
  (buffered-allowed + promoted planner seed) plus the exact issue-ref pattern.
  Issue-ref topics (``#NNNN`` / digits) are exception/entitlement carriers,
  not a free pass for arbitrary ``#`` strings; see the ``TOPIC_REGISTER``
  comment in ``cell_plan.py``.  ``smart-run/1`` has no topic field and neither
  identity nor tier profile carries one.  The adapter never derives a topic
  from ``category`` or ``stage`` (honest error instead of an invented field),
  and rejects category/stage lookalikes such as ``prose``/``conv``/``1k``:
  ``topic`` drives load-key grouping, comparison groups and the buffered
  entitlement check, so a category value used as topic would silently corrupt
  grouping and buffered policy.  Integration requirement: before the first
  real smart-run the topic provenance must be defined by the orchestrator
  (e.g. an explicit planner topic in the run document or profile) and passed
  here.
* ``tool`` — **required explicit top-level parameter**, validated against
  ``cell_plan.ALLOWED_TOOLS`` (``betterbench`` / ``basalt-bench``).  BBA-10
  allows exactly one tool per plan run; a per-cell ``tool`` (A5 field, if a
  future schema adds it) must be valid and equal to the top-level tool, else
  the cell is rejected.  Tool comparisons call the adapter once per tool and
  combine the planner cells; ``tool`` is part of the load key (two tools =
  two loads).
* load-key fields — per-cell overrides win, then ``load_defaults``, then
  ``identity`` (``checkpoint.build_identity`` fields such as
  ``binary_sha256``/``pack_sha256``/``model``), then ``profile``
  (``SmartProfile.as_dict()`` such as ``ple_io``).  SHA aliases
  (``binary_sha256``/``pack_sha256``) are honoured.  ``binary_sha`` and
  ``pack_sha`` are required; a missing/empty value rejects the cell via
  ``cell_plan`` (never silently grouped as None).  Identity ``model`` has no
  cell_plan load-key slot; it is recorded in ``engine_flags["model"]`` when
  that mapping has neither ``model`` nor ``served_model`` (documented
  adapter convention, truthful copy, not a benchmark claim).
  Optional load keys (``pack_path``, ``filesystem``, ``gpu_assignment``,
  ``kv_format``, ``row_cache``, ``engine_flags``): resolved from the same
  sources, never silently hidden.  Missing optional keys are reported in the
  result field ``unresolved_optional_load_keys`` (per accepted cell union);
  ``cell_plan`` keeps them as ``None`` in the load key without rejecting.
  Inventory of existing sources: identity carries ``model`` and the SHAs,
  profile carries ``ple_io``; sessions/measurements carry none of the other
  optional load keys, so they come only from explicit ``load_defaults`` or
  per-cell overrides.  ``measured_load_time_s`` is passed through when a cell
  supplies it; smart-run/1 sessions/measurements have no load-time field
  (``wall_ms``/``ttft_ms`` are request durations, not engine load time), so
  it is not derived — a named limitation, no invented value.
* buffered — the cell/profile indicator (``ple_io``, ``buffered``,
  ``io_mode``) and existing entitlement/exception fields are forwarded
  unchanged.  The adapter never invents a ``buffered_exception`` or
  ``buffered_entitled`` flag; the planner's buffered rule decides.
* measurements[] — matching per-(category, stage) measurements are summarised
  under ``smart_measurements`` for traceability (peer_group, client_count,
  prefix_state, cache_n, ...).  They are not load-key fields and do not alter
  grouping.

The adapter runs every translated candidate through ``plan_cells`` and only
returns the accepted cells, so adapter output is guaranteed to be accepted by
``plan_cells()`` without defects.  Planner rejections are reported in
``rejected_cells`` with their original index and reason.
"""
from __future__ import annotations

from typing import Any, Mapping, Sequence

from .cell_plan import (
    ALLOWED_TOOLS,
    LOAD_KEY_ALIASES,
    LOAD_KEY_FIELDS,
    TOPIC_REGISTER,
    is_buffered_allowed_topic,
    is_issue_ref_topic,
    plan_cells,
)

ADAPTER_SCHEMA = "betterbench-smart-cell-adapter/v1"


def _is_allowed_planner_topic(topic: str) -> bool:
    """Canonical cell_plan topic check (register sets + issue-ref pattern)."""
    text = topic.strip()
    if text in TOPIC_REGISTER["buffered_allowed"]:
        return True
    if text in TOPIC_REGISTER["planner_seed"]:
        return True
    if is_buffered_allowed_topic(text):
        return True
    return is_issue_ref_topic(text)


def _allowed_topics_text() -> str:
    names = sorted(
        set(TOPIC_REGISTER["buffered_allowed"])
        | set(TOPIC_REGISTER["planner_seed"])
    )
    return (
        f"{names!r} or issue-ref pattern "
        f"{TOPIC_REGISTER['issue_ref_pattern']}"
    )

OPTIONAL_LOAD_KEY_FIELDS: tuple[str, ...] = (
    "pack_path",
    "filesystem",
    "gpu_assignment",
    "kv_format",
    "row_cache",
    "engine_flags",
)

_MEASUREMENT_SUMMARY_FIELDS = (
    "session_id",
    "replicate",
    "peer_group",
    "client_count",
    "prefix_state",
    "cache_n",
    "status",
)

# Buffered-rule fields forwarded to cell_plan unchanged (never invented).
_BUFFERED_FIELDS = (
    "buffered",
    "io_mode",
    "buffered_entitled",
    "buffered_entitled_task_id",
    "task_id",
    "buffered_exception",
)

_PASSTHROUGH_FIELDS = (
    "category",
    "stage",
    "target_context_tokens",
    "replicate_count",
    "measured_load_time_s",
    "ab_block",
    "block",
    "ab_sequence",
    "control",
    "role",
    "kind",
    "tool_comparison",
    "comparison_id",
    "tool_comparison_id",
)


def _is_text(value: Any) -> bool:
    return isinstance(value, str) and value.strip() != ""


def _profile_mapping(profile: Any) -> Mapping[str, Any] | None:
    if profile is None:
        return None
    if isinstance(profile, Mapping):
        return profile
    as_dict = getattr(profile, "as_dict", None)
    if callable(as_dict):
        try:
            converted = as_dict()
        except Exception:
            return None
        if isinstance(converted, Mapping):
            return converted
    return None


def _resolve_field(field: str, sources: Sequence[Mapping[str, Any] | None]) -> Any:
    names = LOAD_KEY_ALIASES.get(field, (field,))
    for source in sources:
        if not isinstance(source, Mapping):
            continue
        for name in names:
            value = source.get(name)
            if value is None:
                continue
            if isinstance(value, str) and not value.strip():
                continue
            return value
    return None


def _cell_id(cell: Mapping[str, Any], index: int) -> str | None:
    for key in ("id", "name", "label", "cell_id"):
        value = cell.get(key)
        if _is_text(value):
            return str(value).strip()
    category = cell.get("category")
    stage = cell.get("stage")
    if _is_text(category) and (_is_text(stage) or (isinstance(stage, int)
                                                   and not isinstance(stage, bool))):
        return f"{str(category).strip()}-{str(stage).strip()}"
    return None


def _measurements_by_cell(
    doc: Any,
) -> dict[tuple[Any, Any], list[dict[str, Any]]]:
    result: dict[tuple[Any, Any], list[dict[str, Any]]] = {}
    if not isinstance(doc, Mapping):
        return result
    sessions = doc.get("sessions")
    if not isinstance(sessions, list):
        return result
    for session in sessions:
        if not isinstance(session, Mapping):
            continue
        measurements = session.get("measurements")
        if not isinstance(measurements, list):
            continue
        for m in measurements:
            if not isinstance(m, Mapping):
                continue
            key = (m.get("category"), m.get("stage"))
            summary = {
                name: m.get(name)
                for name in _MEASUREMENT_SUMMARY_FIELDS
                if name in m
            }
            result.setdefault(key, []).append(summary)
    return result


def adapt_smart_cells(
    doc: Any,
    *,
    topic: str | None = None,
    tool: str | None = None,
    identity: Mapping[str, Any] | None = None,
    profile: Any = None,
    load_defaults: Mapping[str, Any] | None = None,
    today: Any = None,
) -> dict[str, Any]:
    """Translate ``smart-run/1`` cells into planner cells (fail-closed).

    ``doc`` may be a full smart-run/1 document (``cells[]`` + optional
    ``sessions[].measurements[]``) or a bare sequence of cell mappings.
    Returns ``{"schema", "cells", "rejected_cells", "accepted_cells",
    "rejected_count", "issues"}``.  See module docstring for the mapping and
    the open topic-provenance integration requirement.
    """
    issues: list[str] = []
    rejected: list[dict[str, Any]] = []

    if isinstance(doc, Mapping):
        raw_cells = doc.get("cells")
        input_schema = doc.get("schema")
    elif isinstance(doc, Sequence) and not isinstance(doc, (str, bytes)):
        raw_cells = list(doc)
        input_schema = None
    else:
        raw_cells = None
        input_schema = None

    if not isinstance(raw_cells, list):
        issues.append("document has no cells[] list (or input is not a cell sequence)")
        raw_cells = []

    topic_ok = _is_text(topic) and _is_allowed_planner_topic(str(topic))
    if not _is_text(topic):
        issues.append(
            "topic missing: smart-run/1 has no topic field and category/stage "
            "must not be guessed as topic; pass an explicit topic "
            f"(allowed: {_allowed_topics_text()})"
        )
    elif not topic_ok:
        issues.append(
            f"topic invalid: must be a canonical cell_plan topic from "
            f"{_allowed_topics_text()} (category/stage values are "
            f"not topics); got {str(topic)!r}"
        )

    tool_ok = False
    tool_text: str | None = None
    if not _is_text(tool):
        issues.append(
            "tool missing: adapter requires an explicit top-level tool "
            f"(one tool per plan run; allowed {sorted(ALLOWED_TOOLS)!r})"
        )
    elif str(tool).strip() not in ALLOWED_TOOLS:
        issues.append(
            f"tool invalid: must be one of {sorted(ALLOWED_TOOLS)!r} "
            f"(exact name); got {str(tool)!r}"
        )
    else:
        tool_ok = True
        tool_text = str(tool).strip()

    sources_base: list[Mapping[str, Any] | None] = [
        load_defaults,
        identity,
        _profile_mapping(profile),
    ]
    model = None
    for source in (load_defaults, identity, _profile_mapping(profile)):
        if isinstance(source, Mapping) and _is_text(source.get("model")):
            model = str(source["model"]).strip()
            break

    meas_by_cell = _measurements_by_cell(doc)

    candidates: list[dict[str, Any]] = []
    candidate_orig: list[int] = []

    for index, raw in enumerate(raw_cells):
        if not isinstance(raw, Mapping):
            rejected.append({
                "index": index,
                "id": f"cell[{index}]",
                "topic": str(topic).strip() if topic_ok else None,
                "reason": "cell must be a mapping/object",
            })
            continue
        cid = _cell_id(raw, index)
        if not topic_ok:
            if not _is_text(topic):
                reason = (
                    "topic missing: smart-run/1 cells carry category/stage "
                    "only; adapter requires an explicit planner topic "
                    f"(allowed: {_allowed_topics_text()}; no "
                    "guessing from category)"
                )
            else:
                reason = (
                    f"topic invalid: {str(topic)!r} is not a canonical "
                    f"cell_plan topic (allowed: {_allowed_topics_text()}; "
                    "category/stage values are not topics)"
                )
            rejected.append({
                "index": index,
                "id": cid or f"cell[{index}]",
                "topic": None,
                "reason": reason,
            })
            continue
        if not tool_ok:
            reason = (
                f"tool missing: adapter requires an explicit top-level tool "
                f"(allowed {sorted(ALLOWED_TOOLS)!r})"
                if not _is_text(tool)
                else (
                    f"tool invalid: must be one of {sorted(ALLOWED_TOOLS)!r} "
                    f"(exact name); got {str(tool)!r}"
                )
            )
            rejected.append({
                "index": index,
                "id": cid or f"cell[{index}]",
                "topic": str(topic).strip(),
                "reason": reason,
            })
            continue

        # Per-cell tool (A5, if present) must be allowlisted and equal to the
        # plan-level tool (one tool per plan run).
        if "tool" in raw or "tools" in raw:
            cell_tool = raw.get("tool")
            if "tools" in raw and "tool" not in raw:
                rejected.append({
                    "index": index,
                    "id": cid or f"cell[{index}]",
                    "topic": str(topic).strip(),
                    "reason": "cell must declare exactly one tool via 'tool'",
                })
                continue
            if (not isinstance(cell_tool, str)
                    or cell_tool.strip() not in ALLOWED_TOOLS
                    or cell_tool.strip() != tool_text):
                rejected.append({
                    "index": index,
                    "id": cid or f"cell[{index}]",
                    "topic": str(topic).strip(),
                    "reason": (
                        f"cell tool {cell_tool!r} must equal plan-level tool "
                        f"{tool_text!r} (one tool per plan run; allowed "
                        f"{sorted(ALLOWED_TOOLS)!r})"
                    ),
                })
                continue

        sources = [raw, *sources_base]
        candidate: dict[str, Any] = {
            "topic": str(topic).strip(),
            "tool": tool_text,
            "category": raw.get("category"),
            "stage": raw.get("stage"),
        }
        if cid is not None:
            candidate["id"] = cid
        for field in LOAD_KEY_FIELDS:
            if field == "tool":
                continue
            value = _resolve_field(field, sources)
            candidate[field] = value
        if model is not None:
            flags = candidate.get("engine_flags")
            if flags is None:
                candidate["engine_flags"] = {"model": model}
            elif isinstance(flags, Mapping):
                merged = dict(flags)
                if "model" not in merged and "served_model" not in merged:
                    merged["model"] = model
                candidate["engine_flags"] = merged
        for field in _PASSTHROUGH_FIELDS + _BUFFERED_FIELDS:
            if field in raw and field not in candidate:
                candidate[field] = raw[field]
        key = (raw.get("category"), raw.get("stage"))
        if key in meas_by_cell:
            candidate["smart_measurements"] = meas_by_cell[key]
        candidates.append(candidate)
        candidate_orig.append(index)

    # Validate candidates through the real planner so adapter output is
    # guaranteed to be accepted without defects.  Planner rejections are
    # mapped back to original cell indices with their exact reason.
    if candidates:
        checked = plan_cells(candidates, today=today)
        bad = {int(r["index"]): r for r in checked["rejected_cells"]}
        accepted: list[dict[str, Any]] = []
        for cand_pos, candidate in enumerate(candidates):
            if cand_pos in bad:
                rej = bad[cand_pos]
                orig = candidate_orig[cand_pos]
                rejected.append({
                    "index": orig,
                    "id": rej.get("id") or candidate.get("id") or f"cell[{orig}]",
                    "topic": rej.get("topic", candidate.get("topic")),
                    "reason": rej.get("reason", "rejected by cell_plan"),
                })
            else:
                accepted.append(candidate)
    else:
        accepted = []

    rejected.sort(key=lambda r: int(r.get("index", 0)))
    unresolved_optional: set[str] = set()
    for cell in accepted:
        for field in OPTIONAL_LOAD_KEY_FIELDS:
            value = cell.get(field)
            if value is None or (isinstance(value, str) and not value.strip()):
                unresolved_optional.add(field)
    return {
        "schema": ADAPTER_SCHEMA,
        "input_schema": input_schema,
        "topic": str(topic).strip() if topic_ok else None,
        "tool": tool_text,
        "cells": accepted,
        "rejected_cells": rejected,
        "accepted_cells": len(accepted),
        "rejected_count": len(rejected),
        "unresolved_optional_load_keys": sorted(unresolved_optional),
        "issues": issues,
    }

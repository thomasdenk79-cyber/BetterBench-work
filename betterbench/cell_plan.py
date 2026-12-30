"""BBA-8 cell planner and buffered-rule guard.

Pure planning only: reads cell descriptions and emits an execution plan.  No
engine start/stop, no SSH, no systemctl, no GPU work.

Source of truth: bundles/memory/betterbench-acceleration-audit-opus.md §BBA-8.

Input model (tightest definition derived from BBA-8 + smart_schema field names;
assumption, see module docstring):
- A *cell* is a mapping describing one planned measurement cell.
- Required: ``topic`` (non-empty string).  The buffered rule refuses a cell
  without topic.
- Load-key fields (all participate in grouping):
  ``binary_sha``, ``pack_sha``, ``pack_path``, ``filesystem``,
  ``gpu_assignment``, ``kv_format``, ``ple_io``, ``row_cache``,
  ``engine_flags``.
  BBA-8 review fix: ``binary_sha`` and ``pack_sha`` are REQUIRED (non-empty);
  a missing/empty required load key rejects the cell with a reason (never
  silently grouped as None).
- Buffered indicator: ``buffered`` is true, or ``io_mode == "buffered"``, or
  ``ple_io == "buffered"``.  (BBA-2 uses ``ple_io``; this accepts the explicit
  flag too.)
- ABBA blocks: ``ab_block`` (or ``block``) in ``{A1,B1,B2,A2}``; optional
  ``ab_sequence`` groups the four blocks (default ``"default"``).
- Control cell: ``role == "control"`` or ``control is True``.
- Optional ``id`` label for reporting.

Buffered rule (audit BBA-8): buffered is allowed only when the cell is entitled
by topic/mode (``ple_io_mode``, ``statfs_direct``) or ``buffered_entitled`` is
true.  Exception: ``buffered_exception`` with reason, task_id, cells and
expires_at (not expired), and the cell must be named in ``exception.cells``.
Never silently drop; rejected cells are reported.

Open integration gap (I, BBA-8 review / DS-105): this planner expects flat cell
mappings with ``topic`` + the 9 load-key fields above.  smart-run/1 (DS
smart_schema) uses ``cells[]`` with ``category``/``stage`` and measurements carry
``peer_group``/``client_count``/``prefix_state`` (no ``topic`` field, different
shape).  Translation smart-run/1 cell -> planner input is NOT implemented here
(no format guessing).  Needed mapping (to be defined by DS integration):
  - topic: <UNBELEGT — smart_schema cell has no topic; candidate: category or
    an explicit planner-topic field; do not guess>
  - binary_sha/pack_sha/pack_path/filesystem/gpu_assignment/kv_format/ple_io/
    row_cache/engine_flags: from run/baseline metadata or per-cell overrides
    (exact source TBD by DS integration).
Until this mapping is specified, callers must supply planner-native cells.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timezone
import hashlib
import json
import re
from typing import Any, Mapping, Sequence

LOAD_KEY_FIELDS: tuple[str, ...] = (
    "binary_sha",
    "pack_sha",
    "pack_path",
    "filesystem",
    "gpu_assignment",
    "kv_format",
    "ple_io",
    "row_cache",
    "engine_flags",
    # BBA-10: each tool is its own load (tool comparison => two loads).
    "tool",
)

ABBA_ORDER: tuple[str, ...] = ("A1", "B1", "B2", "A2")
ABBA_INDEX: dict[str, int] = {name: i for i, name in enumerate(ABBA_ORDER)}

# Audit BBA-8: "Buffered ist nur bei `ple_io_mode`, `statfs_direct` oder
# `buffered_entitled` erlaubt."  #5134 is the PLE-IO-mode topic (audit table).
# BBA-8 review fix: exact match only (no prefix) so '#5134x' is not entitled.
#
# Canonical topic register (DS-105 follow-up, Iceman): cell_plan is the executing
# and canonical source for planner topics. DS-Adapter imports from here (and
# must not keep its own divergent 5-topic list). E2E/Doku are NOT canonical
# sources; compact_reference is promoted from E2E/doc as seed below.
BUFFERED_ALLOWED_TOPICS: frozenset[str] = frozenset({
    "ple_io_mode",
    "statfs_direct",
    "5134",
    "#5134",
})

# (b) General planner topics (promoted seed). Provenance: compact_reference
# promoted from E2E/doc; ple_io_mode/statfs_direct evidenced in code/audit.
# This is a documenting/canonical seed, NOT a hard reject gate for unknown
# non-buffered topics (existing semantics: non-buffered allowed with any topic).
PLANNER_TOPIC_SEED: frozenset[str] = frozenset({
    "compact_reference",
    "ple_io_mode",
    "statfs_direct",
})

# (c) Exception/entitlement issue-ref form: exact '#'+digits (or plain digits).
# No prefix pass-through: '#5134x' does NOT match.
ISSUE_REF_RE = re.compile(r"^#?\d+$")


def is_issue_ref_topic(topic: str) -> bool:
    """True for exact issue-ref form '#'+digits or digits (e.g. '#5134', '5134')."""
    return bool(ISSUE_REF_RE.fullmatch(topic.strip()))


def is_buffered_allowed_topic(topic: str) -> bool:
    """True when topic is in the canonical buffered-allowed set (exact match)."""
    t = topic.strip()
    if t in BUFFERED_ALLOWED_TOPICS:
        return True
    tl = t.lower()
    return tl in {"ple_io_mode", "statfs_direct", "5134", "#5134"}


# Stable, importable canonical register (grouped). DS-Adapter consumes this.
TOPIC_REGISTER: dict[str, object] = {
    # (a) buffered-allowed topics (exact match gate, canonical here)
    "buffered_allowed": BUFFERED_ALLOWED_TOPICS,
    # (b) general planner topics (promoted seed; E2E/doc -> canonical here)
    "planner_seed": PLANNER_TOPIC_SEED,
    # (c) exception/entitlement issue-ref form (named pattern, not allowlist)
    "issue_ref_pattern": ISSUE_REF_RE.pattern,
    "issue_ref_rule": "exact '#'+digits or digits; no prefix like '#5134x'",
}

REQUIRED_LOAD_KEY_FIELDS: tuple[str, ...] = ("binary_sha", "pack_sha")
# BBA-9 review fix (Hy41): accept aliases used elsewhere (server_adapter.py).
LOAD_KEY_ALIASES: dict[str, tuple[str, ...]] = {
    "binary_sha": ("binary_sha", "binary_sha256"),
    "pack_sha": ("pack_sha", "pack_sha256"),
}

BUFFERED_EXCEPTION_FIELDS: tuple[str, ...] = ("reason", "task_id", "cells", "expires_at")


def _is_text(value: Any) -> bool:
    return isinstance(value, str) and value.strip() != ""


def _normalize_engine_flags(value: Any) -> Any:
    """Return a stable, JSON-safe representation of engine flags."""
    if value is None:
        return None
    if isinstance(value, Mapping):
        # Sort keys for stability; normalize nested values recursively.
        return {str(k): _normalize_engine_flags(v) for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))}
    if isinstance(value, (list, tuple)):
        return [_normalize_engine_flags(v) for v in value]
    if isinstance(value, (str, int, float, bool)):
        return value
    # Fallback: stable string form (never guess semantic structure).
    return str(value)


def load_key(cell: Mapping[str, Any]) -> dict[str, Any]:
    """Compute the BBA-8 load key for a cell (stable, JSON-safe)."""
    key: dict[str, Any] = {}
    for field in LOAD_KEY_FIELDS:
        value = _resolve_load_field(cell, field)
        if field == "engine_flags":
            key[field] = _normalize_engine_flags(value)
        else:
            key[field] = value
    return key


def load_key_id(key: Mapping[str, Any]) -> str:
    """Stable short id for a load key (for grouping/reporting)."""
    payload = json.dumps(key, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def _resolve_load_field(cell: Mapping[str, Any], field: str) -> Any:
    """Resolve a load-key field, honoring known aliases (BBA-9 review fix)."""
    for name in LOAD_KEY_ALIASES.get(field, (field,)):
        value = cell.get(name)
        if value is None:
            continue
        if isinstance(value, str) and not value.strip():
            continue
        return value
    # fall back to canonical (may be None/empty) for stable key shape
    return cell.get(field)


def _missing_required_load_keys(cell: Mapping[str, Any]) -> list[str]:
    """BBA-8 review fix: required load-key fields must not be missing/empty."""
    missing: list[str] = []
    for field in REQUIRED_LOAD_KEY_FIELDS:
        value = _resolve_load_field(cell, field)
        if value is None or (isinstance(value, str) and not value.strip()):
            missing.append(field)
    return missing


def is_buffered(cell: Mapping[str, Any]) -> bool:
    """True when the cell is a buffered cell (must pass buffered rule)."""
    if cell.get("buffered") is True:
        return True
    io_mode = cell.get("io_mode")
    if isinstance(io_mode, str) and io_mode.strip().lower() == "buffered":
        return True
    ple_io = cell.get("ple_io")
    if isinstance(ple_io, str) and ple_io.strip().lower() == "buffered":
        return True
    return False


def _topic_allowed_for_buffered(topic: str) -> bool:
    # BBA-8 review fix: exact match only (audit names ple_io_mode/statfs_direct;
    # #5134 named literally in audit table). No prefix matching ("#5134x" must NOT pass).
    # Delegates to canonical public helper (DS-105 register).
    return is_buffered_allowed_topic(topic)


def _parse_iso_date(value: Any) -> date | None:
    """Parse a date/datetime value to a date; return None if not parseable."""
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if not isinstance(value, str) or not value.strip():
        return None
    text = value.strip()
    # Accept YYYY-MM-DD
    try:
        return date.fromisoformat(text[:10]) if len(text) >= 10 else date.fromisoformat(text)
    except ValueError:
        return None


def _parse_expiry(value: Any) -> tuple[date | None, str | None]:
    """Return (expiry_date, error)."""
    if value is None or (isinstance(value, str) and not value.strip()):
        return None, "expires_at missing"
    if isinstance(value, datetime):
        return value.date(), None
    if isinstance(value, date):
        return value, None
    if isinstance(value, str):
        text = value.strip()
        # datetime ISO
        try:
            # datetime.fromisoformat handles +00:00
            dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
            if dt.tzinfo is None:
                # treat naive as UTC date by its date component
                return dt.date(), None
            return dt.astimezone(timezone.utc).date(), None
        except ValueError:
            pass
        try:
            return date.fromisoformat(text), None
        except ValueError:
            return None, f"expires_at not parseable: {value!r}"
    return None, f"expires_at not parseable: {value!r}"


@dataclass(frozen=True)
class BufferedDecision:
    allowed: bool
    reason: str
    exception_applied: bool = False


def _normalize_today(today: date | datetime | str | None) -> date:
    if today is None:
        return datetime.now(timezone.utc).date()
    if isinstance(today, datetime):
        return today.astimezone(timezone.utc).date() if today.tzinfo else today.date()
    if isinstance(today, date):
        return today
    if isinstance(today, str):
        try:
            return date.fromisoformat(today.strip()[:10])
        except ValueError as e:
            raise ValueError(f"today not parseable: {today!r}") from e
    raise TypeError(f"today must be date/datetime/ISO string, got {type(today).__name__}")


def evaluate_buffered(
    cell: Mapping[str, Any],
    *,
    today: date | datetime | str | None = None,
) -> BufferedDecision:
    """Evaluate the BBA-8 buffered rule for one cell.

    Returns a decision; never mutates the cell and never "silently removes" it.
    """
    today = _normalize_today(today)

    topic = cell.get("topic")
    if not _is_text(topic):
        return BufferedDecision(False, "topic missing (buffered rule requires topic)")

    topic_s = str(topic).strip()
    if not is_buffered(cell):
        return BufferedDecision(True, "not buffered")

    # Entitled by explicit flag or by allowed topic/mode.
    # BBA-9 review fix (Hy41): buffered_entitled requires a task_id proof
    # (analog to buffered_exception) - topic alone is not sufficient.
    if cell.get("buffered_entitled") is True:
        task_id = cell.get("buffered_entitled_task_id", cell.get("task_id"))
        if not _is_text(task_id):
            return BufferedDecision(
                False,
                f"buffered_entitled missing task_id for topic {topic_s!r} (task_id required; analog buffered_exception)",
            )
        return BufferedDecision(True, f"buffered allowed: buffered_entitled for topic {topic_s!r} task_id={str(task_id).strip()!r}")
    if _topic_allowed_for_buffered(topic_s):
        return BufferedDecision(True, f"buffered allowed for topic {topic_s!r}")

    # Exception path.
    exc = cell.get("buffered_exception")
    if exc is None:
        return BufferedDecision(
            False,
            f"buffered not allowed for topic {topic_s!r} (allowed: ple_io_mode/statfs_direct/buffered_entitled or valid exception)",
        )
    if not isinstance(exc, Mapping):
        return BufferedDecision(False, "buffered_exception must be an object")

    problems: list[str] = []
    reason = exc.get("reason")
    task_id = exc.get("task_id")
    cells = exc.get("cells")
    expires_at = exc.get("expires_at")

    if not _is_text(reason):
        problems.append("reason missing")
    if not _is_text(task_id):
        problems.append("task_id missing")
    # "cells" must be present and non-empty (list of cell ids/names or count-bearing description).
    cell_ids_allowed: set[str] = set()
    if cells is None:
        problems.append("cells missing")
    elif isinstance(cells, (list, tuple, set)):
        if len(cells) == 0:
            problems.append("cells empty")
        else:
            cell_ids_allowed = {str(v).strip() for v in cells if isinstance(v, (str, int)) and str(v).strip()}
            if not cell_ids_allowed:
                problems.append("cells empty")
    elif isinstance(cells, str):
        if not cells.strip():
            problems.append("cells empty")
        else:
            cell_ids_allowed = {cells.strip()}
    elif isinstance(cells, int) and not isinstance(cells, bool):
        # count is not name-bound; BBA-8 review fix requires named cells.
        problems.append("cells must name cell ids (count is not name-bound)")
    else:
        problems.append("cells missing/invalid")

    expiry_date, expiry_err = _parse_expiry(expires_at)
    if expiry_err:
        problems.append(expiry_err)
    elif expiry_date is not None and expiry_date < today:
        problems.append(f"expired ({expiry_date.isoformat()} < {today.isoformat()})")

    # BBA-8 review fix: exception may only release the named cell(s).
    if not problems and cell_ids_allowed:
        my_ids = {
            str(cell.get(k)).strip()
            for k in ("id", "name", "label", "cell_id")
            if isinstance(cell.get(k), (str, int)) and str(cell.get(k)).strip()
        }
        if not (my_ids & cell_ids_allowed):
            problems.append(
                f"cell not named in buffered_exception.cells (cell ids={sorted(my_ids) or ['<none>']}, allowed={sorted(cell_ids_allowed)})"
            )

    if problems:
        return BufferedDecision(
            False,
            f"buffered_exception invalid for topic {topic_s!r}: " + "; ".join(problems),
        )

    return BufferedDecision(
        True,
        f"buffered allowed by exception task_id={str(task_id).strip()!r} reason={str(reason).strip()!r} expires_at={expiry_date.isoformat()}",
        exception_applied=True,
    )


def _cell_label(cell: Mapping[str, Any], index: int) -> str:
    for k in ("id", "name", "label", "cell_id"):
        v = cell.get(k)
        if _is_text(v):
            return str(v).strip()
    return f"cell[{index}]"


# --- BBA-10: tool rule ------------------------------------------------------
# "Jede Zelle hat genau ein `tool`."
# "Beide zusammen nur mit `tool_comparison: true`."
# "Eigener Load je Tool" -> tool is part of load_key.
# "Reihenfolge je Kategorie abwechselnd getauscht. Bei ungerader Kategorienzahl
#  oder fehlendem Tausch ablehnen." (No "ABBA-Logik" term.)

def _tool_comparison_enabled(cell: Mapping[str, Any]) -> bool:
    return cell.get("tool_comparison") is True


ALLOWED_TOOLS: frozenset[str] = frozenset({"betterbench", "basalt-bench"})


def _normalize_tool(cell: Mapping[str, Any]) -> tuple[str | None, str | None]:
    """Return (tool, error). Missing tool is allowed for backward compat.

    BBA-10: a cell has exactly one tool. A list/tuple/set of tools is a
    double-cell and is rejected (even with tool_comparison: true the cell
    itself must still carry exactly one tool).
    """
    if "tool" not in cell and "tools" not in cell:
        return None, None
    if "tools" in cell and "tool" not in cell:
        tools = cell.get("tools")
        if isinstance(tools, (list, tuple, set)):
            return None, "cell must have exactly one tool (got multiple tools; double cell not allowed without per-cell single tool)"
        return None, "cell must declare exactly one tool via 'tool'"
    value = cell.get("tool")
    if isinstance(value, (list, tuple, set)):
        return None, "cell must have exactly one tool (double cell / multiple tools in one cell)"
    if not _is_text(value):
        return None, "tool must be a non-empty string (exactly one tool per cell)"
    # Reject obvious multi-tool encoding.
    parts = [p.strip() for p in str(value).replace(";", ",").split(",") if p.strip()]
    if len(parts) > 1:
        return None, "cell must have exactly one tool (multiple tools encoded in one cell)"
    tool = str(value).strip()
    # BBA-10 review fix (Hy41 A3): allowlist exact tool names from audit.
    if tool not in ALLOWED_TOOLS:
        return None, (
            f"tool must be one of {sorted(ALLOWED_TOOLS)!r} (exact name); got {str(value)!r}"
        )
    return tool, None


def _comparison_group_id(cell: Mapping[str, Any]) -> str:
    for k in ("comparison_id", "tool_comparison_id"):
        v = cell.get(k)
        if _is_text(v):
            return str(v).strip()
    topic = str(cell.get("topic") or "").strip()
    return f"topic:{topic}"


def _validate_tool_comparisons(accepted: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Validate BBA-10 tool-comparison rules on accepted cells.

    Returns list of rejection dicts (to be moved from accepted to rejected).
    """
    comp_cells = [c for c in accepted if c.get("_tool_comparison")]
    if not comp_cells:
        return []

    rejections: list[dict[str, Any]] = []
    groups: dict[str, list[dict[str, Any]]] = {}
    order: list[str] = []
    for c in comp_cells:
        gid = c.get("_comparison_group_id") or "topic:"
        if gid not in groups:
            groups[gid] = []
            order.append(gid)
        groups[gid].append(c)

    for gid in order:
        gcells = groups[gid]
        for c in gcells:
            if not c.get("_tool_comparison"):
                rejections.append({
                    "index": c["_index"], "id": c["id"], "topic": c.get("topic"),
                    "reason": "tool comparison cell missing tool_comparison: true",
                })
        tools = [c.get("tool") for c in gcells if isinstance(c.get("tool"), str)]
        distinct_tools = list(dict.fromkeys(tools))
        if len(distinct_tools) < 2:
            for c in gcells:
                rejections.append({
                    "index": c["_index"], "id": c["id"], "topic": c.get("topic"),
                    "reason": "tool_comparison requires exactly two distinct tools across the comparison group",
                })
            continue
        if len(distinct_tools) > 2:
            for c in gcells:
                rejections.append({
                    "index": c["_index"], "id": c["id"], "topic": c.get("topic"),
                    "reason": f"tool_comparison allows exactly two tools, got {distinct_tools!r}",
                })
            continue

        # Category alternation check.
        cat_order: list[str] = []
        cat_tools: dict[str, list[str]] = {}
        missing_category = False
        for c in gcells:
            cat = c.get("category")
            if not _is_text(cat):
                missing_category = True
                continue
            cat_name = str(cat).strip()
            if cat_name not in cat_tools:
                cat_tools[cat_name] = []
                cat_order.append(cat_name)
            tool = c.get("tool")
            if isinstance(tool, str):
                cat_tools[cat_name].append(tool)

        # BBA-10 review fix (A4): missing category in a tool comparison must be
        # rejected (not counted as an implicit category).
        if missing_category or not cat_order:
            for c in gcells:
                rejections.append({
                    "index": c["_index"], "id": c["id"], "topic": c.get("topic"),
                    "reason": "tool_comparison requires category per cell to verify alternating order (missing category)",
                })
            continue

        if len(cat_order) % 2 != 0:
            for c in gcells:
                rejections.append({
                    "index": c["_index"], "id": c["id"], "topic": c.get("topic"),
                    "reason": f"tool_comparison rejected: odd number of categories ({len(cat_order)}) cannot be balanced",
                })
            continue

        bad = False
        for cat_name in cat_order:
            seen = list(dict.fromkeys(cat_tools[cat_name]))
            if sorted(seen) != sorted(distinct_tools):
                for c in gcells:
                    ccat = str(c.get("category") or "").strip()
                    if ccat == cat_name:
                        rejections.append({
                            "index": c["_index"], "id": c["id"], "topic": c.get("topic"),
                            "reason": f"tool_comparison category {cat_name!r} missing tool swap (needs both tools: {distinct_tools!r})",
                        })
                bad = True
        if bad:
            continue

        orders = [list(dict.fromkeys(cat_tools[cn])) for cn in cat_order]
        for i in range(1, len(orders)):
            if orders[i] == orders[i - 1]:
                for c in gcells:
                    rejections.append({
                        "index": c["_index"], "id": c["id"], "topic": c.get("topic"),
                        "reason": f"tool_comparison rejected: category order not alternated at {cat_order[i-1]!r}->{cat_order[i]!r}",
                    })
                bad = True
                break
        if bad:
            continue

        if orders[0] == orders[-1]:
            for c in gcells:
                rejections.append({
                    "index": c["_index"], "id": c["id"], "topic": c.get("topic"),
                    "reason": "tool_comparison rejected: swap is not balanced across categories",
                })
            continue

    seen_idx: set[int] = set()
    uniq: list[dict[str, Any]] = []
    for r in rejections:
        if r["index"] in seen_idx:
            continue
        seen_idx.add(r["index"])
        uniq.append(r)
    return uniq


def _is_control(cell: Mapping[str, Any]) -> bool:
    if cell.get("control") is True:
        return True
    role = cell.get("role")
    if isinstance(role, str) and role.strip().lower() == "control":
        return True
    kind = cell.get("kind")
    if isinstance(kind, str) and kind.strip().lower() == "control":
        return True
    return False


def _ab_block(cell: Mapping[str, Any]) -> str | None:
    for name in ("ab_block", "block"):
        v = cell.get(name)
        if isinstance(v, str):
            vv = v.strip().upper()
            if vv in ABBA_INDEX:
                return vv
    return None


def _ab_sequence(cell: Mapping[str, Any]) -> str:
    v = cell.get("ab_sequence")
    if _is_text(v):
        return str(v).strip()
    # Stable default: cells without explicit sequence share "default".
    return "default"


def _rotate(items: list[dict[str, Any]], *, key_material: str) -> list[dict[str, Any]]:
    """Deterministic rotation of measurement cells (BBA-8: 'Zellen rotieren').

    Stable for the same input. The offset is derived from the group key so
    different groups do not all start at the same position; same group key =>
    same rotation.
    """
    if len(items) <= 1:
        return list(items)
    digest = hashlib.sha256(key_material.encode("utf-8")).digest()
    offset = int.from_bytes(digest[:2], "big") % len(items)
    if offset == 0:
        return list(items)
    return items[offset:] + items[:offset]


def _cell_ref(cell: Mapping[str, Any], index: int) -> dict[str, Any]:
    return {
        "index": index,
        "id": _cell_label(cell, index),
        "topic": cell.get("topic"),
        "ab_block": _ab_block(cell),
        "buffered": is_buffered(cell),
    }


def _place_control(cells: list[dict[str, Any]], *, key_material: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Place control cell at start and end of a group.

    BBA-8: "Kontrollzelle am Anfang und Ende jeder Gruppe."
    If no control exists, the first measurement cell is used as control
    (duplicated as boundary marker) and marked as control_synthesized so the
    plan does not silently pretend a real control existed. If the group is a
    single control cell, it appears at start and end.
    """
    controls = [c for c in cells if c.get("_is_control")]
    measurements = [c for c in cells if not c.get("_is_control")]

    meta: dict[str, Any] = {"control_synthesized": False}
    if controls:
        control_start = controls[0]
        control_end = controls[-1] if len(controls) > 1 else controls[0]
        # Keep remaining controls in the middle in stable order.
        middle_controls = controls[1:-1] if len(controls) > 2 else []
        middle = _rotate(measurements + middle_controls, key_material=key_material)
        ordered = [control_start] + middle + [control_end]
    elif measurements:
        rotated = _rotate(measurements, key_material=key_material)
        control_start = rotated[0]
        control_end = rotated[0]
        # Mark synthesized boundary so output is honest.
        meta["control_synthesized"] = True
        meta["control_source"] = control_start.get("id")
        ordered = [control_start] + rotated[1:] + [dict(control_end, _control_end_mirror=True)]
    else:
        ordered = []

    # Strip internal markers for output.
    cleaned: list[dict[str, Any]] = []
    for item in ordered:
        out = {k: v for k, v in item.items() if not k.startswith("_")}
        cleaned.append(out)
    meta["cells"] = cleaned
    return cleaned, meta


def _group_record(
    *,
    key: Mapping[str, Any],
    kid: str,
    ordered_cells: list[dict[str, Any]],
    control_synthesized: bool,
    control_source: str | None = None,
    note: str = "",
    ab_sequence: str | None = None,
    ab_block: str | None = None,
) -> dict[str, Any]:
    # Estimated load time only when measured. The planner has no measurement
    # source in BBA-8 (audit: "geschätzte Ladezeit nur bei gemessenem Wert").
    # We expose the field as None/"unknown" unless a measured value is passed in
    # per cell (not defined by audit); kept explicit and never invented.
    measured_times = []
    for c in ordered_cells:
        v = c.get("measured_load_time_s")
        if isinstance(v, (int, float)) and not isinstance(v, bool) and v >= 0:
            measured_times.append(float(v))
    estimated_load_time_s = measured_times[0] if len(measured_times) == 1 else (
        sum(measured_times) / len(measured_times) if measured_times else None
    )

    rec: dict[str, Any] = {
        "load_key_id": kid,
        "load_key": dict(key),
        "loads": 1,
        "estimated_load_time_s": estimated_load_time_s,
        "control_at_start_and_end": len(ordered_cells) >= 2 and ordered_cells[0].get("id") == ordered_cells[-1].get("id"),
        "control_synthesized": control_synthesized,
        "cells": ordered_cells,
    }
    if control_source is not None:
        rec["control_source"] = control_source
    if note:
        rec["note"] = note
    if ab_sequence is not None:
        rec["ab_sequence"] = ab_sequence
    if ab_block is not None:
        rec["ab_block"] = ab_block
    return rec


def plan_cells(
    cells: Sequence[Mapping[str, Any]],
    *,
    today: date | None = None,
) -> dict[str, Any]:
    """Build a BBA-8 execution plan.

    Returns a JSON-safe dict with stable ordering.  No engine/SSH/systemctl.
    """
    accepted: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []

    for idx, raw in enumerate(cells):
        if not isinstance(raw, Mapping):
            rejected.append({
                "index": idx,
                "id": f"cell[{idx}]",
                "topic": None,
                "reason": "cell must be a mapping/object",
            })
            continue
        cell = dict(raw)
        decision = evaluate_buffered(cell, today=today)
        ref = _cell_ref(cell, idx)
        ref["buffered_decision"] = decision.reason
        if not decision.allowed:
            rejected.append({
                "index": idx,
                "id": ref["id"],
                "topic": ref.get("topic"),
                "buffered": ref["buffered"],
                "reason": decision.reason,
            })
            continue
        # BBA-8 review fix: missing/empty required load key -> reject (never group as None).
        missing_keys = _missing_required_load_keys(cell)
        if missing_keys:
            rejected.append({
                "index": idx,
                "id": ref["id"],
                "topic": ref.get("topic"),
                "buffered": ref["buffered"],
                "reason": "missing required load key(s): " + ", ".join(missing_keys) + " (cell not grouped)",
            })
            continue
        # BBA-10: each cell has exactly one tool.
        tool_value, tool_err = _normalize_tool(cell)
        if tool_err is not None:
            rejected.append({
                "index": idx,
                "id": ref["id"],
                "topic": ref.get("topic"),
                "buffered": ref["buffered"],
                "reason": tool_err,
            })
            continue
        accepted.append({
            "_index": idx,
            "_is_control": _is_control(cell),
            **ref,
            "tool": tool_value,
            "category": cell.get("category"),
            "_tool_comparison": _tool_comparison_enabled(cell),
            "_comparison_group_id": _comparison_group_id(cell),
            "load_key": load_key(cell),
            "load_key_id": load_key_id(load_key(cell)),
            # Preserve measured load time if present (no invention).
            **({"measured_load_time_s": cell.get("measured_load_time_s")}
               if isinstance(cell.get("measured_load_time_s"), (int, float))
               and not isinstance(cell.get("measured_load_time_s"), bool) else {}),
        })

    # BBA-10: reject unapproved tool comparisons (two tools together only with
    # tool_comparison: true). Comparison scope is (comparison_group_id).
    tool_groups: dict[str, list[dict[str, Any]]] = {}
    tool_group_order: list[str] = []
    for c in accepted:
        if c.get("tool") is None:
            continue
        gid = c.get("_comparison_group_id") or "topic:"
        if gid not in tool_groups:
            tool_groups[gid] = []
            tool_group_order.append(gid)
        tool_groups[gid].append(c)
    unapproved: list[dict[str, Any]] = []
    for gid in tool_group_order:
        gcells = tool_groups[gid]
        distinct_tools = list(dict.fromkeys([c["tool"] for c in gcells if isinstance(c.get("tool"), str)]))
        if len(distinct_tools) > 1:
            for c in gcells:
                if not c.get("_tool_comparison"):
                    unapproved.append({
                        "index": c["_index"],
                        "id": c["id"],
                        "topic": c.get("topic"),
                        "reason": (
                            f"double cell / tool comparison without approval: tools {distinct_tools!r} "
                            f"share comparison group {gid!r}; set tool_comparison: true and satisfy alternation rules"
                        ),
                    })
    if unapproved:
        bad_idx = {r["index"] for r in unapproved}
        rejected.extend(unapproved)
        accepted = [c for c in accepted if c["_index"] not in bad_idx]

    # BBA-10: validate approved tool comparisons (alternating order per category,
    # odd category count / missing swap => reject).
    comp_rejections = _validate_tool_comparisons(accepted)
    if comp_rejections:
        bad_idx = {r["index"] for r in comp_rejections}
        rejected.extend(comp_rejections)
        accepted = [c for c in accepted if c["_index"] not in bad_idx]

    # Split ABBA from normal.
    abba_cells = [c for c in accepted if c.get("ab_block") in ABBA_INDEX]
    normal_cells = [c for c in accepted if c.get("ab_block") not in ABBA_INDEX]

    # Build ABBA sequences in first-seen sequence order.
    seq_order: list[str] = []
    seq_blocks: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for c in abba_cells:
        seq = _ab_sequence(c)
        if seq not in seq_blocks:
            seq_blocks[seq] = {b: [] for b in ABBA_ORDER}
            seq_order.append(seq)
        seq_blocks[seq][c["ab_block"]].append(c)

    # Build normal groups by load key in first-seen order.
    normal_group_order: list[str] = []
    normal_groups: dict[str, dict[str, Any]] = {}
    for c in normal_cells:
        kid = c["load_key_id"]
        if kid not in normal_groups:
            normal_groups[kid] = {"load_key": c["load_key"], "cells": []}
            normal_group_order.append(kid)
        normal_groups[kid]["cells"].append(c)

    # Determine overall unit ordering by first appearance in accepted list.
    # A unit is ("abba", seq) or ("normal", kid).
    unit_order: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for c in accepted:
        if c.get("ab_block") in ABBA_INDEX:
            unit = ("abba", _ab_sequence(c))
        else:
            unit = ("normal", c["load_key_id"])
        if unit not in seen:
            seen.add(unit)
            unit_order.append(unit)

    groups: list[dict[str, Any]] = []
    total_loads = 0

    for kind, ident in unit_order:
        if kind == "normal":
            g = normal_groups[ident]
            ordered, meta = _place_control(g["cells"], key_material=ident)
            rec = _group_record(
                key=g["load_key"],
                kid=ident,
                ordered_cells=ordered,
                control_synthesized=meta["control_synthesized"],
                control_source=meta.get("control_source"),
            )
            groups.append(rec)
            total_loads += 1
        else:
            seq = ident
            blocks = seq_blocks[seq]
            # Emit in fixed ABBA order (A1/B1/B2/A2) - never collapse to A-A-B-B.
            present_blocks = [b for b in ABBA_ORDER if blocks.get(b)]
            for block_name in present_blocks:
                block_cells = blocks[block_name]
                # Preserve ABBA: do not merge same-key blocks; each block is a load.
                # Within the block, rotate measurement cells deterministically.
                kid = block_cells[0]["load_key_id"] if block_cells else load_key_id({})
                key = block_cells[0]["load_key"] if block_cells else {}
                # If block mixes load keys, keep as-is but note (shouldn't happen).
                mixed = len({c["load_key_id"] for c in block_cells}) > 1
                ordered, meta = _place_control(block_cells, key_material=f"{seq}:{block_name}:{kid}")
                note = "ABBA block preserved (no A-A-B-B collapse)"
                if mixed:
                    note += "; mixed load keys inside block"
                rec = _group_record(
                    key=key,
                    kid=kid,
                    ordered_cells=ordered,
                    control_synthesized=meta["control_synthesized"],
                    control_source=meta.get("control_source"),
                    note=note,
                    ab_sequence=seq,
                    ab_block=block_name,
                )
                groups.append(rec)
                total_loads += 1
            # If ABBA sequence is incomplete, record that in plan (honest).
            missing = [b for b in ABBA_ORDER if not blocks.get(b)]
            if missing:
                groups.append({
                    "load_key_id": None,
                    "load_key": None,
                    "loads": 0,
                    "estimated_load_time_s": None,
                    "control_at_start_and_end": False,
                    "control_synthesized": False,
                    "cells": [],
                    "note": f"ABBA sequence {seq!r} incomplete; missing blocks: {','.join(missing)}",
                    "ab_sequence": seq,
                    "ab_block": None,
                    "incomplete": True,
                })

    # Estimated load time total only when all contributing groups have a measured value.
    measured = [g["estimated_load_time_s"] for g in groups if g.get("loads", 0) > 0]
    if measured and all(v is not None for v in measured):
        total_estimated_load_time_s: float | None = sum(v for v in measured if v is not None)
        estimated_load_time_note = "sum of measured per-group load times"
    else:
        total_estimated_load_time_s = None
        estimated_load_time_note = "unknown (no measured load-time evidence; BBA-8 forbids invented times)"

    return {
        "schema": "betterbench-cell-plan/v1",
        "groups": groups,
        "loads_total": total_loads,
        "estimated_load_time_s": total_estimated_load_time_s,
        "estimated_load_time_note": estimated_load_time_note,
        "rejected_cells": rejected,
        "accepted_cells": len(accepted),
        "rejected_count": len(rejected),
    }

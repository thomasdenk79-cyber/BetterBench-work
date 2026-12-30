"""Optional engine-internal fields supplied by the server or an adapter.

A plain HTTP benchmark client cannot see expert placement, PLE row-cache
counters or engine verify windows.  BetterBench therefore never estimates
them: it only records values the server explicitly returns (response/usage
extension fields) or a server adapter supplies, under their real source
label.  Absent values stay absent and are rendered as ``not supplied`` --
never as zero.

Definitions (also documented in the hardening report):
  * expert_vram_hit_pct: share of expert lookups served from VRAM over the
    measurement window (server counter delta or per-request reported value).
  * ple_rc_hit_pct: share of PLE row-cache lookups served from the cache.
  * ple_rc_fill_pct: row-cache occupancy as percentage of its capacity.

The parser accepts only finite numbers in [0, 100] (hit/fill percentages)
and keeps the source label attached to every value.
"""
from __future__ import annotations

import math
from typing import Any

MISSING = "not supplied"

# Canonical field -> accepted server/response aliases (lower-case).
ALIASES: dict[str, tuple[str, ...]] = {
    "expert_vram_hit_pct": (
        "expert_vram_hit_pct", "expert_vram_hit", "expert_hit_pct",
        "expert_cache_hit_pct", "expert_vram_hit_percent",
    ),
    "ple_rc_hit_pct": (
        "ple_rc_hit_pct", "ple_rc_hit", "ple_cache_hit_pct",
        "ple_rc_hit_percent", "rc_hit_pct",
    ),
    "ple_rc_fill_pct": (
        "ple_rc_fill_pct", "ple_rc_fill", "ple_rc_used_pct",
        "rc_fill_pct", "ple_rc_fill_percent",
    ),
}

FIELD_DEFINITIONS = {
    "expert_vram_hit_pct": (
        "share of expert lookups served from VRAM in the measurement window; "
        "requires server-reported counter/per-request value (engine log or "
        "timings adapter), not derivable from client HTTP timing"),
    "ple_rc_hit_pct": (
        "share of PLE row-cache lookups served from the cache; requires "
        "server-side counter/per-request value"),
    "ple_rc_fill_pct": (
        "PLE row-cache occupancy as percentage of capacity; requires "
        "server-side gauge/counter"),
}


def _valid_pct(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    v = float(value)
    if not math.isfinite(v) or v < 0.0 or v > 100.0:
        return None
    return v


def _norm_key(key: str) -> str:
    return str(key).strip().lower().replace("-", "_").replace(" ", "_")


def extract_from_mapping(mapping: Any, *, source: str = "server_response",
                         out: dict | None = None) -> dict:
    """Extract known engine fields from one mapping (top-level or nested).

    Returns ``{canonical: {"value": float, "source": source, "raw_key": key}}``.
    Only explicit numeric values in [0, 100] are accepted.
    """
    res = {} if out is None else out
    if not isinstance(mapping, dict):
        return res
    for key, value in mapping.items():
        nk = _norm_key(key)
        for canonical, aliases in ALIASES.items():
            if nk in aliases:
                pct = _valid_pct(value)
                if pct is not None and canonical not in res:
                    res[canonical] = {
                        "value": pct,
                        "source": source,
                        "raw_key": str(key),
                    }
                break
    return res


def extract_engine_fields(obj: Any, *,
                          source: str = "server_response") -> dict | None:
    """Extract engine fields from a response object and common sub-blocks."""
    if not isinstance(obj, dict):
        return None
    found: dict = {}
    containers = [obj]
    for key in ("timings", "timing", "engine", "stats", "metrics",
                "usage", "prompt_tokens_details", "completion_tokens_details"):
        sub = obj.get(key)
        if isinstance(sub, dict):
            containers.append(sub)
            for inner in ("timings", "engine", "stats", "metrics"):
                deep = sub.get(inner)
                if isinstance(deep, dict):
                    containers.append(deep)
    for c in containers:
        extract_from_mapping(c, source=source, out=found)
    return found or None


def summarize_engine_fields(results: dict) -> dict:
    """Aggregate per-run engine fields by phase with explicit missing labels.

    Inputs:
      * per-run ``engine`` dicts on single_stream / prefill / concurrency rows
        (values either float or ``{"value": float, "source": str}``);
      * optional ``results["server_adapter"]["engine_fields"]`` mapping
        canonical name -> value or {value, source, phase/window/n}.
    Returns field summaries plus per-phase means with sample counts.
    """
    phase_values: dict[str, dict[str, list[tuple[float, str]]]] = {}

    def add(phase: str, field: str, value: Any, source: str) -> None:
        if isinstance(value, dict):
            source = str(value.get("source") or source)
            value = value.get("value")
        pct = _valid_pct(value)
        if pct is None:
            return
        phase_values.setdefault(phase, {}).setdefault(field, []).append(
            (pct, source))

    for cat, recs in (results.get("single_stream") or {}).items():
        for r in recs or []:
            eng = r.get("engine") if isinstance(r, dict) else None
            if isinstance(eng, dict):
                for field, val in eng.items():
                    if field in ALIASES:
                        add("single_stream", field, val, "server_response")

    for d in results.get("prefill") or []:
        if d.get("skipped"):
            continue
        for field in ALIASES:
            vals = d.get(field) or []
            if isinstance(vals, list):
                for v in vals:
                    add("prefill", field, v, "server_response")
        cold = d.get("cold_first") or {}
        if isinstance(cold, dict):
            for field in ALIASES:
                if field in cold:
                    add("cold_first_prefill", field, cold[field],
                        "server_response")

    for row in results.get("concurrency") or []:
        if row.get("skipped"):
            continue
        for field in ALIASES:
            vals = row.get(field) or []
            if isinstance(vals, list):
                for v in vals:
                    add("concurrency", field, v, "server_response")

    adapter = results.get("server_adapter") or {}
    adapter_fields = adapter.get("engine_fields") if isinstance(adapter, dict) else None
    if isinstance(adapter_fields, dict):
        for field, entry in adapter_fields.items():
            if field not in ALIASES:
                continue
            entries = entry if isinstance(entry, list) else [entry]
            for e in entries:
                if isinstance(e, dict):
                    phase = str(e.get("phase") or "server_adapter")
                    src = str(e.get("source") or "server_adapter")
                    val = e.get("value")
                    if "n" in e and isinstance(e.get("n"), int):
                        # explicit n repeats the mean with the recorded count
                        for _ in range(max(0, e["n"])):
                            add(phase, field, val, src)
                    else:
                        add(phase, field, val, src)
                else:
                    add("server_adapter", field, e, "server_adapter")

    phases: dict[str, dict[str, dict]] = {}
    field_totals: dict[str, list[tuple[float, str]]] = {}
    for phase, fields in phase_values.items():
        for field, vals in fields.items():
            field_totals.setdefault(field, []).extend(vals)
            phases.setdefault(phase, {})[field] = {
                "mean": sum(v for v, _ in vals) / len(vals),
                "n": len(vals),
                "sources": sorted({s for _, s in vals}),
            }

    fields_out = {}
    for field in ALIASES:
        vals = field_totals.get(field) or []
        if vals:
            fields_out[field] = {
                "mean": sum(v for v, _ in vals) / len(vals),
                "n": len(vals),
                "sources": sorted({s for _, s in vals}),
                "status": "reported",
            }
        else:
            fields_out[field] = {
                "mean": None, "n": 0, "sources": [],
                "status": MISSING,
                "definition": FIELD_DEFINITIONS[field],
            }
    return {
        "fields": fields_out,
        "phases": phases,
        "missing": [f for f, v in fields_out.items()
                    if v["status"] == MISSING],
        "definitions": FIELD_DEFINITIONS,
        "client_limitation": (
            "HTTP client timing cannot observe engine internals; values are "
            "only present when the server response or a server adapter "
            "explicitly supplied them."),
    }

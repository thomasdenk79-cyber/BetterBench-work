"""B4 report rendering: owner-required fields, power/energy and comparisons.

Everything here is computed from stored raw data (``report.json``/results JSON,
its sibling ``provenance.json`` and the copied raw CSV when the JSON has no
``power_series`` yet).  Missing metadata is shown as the literal
``not supplied`` -- never guessed or filled from a different host.

The same model (:func:`build_run_b4`, :func:`build_comparison`) feeds both the
HTML and the Markdown renderers so the two views cannot drift apart.
"""
from __future__ import annotations

import base64
import contextvars
import csv
import html
import json
import math
import re
import statistics
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from .engine_fields import MISSING
from .machine import is_synthetic_server_meta
from .metrics import paired_compare
from .power import parse_power_csv

# Report render timing collector (context-local; no per-frame timers).
_GIF_TIMING: contextvars.ContextVar[dict | None] = contextvars.ContextVar(
    "bb_gif_timing", default=None)


@contextmanager
def capture_render_gif_timing():
    """Collect perf_counter timing of GIF generation for the current render."""
    acc: dict = {"gif_ms": 0.0, "gif_calls": 0, "gif_missing_reasons": []}
    token = _GIF_TIMING.set(acc)
    try:
        yield acc
    finally:
        _GIF_TIMING.reset(token)


def _gif_timer_start() -> float | None:
    return time.perf_counter() if _GIF_TIMING.get() is not None else None


def _gif_timer_record(t0: float | None, *, rendered: bool,
                      reason: str | None = None) -> None:
    if t0 is None:
        return
    acc = _GIF_TIMING.get()
    if acc is None:
        return
    if rendered:
        acc["gif_ms"] += max(0.0, (time.perf_counter() - t0) * 1000.0)
        acc["gif_calls"] += 1
    elif reason:
        acc["gif_missing_reasons"].append(reason)


def attach_render_metadata(results: dict, *, render_ms: float,
                           gif_acc: dict, channels: list[str]) -> dict:
    """Write measured report-render timings into results metadata.

    None is used with an explicit reason where a phase was not measured
    (e.g. no HTML/GIF in a Markdown-only render); never 0 as a placeholder.
    """
    render_ms = max(0.0, float(render_ms))
    gif_ms = None
    gif_reason = None
    if gif_acc.get("gif_calls"):
        gif_ms = round(max(0.0, float(gif_acc["gif_ms"])), 3)
    else:
        reasons = sorted(set(gif_acc.get("gif_missing_reasons") or []))
        if "html" not in channels:
            gif_reason = "kein HTML-Render (nur Markdown)"
        elif reasons:
            gif_reason = "; ".join(reasons)
        else:
            gif_reason = "kein GIF im HTML-Render erzeugt"
    meta = {
        "render_ms": round(render_ms, 3),
        "render_gif_ms": gif_ms,
        "render_gif_reason": gif_reason,
        "render_gif_calls": int(gif_acc.get("gif_calls") or 0),
        "render_channels": list(channels),
        "render_timing": "time.perf_counter",
        "render_scope": ("Report-Render gesamt (Markdown+HTML im Aufruf) und "
                         "GIF-Pfad animated_watt_gif/animated_pareto_gif "
                         "inkl. Frames + encode_gif (ein Timer je Aufruf, "
                         "kein Per-Frame-Timer)"),
    }
    results["report_meta"] = meta
    meas = results.get("measurement")
    if isinstance(meas, dict):
        meas["render_ms"] = meta["render_ms"]
        meas["render_gif_ms"] = meta["render_gif_ms"]
        meas["render_gif_reason"] = meta["render_gif_reason"]
    return meta


# Server-meta keys that may carry tested patch/PR evidence.  Only values
# actually present in the supplied metadata are rendered.
_PATCH_KEYS = (
    "tested_patches", "patches", "tested_prs", "pr_list", "prs",
    "patches_tested", "patch_list",
)


def _esc(value: Any) -> str:
    return html.escape(str(value), quote=True)


def _num(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    f = float(value)
    return f if math.isfinite(f) else None


def _clean(value: Any) -> str:
    if value is None:
        return MISSING
    if isinstance(value, str):
        text = value.strip()
        return text if text and text != MISSING else MISSING
    if isinstance(value, (list, tuple)):
        parts = [str(x).strip() for x in value if str(x).strip()]
        return ", ".join(parts) if parts else MISSING
    if isinstance(value, dict):
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    return str(value)


def _fmt_num(value: Any, digits: int = 1, unit: str = "") -> str:
    v = _num(value)
    return MISSING if v is None else f"{v:,.{digits}f}{unit}"


def _fmt_bytes(value: Any) -> str:
    v = _num(value)
    if v is None:
        return MISSING
    if v >= 2**30:
        return f"{v / 2**30:,.1f} GiB ({int(v):,} B)"
    if v >= 2**20:
        return f"{v / 2**20:,.1f} MiB ({int(v):,} B)"
    return f"{int(v):,} B"


def finalize_file_size(text: str, marker: str = "__FILESIZE__") -> str:
    """Fill a visible header size marker with the final UTF-8 byte count."""
    if marker not in text:
        return text
    candidate = "0 B"
    for _ in range(20):
        rendered = text.replace(marker, candidate)
        size = len(rendered.encode("utf-8"))
        new = f"{size:,} B"
        if new == candidate:
            return rendered
        candidate = new
    return text.replace(marker, candidate)


# --------------------------------------------------------------------------- #
# Provenance / server metadata
# --------------------------------------------------------------------------- #
def provenance_path_for(source_path: str | None) -> Path | None:
    """Return the highest-precedence existing sibling provenance path."""
    if not source_path:
        return None
    path = Path(source_path)
    candidates: list[Path] = []
    if path.is_dir():
        candidates.append(path / "provenance.json")
    else:
        if path.name == "provenance.json":
            candidates.append(path)
        # Prefer the stem/name-specific sidecar written by --out and
        # power-attach BEFORE a generic run-dir provenance.json, so a mixed
        # directory never loads or overwrites the wrong provenance.
        candidates.extend([
            path.with_suffix(".provenance.json"),
            Path(str(path) + ".provenance.json"),
            path.parent / "provenance.json",
        ])
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def load_provenance(source_path: str | None) -> dict | None:
    """Load sibling provenance for a report path, if one of the names exists.

    Supports run-dir ``provenance.json`` and the ``--out`` sidecars
    ``<stem>.provenance.json`` / ``<name>.provenance.json`` written by the CLI.
    """
    path = provenance_path_for(source_path)
    if path is None:
        return None
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return doc if isinstance(doc, dict) else None


def _server_from_block(block: Any) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if not isinstance(block, dict):
        return out
    fields = block.get("fields")
    if isinstance(fields, dict):
        for key, entry in fields.items():
            val = entry.get("value") if isinstance(entry, dict) else entry
            if val is not None and val != "" and val != MISSING:
                out[str(key)] = val
    values = block.get("values")
    if isinstance(values, dict):
        for key, val in values.items():
            if val is not None and val != "" and val != MISSING:
                out.setdefault(str(key), val)
    return out


def server_values(results: dict | None, provenance: dict | None = None) -> dict[str, Any]:
    """Merge ``provenance.json.server`` (B2 fields) with report fallbacks.

    Precedence: provenance server block, report machine.server, server_adapter,
    flat ``server_*`` notes.  Synthetic/fixture server metadata is rejected just
    like :func:`betterbench.machine.server_block` does.
    """
    results = results if isinstance(results, dict) else {}
    values: dict[str, Any] = {}
    if isinstance(provenance, dict):
        values.update(_server_from_block(provenance.get("server")))
    mach = results.get("machine") if isinstance(results.get("machine"), dict) else {}
    values.update({k: v for k, v in _server_from_block(mach.get("server")).items()
                   if k not in values})
    adapter = results.get("server_adapter")
    if isinstance(adapter, dict) and not is_synthetic_server_meta(adapter):
        for key, val in adapter.items():
            if key in ("engine_fields", "warm_verified"):
                continue
            if val is not None and val != "" and val != MISSING:
                values.setdefault(str(key), val)
    # Legacy/peer docs may carry the full --server-meta document at
    # results["server_meta"] (without server_adapter/provenance); never read
    # the wrapper-only honest block as GPU hardware, but accept its fields
    # when present and not synthetic.
    server_meta = results.get("server_meta")
    if isinstance(server_meta, dict) and not is_synthetic_server_meta(server_meta):
        for key, val in server_meta.items():
            if key in ("engine_fields", "warm_verified"):
                continue
            if val is not None and val != "" and val != MISSING:
                values.setdefault(str(key), val)
    notes = ((results.get("env") or {}).get("notes") or {})
    if isinstance(notes, dict):
        for key, val in notes.items():
            if not isinstance(key, str):
                continue
            if key.startswith("server_"):
                canonical = key[7:]
            else:
                canonical = key
            if val not in (None, "", MISSING):
                values.setdefault(canonical, val)
    return values


_GPU_FIELD_ALIASES = {
    "name": ("name", "model", "gpu_model"),
    "power_limit_w": ("power_limit_w", "gpu_power_limit_w"),
    "vram_used_mib": ("vram_used_mib", "gpu_vram_used_mib",
                      "memory_used_mib"),
    "vram_total_mib": ("vram_total_mib", "gpu_vram_total_mib",
                       "memory_total_mib"),
    "power_draw_w": ("power_draw_w", "gpu_power_draw_w"),
}


def _gpu_first(entry: dict, aliases: tuple[str, ...]):
    for key in aliases:
        val = entry.get(key)
        if val is not None and val != "" and val != MISSING:
            return val
    return None


def _gpu_per_index(values: dict[str, Any], key: str,
                   count: int) -> list[Any]:
    """Per-GPU flat field: list/tuple/dict by index, scalar only for 1 GPU.

    A scalar for several GPUs is ambiguous; repeating it for every GPU would
    invent a value, so those slots stay None (honest ``not supplied``).
    """
    val = values.get(key)
    if val is None or val == "" or val == MISSING:
        return [None] * count
    if isinstance(val, (list, tuple)):
        return [val[i] if i < len(val) else None for i in range(count)]
    if isinstance(val, dict):
        out = []
        for i in range(count):
            item = val.get(str(i), val.get(i))
            out.append(item if item not in ("", MISSING) else None)
        return out
    if count == 1:
        return [val]
    return [None] * count


def _gpu_list(values: dict[str, Any]) -> list[dict[str, Any]]:
    inv = values.get("gpu_inventory")
    if isinstance(inv, list):
        out = []
        for idx, g in enumerate(inv):
            if not isinstance(g, dict):
                continue
            row = dict(g)
            row.setdefault("index", idx)
            for canonical, aliases in _GPU_FIELD_ALIASES.items():
                row[canonical] = _gpu_first(g, aliases)
            out.append(row)
        if out:
            return out
    # Flat fallback: gpu0/gpu1 names + per-index arrays/dicts/scalar (1 GPU).
    names = []
    for key in ("gpu0", "gpu1"):
        val = _clean(values.get(key))
        if val != MISSING:
            names.append(val)
    count = len(names)
    series_fields = (
        ("gpu_power_limit_w", "power_limit_w"),
        ("gpu_vram_used_mib", "vram_used_mib"),
        ("gpu_vram_total_mib", "vram_total_mib"),
        ("gpu_power_draw_w", "power_draw_w"),
    )
    for key, _ in series_fields:
        val = values.get(key)
        if isinstance(val, (list, tuple)):
            count = max(count, len(val))
        elif isinstance(val, dict):
            count = max(count, len(val))
    if count == 0:
        return []
    per_field = {canonical: _gpu_per_index(values, key, count)
                 for key, canonical in series_fields}
    out = []
    for idx in range(count):
        row = {
            "index": idx,
            "name": names[idx] if idx < len(names) else None,
        }
        for canonical in per_field:
            row[canonical] = per_field[canonical][idx]
        out.append(row)
    return out


def _patches(values: dict[str, Any], results: dict, provenance: dict | None) -> str:
    for key in _PATCH_KEYS:
        if key in values:
            txt = _clean(values.get(key))
            if txt != MISSING:
                return txt
    for container in (results, provenance or {}):
        keys = container.get("comment_keys") if isinstance(container, dict) else None
        if isinstance(keys, dict) and _clean(keys.get("patch")) != MISSING:
            return _clean(keys.get("patch"))
    comments = (results.get("comment"), (provenance or {}).get("comment"))
    for comment in comments:
        if isinstance(comment, str) and "patch:" in comment:
            for token in comment.split():
                if token.startswith("patch:"):
                    val = token.split(":", 1)[1].strip()
                    if val and val not in ("PENDING_P7", "PENDING"):
                        return val
    return MISSING


# --------------------------------------------------------------------------- #
# Power series and energy
# --------------------------------------------------------------------------- #
def power_model(results: dict | None) -> dict:
    """Normalized per-GPU watt curves from ``power_series`` (B1 format).

    Keeps GPUs separate by UUID (fallback index); never merges a 400 W and an
    80 W GPU into one line.  The top-level total series is reported separately.
    """
    results = results if isinstance(results, dict) else {}
    ps = results.get("power_series")
    if not isinstance(ps, dict):
        return {"available": False, "reason": "power_series missing",
                "gpus": {}, "total": None}
    if not ps.get("available"):
        return {"available": False,
                "reason": ps.get("reason") or "power series unavailable",
                "gpus": {}, "total": None}
    gpus: dict[str, dict] = {}
    raw_gpus = ps.get("gpus")
    if isinstance(raw_gpus, dict) and raw_gpus:
        for key, entry in raw_gpus.items():
            if not isinstance(entry, dict):
                continue
            samples = []
            for sample in entry.get("samples") or []:
                if not isinstance(sample, dict):
                    continue
                t = _num(sample.get("t_rel_s"))
                w = _num(sample.get("power_w"))
                if t is not None and w is not None:
                    samples.append({"t_rel_s": t, "power_w": w})
            if not samples:
                continue
            watts = [s["power_w"] for s in samples]
            gpus[str(key)] = {
                "key": str(key),
                "gpu_uuid": entry.get("gpu_uuid") or (
                    key if not str(key).startswith(("index:", "unknown")) else None),
                "gpu_index": entry.get("gpu_index"),
                "samples": samples,
                "n": len(samples),
                "last_w": watts[-1],
                "peak_w": max(watts),
                "min_w": min(watts),
                "mean_w": sum(watts) / len(watts),
                "missing_samples": entry.get("missing_samples"),
            }
    elif ps.get("samples"):
        key = str(ps.get("gpu_uuid") or "gpu0")
        samples = []
        for sample in ps.get("samples") or []:
            if not isinstance(sample, dict):
                continue
            t = _num(sample.get("t_rel_s"))
            w = _num(sample.get("power_w"))
            if t is not None and w is not None:
                samples.append({"t_rel_s": t, "power_w": w})
        if samples:
            watts = [s["power_w"] for s in samples]
            gpus[key] = {
                "key": key, "gpu_uuid": ps.get("gpu_uuid"),
                "gpu_index": ps.get("gpu_index"), "samples": samples,
                "n": len(samples), "last_w": watts[-1], "peak_w": max(watts),
                "min_w": min(watts), "mean_w": sum(watts) / len(watts),
                "missing_samples": None,
            }
    total = None
    total_samples = []
    for sample in ps.get("samples") or []:
        if not isinstance(sample, dict) or "gpus_present" not in sample:
            continue
        t = _num(sample.get("t_rel_s"))
        w = _num(sample.get("power_w"))
        if t is not None and w is not None:
            total_samples.append({"t_rel_s": t, "power_w": w})
    if total_samples:
        watts = [s["power_w"] for s in total_samples]
        total = {"samples": total_samples, "n": len(total_samples),
                 "last_w": watts[-1], "peak_w": max(watts),
                 "mean_w": sum(watts) / len(watts)}
    elif len(gpus) == 1:
        only = next(iter(gpus.values()))
        total = dict(only)
    return {"available": bool(gpus), "reason": None if gpus else
            (ps.get("reason") or "power series has no samples"),
            "gpus": gpus, "total": total}


def power_from_raw_csv(results: dict, base_dir: Path | None = None) -> dict | None:
    """Fallback: parse a copied raw CSV referenced by power-log-ref.json."""
    if not base_dir or not isinstance(results, dict):
        return None
    if isinstance(results.get("power_series"), dict):
        return results["power_series"]
    ref_path = base_dir / "power-log-ref.json"
    if not ref_path.is_file():
        return None
    try:
        ref = json.loads(ref_path.read_text(encoding="utf-8"))
        copy = ref.get("copy")
        if not copy:
            return None
        raw = (base_dir / str(copy)).read_bytes()
        return parse_power_csv(raw.decode("utf-8", "replace"))
    except (OSError, ValueError, KeyError):
        return None


def energy_rows(results: dict | None) -> list[dict]:
    """Per-stage (or per-phase) energy rows from ``power_energy`` (trapezoid)."""
    results = results if isinstance(results, dict) else {}
    pe = results.get("power_energy")
    if not isinstance(pe, dict):
        return []
    rows: list[dict] = []
    stages = pe.get("stages")
    if isinstance(stages, dict) and stages:
        for name, entry in stages.items():
            if isinstance(entry, dict):
                rows.append(_energy_row("stage", str(name), entry))
        total = pe.get("total")
        if isinstance(total, dict):
            rows.append(_energy_row("total", "total", total))
        return rows
    phases = pe.get("phases")
    if isinstance(phases, dict) and phases:
        for name, entry in phases.items():
            if isinstance(entry, dict):
                rows.append(_energy_row("phase", str(name), entry))
    total = pe.get("total")
    if isinstance(total, dict) and total:
        rows.append(_energy_row("total", "total", total))
    return rows


def _energy_row(scope: str, name: str, entry: dict) -> dict:
    return {
        "scope": scope, "stage": name,
        "energy_j": _num(entry.get("energy_j")),
        "tokens": entry.get("tokens"),
        "energy_per_token_j": _num(entry.get("energy_per_token_j")),
        "coverage_s": _num(entry.get("covered_s")),
        "duration_s": _num(entry.get("duration_s")),
        "token_basis": entry.get("token_basis"),
        "all_gpus_covered": entry.get("all_gpus_covered"),
        "reason": entry.get("reason"),
    }


def total_energy_per_token(rows: list[dict]) -> tuple[float | None, str | None]:
    """Aggregate energy/token from stage rows where both energy and tokens exist."""
    energy = 0.0
    tokens = 0.0
    found = False
    for row in rows:
        if row.get("scope") != "stage":
            continue
        e = _num(row.get("energy_j"))
        t = _num(row.get("tokens"))
        if e is not None and t is not None and t > 0:
            energy += e
            tokens += t
            found = True
    if found and tokens > 0:
        return energy / tokens, "sum of stages"
    for row in rows:
        if row.get("scope") == "total" and row.get("energy_per_token_j") is not None:
            return _num(row["energy_per_token_j"]), "total"
    return None, None


# --------------------------------------------------------------------------- #
# Single-run B4 model: mandatory owner fields + power/energy section
# --------------------------------------------------------------------------- #
def _peer_metrics(results: dict) -> dict:
    """Map peer-load common-wall aggregates into B4 metadata (no proxy).

    ``peer_group_agg_output_tps`` is the sum of
    ``summary.target_contributions[].output_tps_common_wall`` for the peer
    group on the common wall (never a mean of single-request rates). Missing
    peer data leaves the field ``None`` with an explicit reason in ``missing``.
    """
    run = results.get("run") if isinstance(results.get("run"), dict) else {}
    summary = (results.get("summary")
               if isinstance(results.get("summary"), dict) else {})
    raw_group = run.get("peer_group")
    peer_group_id = (raw_group.strip()
                     if isinstance(raw_group, str) and raw_group.strip()
                     else None)
    missing: list[dict] = []
    if peer_group_id is None:
        missing.append({"field": "peer_group_id",
                        "reason": "run.peer_group fehlt oder ist leer"})
    contribs = summary.get("target_contributions")
    common_wall = _num(summary.get("common_wall_ms"))
    agg: float | None = None
    source = "peer_load.summary.target_contributions[].output_tps_common_wall"
    if not isinstance(contribs, list) or not contribs:
        reason = ("kein peer_load-summary.target_contributions vorhanden "
                  "(kein Proxy aus Einzelwerten)")
        missing.append({"field": "peer_group_agg_output_tps",
                        "reason": reason})
    else:
        vals: list[float] = []
        bad: list[str] = []
        for contrib in contribs:
            if not isinstance(contrib, dict):
                bad.append("nicht-Objekt")
                continue
            v = _num(contrib.get("output_tps_common_wall"))
            if v is None:
                bad.append(str(contrib.get("id") or "unbekannt"))
            else:
                vals.append(v)
        if bad:
            missing.append({
                "field": "peer_group_agg_output_tps",
                "reason": ("target_contributions[].output_tps_common_wall "
                           "fehlt/ungueltig fuer: " + ", ".join(bad)),
            })
        elif not vals:
            missing.append({
                "field": "peer_group_agg_output_tps",
                "reason": ("keine numerischen output_tps_common_wall-Werte "
                           "in target_contributions"),
            })
        else:
            agg = sum(vals)
    if common_wall is None:
        missing.append({
            "field": "peer_group_common_wall_ms",
            "reason": "summary.common_wall_ms fehlt oder ist keine Zahl"})
    return {
        "peer_group_id": peer_group_id,
        "peer_group_agg_output_tps": agg,
        "peer_group_common_wall_ms": common_wall,
        "source": source,
        "definition": ("Summe output_tps_common_wall der "
                       "target_contributions je Peer-Gruppe auf gemeinsamer "
                       "Wall-Clock; kein Mittel aus Einzel-Request-Raten"),
        "missing": missing,
    }


def _tele_value(entry: dict, *keys: str) -> Any:
    for key in keys:
        val = entry.get(key)
        if val is not None and val != "" and val != MISSING:
            return val
    return None


def _tele_time_ns(entry: dict) -> int | None:
    val = _num(_tele_value(entry, "t_ns", "timestamp_ns", "started_ns"))
    return int(val) if val is not None else None


def _trajectory_measurement_list(results: dict) -> tuple[list[dict], list[dict]]:
    """Return (root measurements, session measurements) without mutating input."""
    root = [m for m in (results.get("measurements") or [])
            if isinstance(m, dict)]
    sessions = [s for s in (results.get("sessions") or []) if isinstance(s, dict)]
    nested = [m for s in sessions for m in (s.get("measurements") or [])
              if isinstance(m, dict)]
    return root, nested


def _telemetry_series(results: dict, tele: dict | None,
                      meas_teles: list[dict]) -> dict:
    """Normalized KV/expert/compaction series; nulls stay null with reason."""
    measurements = (results.get("measurements")
                    if isinstance(results.get("measurements"), list) else [])
    sessions = (results.get("sessions")
                if isinstance(results.get("sessions"), list) else [])
    provider_samples = (tele.get("samples")
                        if isinstance(tele, dict) and isinstance(tele.get("samples"), list)
                        else [])
    kv: list[dict] = []
    expert: list[dict] = []
    for source, entry in (("provider", s) for s in provider_samples
                           if isinstance(s, dict)):
        used = _num(_tele_value(entry, "kv_used_tokens", "kv_used", "used",
                                "used_tokens", "value"))
        cap = _num(_tele_value(entry, "kv_capacity_tokens", "kv_capacity",
                               "capacity", "capacity_tokens"))
        free = _num(_tele_value(entry, "kv_free_tokens", "kv_free", "free"))
        row = {"source": source, "t_ns": _tele_time_ns(entry),
               "status": entry.get("status") or ("ok" if used is not None else "unknown"),
               "kv_used_tokens": used, "kv_capacity_tokens": cap,
               "kv_free_tokens": free, "ratio": _num(entry.get("ratio")),
               "reason": entry.get("reason")}
        kv.append(row)
        exp = {k: v for k, v in (
            ("expert_resident_bytes", _tele_value(entry, "expert_resident_bytes",
                                                  "expert_resident")),
            ("expert_demand_hit_rate", _tele_value(entry, "expert_demand_hit_rate",
                                                    "demand_hit_rate")))
            if v is not None}
        if exp:
            expert.append({"source": source, "t_ns": row["t_ns"], **exp})
    for idx, m in enumerate(measurements):
        if not isinstance(m, dict):
            continue
        entry = m.get("telemetry") if isinstance(m.get("telemetry"), dict) else {}
        raw = entry.get("raw") if isinstance(entry.get("raw"), dict) else {}
        used = _num(_tele_value(entry, "kv_used", "kv_used_tokens", "value"))
        cap = _num(_tele_value(entry, "kv_capacity", "kv_capacity_tokens"))
        free = _num(_tele_value(entry, "kv_free", "kv_free_tokens"))
        row = {"source": f"measurement[{idx}]", "t_ns": _tele_time_ns(entry),
               "start_monotonic_ms": _num(m.get("start_monotonic_ms")),
               "agent_id": m.get("agent_id"), "turn": m.get("turn"),
               "status": entry.get("status") or "unknown",
               "kv_used_tokens": used, "kv_capacity_tokens": cap,
               "kv_free_tokens": free, "ratio": _num(entry.get("ratio")),
               "reason": entry.get("reason") or raw.get("reason")}
        kv.append(row)
        exp = {k: v for k, v in (
            ("expert_resident_bytes", _tele_value(entry, "expert_resident_bytes",
                                                  "expert_resident")),
            ("expert_demand_hit_rate", _tele_value(entry, "expert_demand_hit_rate",
                                                    "demand_hit_rate")))
            if v is not None}
        if exp:
            expert.append({"source": f"measurement[{idx}]", "t_ns": row["t_ns"],
                           "agent_id": row["agent_id"], **exp})
    compaction: list[dict] = []
    for sess in sessions:
        for entry in sess.get("compactions") or []:
            if not isinstance(entry, dict):
                continue
            compaction.append({
                "source": "sessions[].compactions[]",
                "agent_id": sess.get("agent_id") or entry.get("agent_id"),
                "t_ns": None, "event_seq": _num(entry.get("event_seq")),
                "turn": entry.get("turn"),
                "status": entry.get("status") or "unknown",
                "pre_tokens": entry.get("pre_tokens"),
                "post_tokens": entry.get("post_tokens"),
                "post_tokens_reason": entry.get("post_tokens_reason"),
                "summary_input_tokens": entry.get("summary_input_tokens"),
                "summary_output_tokens": entry.get("summary_output_tokens"),
                "compaction_wall_ms": _num(entry.get("compaction_wall_ms")),
                "compaction_critical_path_share": _num(
                    entry.get("compaction_critical_path_share")),
                "compaction_critical_path_share_reason": (
                    entry.get("compaction_critical_path_share_reason")),
                "prefix_cache_hit_rate_pre": _num(
                    entry.get("prefix_cache_hit_rate_pre")),
                "prefix_cache_hit_rate_pre_reason": (
                    entry.get("prefix_cache_hit_rate_pre_reason")),
                "prefix_cache_hit_rate_post": _num(
                    entry.get("prefix_cache_hit_rate_post")),
                "prefix_cache_hit_rate_post_reason": (
                    entry.get("prefix_cache_hit_rate_post_reason")),
                "prefix_cache_hit_rate_drop": _num(
                    entry.get("prefix_cache_hit_rate_drop")),
                "prefix_cache_hit_rate_drop_reason": (
                    entry.get("prefix_cache_hit_rate_drop_reason")),
                "prefix_cache_counters_pre": (
                    entry.get("prefix_cache_counters_pre")),
                "prefix_cache_counters_post": (
                    entry.get("prefix_cache_counters_post")),
                "prefix_cache_pre_source": entry.get("prefix_cache_pre_source"),
                "prefix_cache_post_source": entry.get("prefix_cache_post_source"),
                "prefix_cache_pre_basis": entry.get("prefix_cache_pre_basis"),
                "prefix_cache_post_basis": entry.get("prefix_cache_post_basis"),
                "reason": entry.get("reason"),
            })
    for e in (results.get("events") or []):
        if not isinstance(e, dict) or not str(e.get("event") or "").startswith("compaction_"):
            continue
        compaction.append({
            "source": "events[]", "agent_id": e.get("agent_id"),
            "t_ns": _num(e.get("t_ns")), "event_seq": _num(e.get("seq")),
            "turn": e.get("turn"),
            "status": ("succeeded" if e.get("event") == "compaction_succeeded"
                       else "failed" if e.get("event") == "compaction_failed"
                       else "started"),
            "pre_tokens": e.get("pre_tokens"), "post_tokens": e.get("post_tokens"),
            "post_tokens_reason": e.get("post_tokens_reason"),
            "summary_input_tokens": None, "summary_output_tokens": None,
            "reason": e.get("reason"),
        })
    for idx, m in enumerate(measurements):
        if isinstance(m, dict) and m.get("kind") == "compaction":
            compaction.append({
                "source": f"measurements[{idx}]",
                "agent_id": m.get("agent_id"),
                "t_ns": _num(m.get("start_monotonic_ms")),
                "turn": m.get("turn"), "status": m.get("status"),
                "pre_tokens": m.get("target_context_tokens"),
                "post_tokens": None,
                "post_tokens_reason": "measured by the next productive turn",
                "summary_input_tokens": m.get("prompt_tokens"),
                "summary_output_tokens": m.get("completion_tokens"),
                "reason": m.get("empty_response_reason") or m.get("terminal_status"),
            })
    return {"kv": kv, "expert": expert, "compaction": compaction}


def _telemetry_model(results: dict) -> dict:
    """Normalized telemetry view consumed by report renderers (one model)."""
    results = results if isinstance(results, dict) else {}
    tele = results.get("telemetry") if isinstance(results.get("telemetry"), dict) else None
    samples = []
    if isinstance(tele, dict) and isinstance(tele.get("samples"), list):
        samples = [s for s in tele.get("samples") if isinstance(s, dict)]
    meas_teles = []
    for m in results.get("measurements") or []:
        if isinstance(m, dict) and isinstance(m.get("telemetry"), dict):
            meas_teles.append(m["telemetry"])
    latest_sample = samples[-1] if samples else None
    latest_meas = meas_teles[-1] if meas_teles else None
    # One consistent snapshot: prefer the newest provider sample when it
    # carries additive SOTA/engine fields (or merge missing fresh fields into
    # measurement telemetry). Never mix stale values as fresh; keep
    # availability/status reasons from the freshest snapshot.
    if isinstance(latest_sample, dict) and isinstance(latest_meas, dict):
        additive_keys = (
            "engine", "engine_metric_map", "requests_running", "requests_queued",
            "requests_swapped", "kv_cache_usage_ratio", "prefix_cache_hit_rate",
            "gpu_framebuffer_used_bytes", "gpu_framebuffer_free_bytes",
            "gpu_framebuffer_reserved_bytes", "gpu_power_w", "gpu_energy_mj_total",
            "gpu_util_pct", "gpu_temp_c")
        sample_has_additive = any(latest_sample.get(k) is not None for k in additive_keys)
        meas_has_additive = any(latest_meas.get(k) is not None for k in additive_keys)
        if sample_has_additive and not meas_has_additive:
            snapshot = dict(latest_meas)
            for k, v in latest_sample.items():
                if k not in snapshot or snapshot.get(k) is None:
                    snapshot[k] = v
            snapshot.setdefault("source", latest_sample.get("source") or "telemetry snapshot")
        elif sample_has_additive and meas_has_additive:
            snapshot = latest_sample
        else:
            snapshot = latest_meas
    else:
        snapshot = latest_meas if latest_meas is not None else latest_sample

    def g(key, *fallbacks):
        if isinstance(snapshot, dict):
            for name in (key,) + tuple(fallbacks):
                v = snapshot.get(name)
                if v is not None:
                    return v
        if isinstance(tele, dict):
            v = tele.get(key)
            if v is not None:
                return v
        return None

    # events from provider doc or measurements
    events = []
    if isinstance(tele, dict) and isinstance(tele.get("events"), list):
        events = [dict(e) for e in tele.get("events") if isinstance(e, dict)]
    if not events:
        for mt in meas_teles:
            if isinstance(mt.get("events"), list):
                events.extend(dict(e) for e in mt["events"] if isinstance(e, dict))
    # dedup by event_id
    seen = set()
    uniq = []
    for ev in events:
        eid = ev.get("event_id")
        key = eid if eid is not None else id(ev)
        if key in seen:
            continue
        seen.add(key)
        uniq.append(ev)
    events = uniq

    demand_hit = g("expert_demand_hit_rate", "demand_hit_rate")
    demand_reason = g("expert_demand_reason")
    if demand_hit is None and demand_reason is None \
            and isinstance(snapshot, dict):
        demand_reason = (snapshot.get("expert_demand_reason")
                         or snapshot.get("reason"))
    # residency volume string
    res_bytes = []
    for key in ("expert_resident_gpu_bytes", "expert_resident_peer_bytes",
                "expert_resident_ram_bytes", "expert_resident_ssd_bytes"):
        v = g(key)
        if v is not None:
            res_bytes.append(f"{key}={v}")
    residency_volume_str = ", ".join(res_bytes) if res_bytes else None

    run_events = [dict(e) for e in (results.get("events") or [])
                  if isinstance(e, dict)]
    series = _telemetry_series(results, tele, meas_teles)
    missing = ([dict(m) for m in snapshot.get("missing")
                if isinstance(m, dict)]
               if isinstance(snapshot, dict)
               and isinstance(snapshot.get("missing"), list) else [])
    return {
        "document": tele,
        "samples": samples,
        "latest_sample": latest_sample,
        "measurement_telemetry": meas_teles,
        "latest_measurement": latest_meas,
        "missing": missing,
        "events_reason": g("events_reason"),
        "events": events,
        "run_events": run_events,
        "series": series,
        "kv_used_tokens": g("kv_used_tokens", "kv_used"),
        "kv_capacity_tokens": g("kv_capacity_tokens", "kv_capacity"),
        "kv_free_tokens": g("kv_free_tokens", "kv_free"),
        "kv_free_derived": g("kv_free_derived"),
        "kv_free_reason": g("kv_free_reason"),
        "ratio": g("ratio"),
        "expert_demand_hit_rate": demand_hit,
        "expert_demand_reason": demand_reason,
        "expert_lookups_total": g("expert_lookups_total", "expert_lookups"),
        "expert_lookups_delta": g("expert_lookups_delta"),
        "expert_eligible_lookups_delta": g("expert_eligible_lookups_delta"),
        "expert_demand_n_known": g("expert_demand_n_known"),
        "expert_demand_n_unknown": g("expert_demand_n_unknown"),
        "expert_demand_n_eligible": g("expert_demand_n_eligible"),
        "expert_resident_gpu_bytes": g("expert_resident_gpu_bytes"),
        "expert_resident_peer_bytes": g("expert_resident_peer_bytes"),
        "expert_resident_ram_bytes": g("expert_resident_ram_bytes"),
        "expert_resident_ssd_bytes": g("expert_resident_ssd_bytes"),
        "ple_logical_bytes": g("ple_logical_bytes"),
        "ple_allocated_bytes": g("ple_allocated_bytes"),
        "ple_mapped_bytes": g("ple_mapped_bytes"),
        "ple_resident_unique_bytes": g("ple_resident_unique_bytes"),
        "ple_ssd_only_bytes": g("ple_ssd_only_bytes"),
        "residency_volume_str": residency_volume_str,
        "kv_taxonomy": {
            "kv_allocated_tokens": g("kv_allocated_tokens"),
            "kv_reserved_tokens": g("kv_reserved_tokens"),
            "kv_used_tokens": g("kv_used_tokens", "kv_used"),
            "kv_capacity_tokens": g("kv_capacity_tokens", "kv_capacity"),
            "kv_free_tokens": g("kv_free_tokens", "kv_free"),
            "kv_free_derived": g("kv_free_derived"),
            "kv_free_reason": g("kv_free_reason"),
            "kv_active_tokens": g("kv_active_tokens"),
            "kv_retained_tokens": g("kv_retained_tokens"),
            "kv_pinned_tokens": g("kv_pinned_tokens"),
            "kv_reclaimable_tokens": g("kv_reclaimable_tokens"),
            "kv_active_blocks": g("kv_active_blocks"),
            "kv_retained_blocks": g("kv_retained_blocks"),
            "kv_pinned_blocks": g("kv_pinned_blocks"),
            "kv_reclaimable_blocks": g("kv_reclaimable_blocks"),
        },
    }


def _sota_missing(snapshot: dict | None, key: str,
                  fallback: str = "not recorded") -> str | None:
    if not isinstance(snapshot, dict):
        return fallback
    value = snapshot.get(f"{key}_reason")
    if value not in (None, ""):
        return str(value)
    for entry in snapshot.get("missing") or []:
        if isinstance(entry, dict) and entry.get("field") == key:
            reason = entry.get("reason")
            if reason not in (None, ""):
                return str(reason)
    return snapshot.get("reason") if key in (
        "engine", "engine_metric_map", "requests_running", "requests_queued",
        "requests_swapped", "kv_cache_usage_ratio", "prefix_cache_hit_rate",
        "gpu_framebuffer_used_bytes", "gpu_framebuffer_free_bytes",
        "gpu_framebuffer_reserved_bytes", "gpu_power_w",
        "gpu_energy_mj_total", "gpu_util_pct", "gpu_temp_c") else fallback


def _sota_telemetry_model(telemetry: dict) -> dict:
    """One non-mixed engine snapshot; absent fields remain null+reason."""
    snapshot = (telemetry.get("latest_measurement")
                if isinstance(telemetry.get("latest_measurement"), dict)
                else telemetry.get("latest_sample"))
    if not isinstance(snapshot, dict):
        return {"available": False, "reason": "no engine telemetry snapshot",
                "source": None, "engine": None, "engine_metric_map": None,
                "field_sources": {}, "metric_types": {}, "fields": {}}
    keys = (
        "requests_running", "requests_queued", "requests_swapped",
        "kv_cache_usage_ratio", "prefix_cache_queries_total",
        "prefix_cache_hits_total", "prefix_cache_hit_rate",
        "kv_block_evictions_total", "kv_block_reuses_total",
        "kv_block_lifetime_mean_s", "kv_block_idle_mean_s",
        "kv_block_reuse_gap_mean_s", "gpu_framebuffer_used_bytes",
        "gpu_framebuffer_free_bytes", "gpu_framebuffer_reserved_bytes",
        "gpu_power_w", "gpu_energy_mj_total", "gpu_util_pct", "gpu_temp_c")
    fields = {}
    for key in keys:
        value = _num(snapshot.get(key))
        fields[key] = {
            "value": value,
            "reason": None if value is not None else
                      _sota_missing(snapshot, key),
            "source": ((snapshot.get("field_sources") or {}).get(key)
                       if isinstance(snapshot.get("field_sources"), dict)
                       else None),
            "type": ((snapshot.get("metric_types") or {}).get(
                (snapshot.get("field_sources") or {}).get(key, key))
                     if isinstance(snapshot.get("field_sources"), dict)
                     and isinstance(snapshot.get("metric_types"), dict)
                     else None),
        }
    return {
        "available": True,
        "reason": snapshot.get("reason"),
        "source": snapshot.get("source") or "telemetry snapshot",
        "engine": snapshot.get("engine"),
        "engine_metric_map": snapshot.get("engine_metric_map"),
        "field_sources": dict(snapshot.get("field_sources") or {}),
        "metric_types": dict(snapshot.get("metric_types") or {}),
        "fields": fields,
        "t_ns": _tele_time_ns(snapshot),
        "clock_id": snapshot.get("clock_id"),
    }


def _sota_model(results: dict, fair: dict | None,
                telemetry: dict) -> dict:
    """Compact normalized P0-1/P0-3/P0-4/P0-6/P1-9 report view."""
    results = results if isinstance(results, dict) else {}
    fair = fair if isinstance(fair, dict) else {}
    root, nested = _trajectory_measurement_list(results)
    measurements = root if root else nested
    declared = sum(1 for m in measurements
                   if isinstance(m.get("declared_task_key"), str)
                   and m["declared_task_key"].strip())
    outcomes = {"passed": 0, "failed": 0, "unknown": 0, "missing": 0}
    outcome_reasons: list[str] = []
    facts = {"probed": 0, "passed": 0, "failed": 0, "unknown": 0,
             "with_probes": 0}
    for m in measurements:
        outcome = m.get("outcome_check")
        if not isinstance(outcome, dict):
            outcomes["missing"] += 1
        else:
            status = outcome.get("status")
            if status in ("passed", "failed", "unknown"):
                outcomes[status] += 1
            else:
                outcomes["unknown"] += 1
            if outcome.get("reason"):
                outcome_reasons.append(str(outcome["reason"]))
        retained = m.get("retained_facts")
        if isinstance(retained, dict):
            facts["with_probes"] += 1
            for key in ("probed", "passed", "failed", "unknown"):
                facts[key] += int(retained.get(key) or 0)
    engine = _sota_telemetry_model(telemetry)
    compactions = [row for row in (telemetry.get("series") or {}).get(
        "compaction", []) if isinstance(row, dict)]
    pc_raw = results.get("power_counter")
    pc = pc_raw if isinstance(pc_raw, dict) else {}
    pc_series = pc.get("series") if isinstance(pc.get("series"), dict) else {}
    pc_energy = pc.get("energy") if isinstance(pc.get("energy"), dict) else {}
    pc_total = (pc_energy.get("total")
                if isinstance(pc_energy.get("total"), dict) else {})
    pc_checks = (pc.get("crosscheck_vs_trapezoid")
                 if isinstance(pc.get("crosscheck_vs_trapezoid"), dict) else {})
    pc_check_total = (pc_checks.get("total")
                      if isinstance(pc_checks.get("total"), dict) else {})
    return {
        "outcome": {
            "pass_pow_k": _num(fair.get("pass_pow_k")),
            "pass_pow_k_reason": fair.get("pass_pow_k_reason"),
            "pass_pow_k_k": fair.get("pass_pow_k_k"),
            "pass_pow_k_basis": fair.get("pass_pow_k_basis"),
            "pass_pow_k_groups": fair.get("pass_pow_k_groups"),
            "pass_pow_k_all_passed": fair.get("pass_pow_k_all_passed"),
            "pass_pow_k_unknown_groups": fair.get("pass_pow_k_unknown_groups"),
            "pass_pow_k_by_k": fair.get("pass_pow_k_by_k") or {},
            "measurements": len(measurements),
            "declared_task_keys": declared,
            "outcome_checks": outcomes,
            "outcome_reasons": sorted(set(outcome_reasons)),
            "fact_probes": facts,
        },
        "engine_telemetry": engine,
        "compaction": {
            "rows": compactions,
            "total": fair.get("prefix_cache_compactions_total"),
            "hit_rate_pre": _num(fair.get("prefix_cache_hit_rate_pre")),
            "hit_rate_pre_reason": fair.get("prefix_cache_hit_rate_pre_reason"),
            "hit_rate_post": _num(fair.get("prefix_cache_hit_rate_post")),
            "hit_rate_post_reason": fair.get("prefix_cache_hit_rate_post_reason"),
            "hit_rate_drop": _num(fair.get("prefix_cache_hit_rate_drop")),
            "hit_rate_drop_reason": fair.get("prefix_cache_hit_rate_drop_reason"),
            "hit_rate_drop_max": _num(
                fair.get("prefix_cache_hit_rate_drop_max")),
            "critical_path_share": _num(
                fair.get("compaction_critical_path_share")),
            "critical_path_share_reason": fair.get(
                "compaction_critical_path_share_reason"),
            "critical_path_basis": fair.get(
                "compaction_critical_path_share_basis"),
        },
        "slo": {
            "declared": fair.get("slo_declared"),
            "thresholds": fair.get("slo_thresholds"),
            "goodput_per_s": _num(fair.get("slo_goodput_per_s")),
            "goodput_reason": fair.get("slo_goodput_per_s_reason"),
            "attainment_pct": _num(fair.get("slo_attainment_pct")),
            "attainment_reason": fair.get("slo_attainment_pct_reason"),
            "qualified_turns": fair.get("slo_qualified_turns"),
            "evaluated_turns": fair.get("slo_evaluated_turns"),
            "error_turns": fair.get("slo_error_turns"),
            "miss_turns": fair.get("slo_miss_turns"),
            "missing_metric_turns": fair.get("slo_missing_metric_turns"),
            "by_metric": fair.get("slo_by_metric") or {},
            "basis": fair.get("slo_basis"),
            "reason": fair.get("slo_reason"),
            "separate_from": "useful_completions_per_s",
        },
        "energy": {
            "gross_energy_j": _num(fair.get("gross_energy_j")),
            "gross_energy_reason": fair.get("gross_energy_j_reason"),
            "energy_per_output_token_j": _num(
                fair.get("energy_per_output_token_j")),
            "energy_per_output_token_reason": fair.get(
                "energy_per_output_token_j_reason"),
            "isl_median": _num(fair.get("isl_tokens_median")),
            "isl_median_reason": fair.get("isl_tokens_median_reason"),
            "osl_median": _num(fair.get("osl_tokens_median")),
            "osl_median_reason": fair.get("osl_tokens_median_reason"),
            "isl_distribution": fair.get("isl_tokens_distribution") or {},
            "osl_distribution": fair.get("osl_tokens_distribution") or {},
            "boundary": fair.get("energy_boundary"),
            "non_gpu_energy": fair.get("non_gpu_energy"),
            "non_gpu_caveat": fair.get("energy_non_gpu_caveat"),
            "denominator": fair.get("energy_denominator") or {},
        },
        "power_counter": {
            "present": bool(pc_raw),
            "available": pc_series.get("available"),
            "reason": (pc_series.get("reason") or pc_total.get("reason")),
            "n": pc_series.get("n"),
            "gpu_uuids": pc_series.get("gpu_uuids") or [],
            "reset_detected": pc_series.get("reset_detected"),
            "invalid_counter_gap_count": pc_series.get(
                "invalid_counter_gap_count"),
            "energy_j": _num(pc_total.get("energy_j")),
            "method": pc_total.get("method"),
            "coverage_fraction": _num(pc_total.get("coverage_fraction")),
            "check_comparable": pc_check_total.get("comparable"),
            "check_counter_energy_j": _num(
                pc_check_total.get("counter_energy_j")),
            "check_trapezoid_energy_j": _num(
                pc_check_total.get("trapezoid_energy_j")),
            "check_relative_diff_pct": _num(
                pc_check_total.get("relative_diff_pct")),
            "check_absolute_diff_j": _num(
                pc_check_total.get("absolute_diff_j")),
            "check_reason": pc_check_total.get("reason"),
            "separate_from": "power_energy (1-Hz trapezoid)",
        },
    }


def _stat_summary(values: list[Any]) -> dict:
    """Small honest E2E/FT2T summary (p50/p95 nearest-rank, n, reason)."""
    nums = sorted(float(v) for v in values if _num(v) is not None)
    if not nums:
        return {"n": 0, "p50_ms": None, "p95_ms": None,
                "reason": "no numeric samples"}
    p50 = statistics.median(nums)
    idx = max(0, min(len(nums) - 1, int(math.ceil(0.95 * len(nums))) - 1))
    return {"n": len(nums), "p50_ms": p50, "p95_ms": nums[idx],
            "p95_basis": "nearest_rank", "reason": None}


def _latency_model(results: dict) -> dict:
    """E2E (wall_ms) and FT2T (first-token-to-last-token = decode_wall_ms)."""
    results = results if isinstance(results, dict) else {}
    single: dict[str, dict] = {}
    for cat, recs in (results.get("single_stream") or {}).items():
        if not isinstance(recs, list):
            continue
        ok = [r for r in recs if isinstance(r, dict) and r.get("ok")]
        e2e = _stat_summary([r.get("wall_ms") for r in ok])
        ft2t = _stat_summary([r.get("decode_wall_ms") for r in ok])
        single[str(cat)] = {
            "n": len(ok), "e2e": e2e, "ft2t": ft2t,
            "reason": (None if e2e["n"] or ft2t["n"] else
                       "wall_ms/decode_wall_ms not recorded in single_stream")}
    conc: dict[str, dict] = {}
    for row in results.get("concurrency") or []:
        if not isinstance(row, dict) or row.get("level") is None:
            continue
        raw_e2e = row.get("wall_ms")
        raw_ft2t = row.get("decode_wall_ms")
        e2e = _stat_summary(raw_e2e if isinstance(raw_e2e, list) else [])
        ft2t = _stat_summary(raw_ft2t if isinstance(raw_ft2t, list) else [])
        reason = None
        if not e2e["n"] or not ft2t["n"]:
            reason = ("per-request wall_ms/decode_wall_ms not recorded in "
                      "this concurrency row (older result format)")
        conc[str(row["level"])] = {
            "ok": row.get("ok"), "requests": row.get("requests"),
            "e2e": e2e, "ft2t": ft2t, "reason": reason}
    traj: dict[str, dict] = {}
    meas = results.get("measurements")
    if isinstance(meas, list) and meas:
        valid = [m for m in meas if isinstance(m, dict)
                 and m.get("status") == "ok"
                 and not m.get("excluded_from_aggregates")
                 and m.get("kind") != "compaction"]
        by_cat: dict[str, list[dict]] = {}
        for m in valid:
            cat = m.get("category")
            by_cat.setdefault(str(cat) if cat else "unknown", []).append(m)

        def traj_entry(items: list[dict]) -> dict:
            if not items:
                return {"n": 0, "e2e": _stat_summary([]),
                        "ft2t": _stat_summary([]),
                        "reason": "no non-compaction trajectory measurements"}
            e2e = _stat_summary([m.get("wall_ms") for m in items])
            ft2t = _stat_summary([m.get("decode_wall_ms") for m in items])
            return {
                "n": len(items), "e2e": e2e, "ft2t": ft2t,
                "reason": (None if e2e["n"] or ft2t["n"] else
                           "wall_ms/decode_wall_ms not recorded in "
                           "trajectory measurements"),
            }

        if valid:
            traj["all"] = traj_entry(valid)
        for cat in sorted(by_cat):
            traj[cat] = traj_entry(by_cat[cat])
    return {
        "definitions": {
            "e2e": "wall_ms: client request start to stream end",
            "ft2t": "decode_wall_ms: first token to last token delivery",
        },
        "single_stream": single,
        "concurrency": conc,
        "trajectory": traj,
    }


def _pc_stat_blocks(system: dict, key: str) -> list[dict]:
    """All measured stat blocks for one system-sampler field."""
    blocks: list[dict] = []
    per_phase = system.get("per_phase") if isinstance(
        system.get("per_phase"), dict) else {}
    for agg in per_phase.values():
        if isinstance(agg, dict) and isinstance(agg.get(key), dict):
            blocks.append(agg[key])
    if not blocks:
        entry = (system.get("fields") or {}).get(key)
        if isinstance(entry, dict):
            blocks.append(entry)
    return blocks


def _client_pc_model(results: dict) -> dict:
    """Client PC info (CPU/GPU/power limit/load/swap) from machine+system."""
    results = results if isinstance(results, dict) else {}
    mach = results.get("machine") if isinstance(results.get("machine"), dict) else {}
    local = mach.get("machine") if isinstance(mach.get("machine"), dict) else {}
    cpu = local.get("cpu") if isinstance(local.get("cpu"), dict) else {}
    gpu_local = ((local.get("gpu") or {}).get("gpus")
                 if isinstance(local.get("gpu"), dict) else None) or []
    system = results.get("system") if isinstance(results.get("system"), dict) else {}
    sys_gpus = system.get("gpus") if isinstance(system.get("gpus"), dict) else {}

    def block_mean(key: str) -> list[float]:
        vals = []
        for b in _pc_stat_blocks(system, key):
            if _num(b.get("mean")) is not None:
                vals.append(float(b["mean"]))
        return vals

    load = block_mean("load1")
    cpu_pct = block_mean("cpu_pct")
    swap = block_mean("swap_used_gib")
    ram_free = block_mean("mem_free_gib")
    swap_blocks = _pc_stat_blocks(system, "swap_used_gib")
    sw_min = [float(b["min"]) for b in swap_blocks
              if _num(b.get("min")) is not None]
    sw_max = [float(b["max"]) for b in swap_blocks
              if _num(b.get("max")) is not None]
    swap_min = min(sw_min) if sw_min else None
    swap_max = max(sw_max) if sw_max else None
    swap_delta = (swap_max - swap_min
                  if swap_min is not None and swap_max is not None else None)

    sys_gpu_list = [g for g in sys_gpus.values() if isinstance(g, dict)]
    local_gpus = []
    seen = set()
    for g in gpu_local:
        if not isinstance(g, dict):
            continue
        name = g.get("name")
        pl = None
        power_w = None
        for sys_g in sys_gpu_list:
            if sys_g.get("name") == name:
                entry = sys_g.get("power_limit_w") or {}
                if isinstance(entry, dict):
                    pl = _num(entry.get("mean"))
                pentry = sys_g.get("power_w") or {}
                if isinstance(pentry, dict):
                    power_w = _num(pentry.get("mean"))
                break
        seen.add(name)
        local_gpus.append({"name": name, "power_limit_w": pl,
                           "power_w_mean": power_w})
    # Trajectory documents may have no machine block yet the system sampler
    # still observed the local GPU; show that measured name without inventing
    # a power limit.
    for sys_g in sys_gpu_list:
        name = sys_g.get("name")
        if not name or name in seen:
            continue
        entry = sys_g.get("power_limit_w") or {}
        pl = _num(entry.get("mean")) if isinstance(entry, dict) else None
        pentry = sys_g.get("power_w") or {}
        power_w = _num(pentry.get("mean")) if isinstance(pentry, dict) else None
        seen.add(name)
        local_gpus.append({"name": name, "power_limit_w": pl,
                           "power_w_mean": power_w})
    return {
        "source": "client_local",
        "host": local.get("host") or MISSING,
        "cpu_model": cpu.get("model") or MISSING,
        "cpu_logical": cpu.get("logical_cpus"),
        "cpu_load_mean_1m": (sum(load) / len(load)) if load else None,
        "cpu_load_reason": (None if load else
                            "system sampler disabled or loadavg unavailable"),
        "cpu_pct_mean": (sum(cpu_pct) / len(cpu_pct)) if cpu_pct else None,
        "swap_used_gib_mean": (sum(swap) / len(swap)) if swap else None,
        "swap_used_gib_min": swap_min,
        "swap_used_gib_max": swap_max,
        "swap_used_gib_delta": swap_delta,
        "swap_reason": (None if swap else
                        "system sampler disabled or swap info unavailable"),
        "mem_free_gib_mean": (sum(ram_free) / len(ram_free)) if ram_free else None,
        "gpus": local_gpus,
        "gpu_power_limit_reason": (
            None if any(g.get("power_limit_w") is not None for g in local_gpus)
            else "power_limit_w unavailable from client system sampler"),
        "system_enabled": bool(system.get("enabled")),
    }


def _server_pc_model(results: dict) -> dict:
    """Server/guest PC info reported by server-adapter/1 metadata."""
    results = results if isinstance(results, dict) else {}
    ra = results.get("server_adapter") if isinstance(
        results.get("server_adapter"), dict) else {}
    if not ra:
        return {"available": False, "reason": "no server_adapter metadata",
                "host": MISSING, "cpu_model": MISSING, "cpu_logical": None,
                "loadavg": {}, "gpus": [], "ram_total_gib": None}

    def as_list(v):
        return v if isinstance(v, list) else []

    names = [ra.get("gpu0"), ra.get("gpu1")]
    names = [n for n in names if isinstance(n, str) and n.strip()]
    if not names and isinstance(ra.get("gpu_devices"), list):
        for dev in ra["gpu_devices"]:
            if isinstance(dev, dict) and isinstance(dev.get("name"), str):
                names.append(dev["name"])
    pls = as_list(ra.get("gpu_power_limit_w"))
    draws = as_list(ra.get("gpu_power_draw_w"))
    used = as_list(ra.get("gpu_vram_used_mib"))
    total = as_list(ra.get("gpu_vram_total_mib"))
    gpus = []
    for idx, name in enumerate(names):
        gpus.append({
            "name": name,
            "power_limit_w": _num(pls[idx]) if idx < len(pls) else None,
            "power_draw_w": _num(draws[idx]) if idx < len(draws) else None,
            "vram_used_mib": _num(used[idx]) if idx < len(used) else None,
            "vram_total_mib": _num(total[idx]) if idx < len(total) else None,
        })
    cpu = ra.get("cpu") if isinstance(ra.get("cpu"), dict) else {}
    loadavg = cpu.get("loadavg") if isinstance(cpu.get("loadavg"), dict) else {}
    return {
        "available": True,
        "host": _clean(ra.get("host")),
        "cpu_model": _clean(ra.get("cpu_model") or cpu.get("model")),
        "cpu_logical": cpu.get("logical_cpus"),
        "loadavg": {k: _num(v) for k, v in loadavg.items()},
        "cpu_load": _clean(ra.get("cpu_load")),
        "gpus": gpus,
        "ram_total_gib": _num(ra.get("ram_total_gib")),
        "power_limit": _clean(ra.get("power_limit")),
    }


def _engine_params_model(results: dict) -> dict:
    """Important server/engine parameters (pool workers, KV/spec/caps)."""
    results = results if isinstance(results, dict) else {}
    ra = results.get("server_adapter") if isinstance(
        results.get("server_adapter"), dict) else {}
    info = ra.get("engine_info") if isinstance(ra.get("engine_info"), dict) else {}
    flags = ra.get("engine_flags")
    pool_workers = info.get("pool_workers")
    if pool_workers is None and isinstance(flags, str):
        m = re.search(r"--pool-workers[=\s]+(\S+)", flags)
        if m:
            pool_workers = m.group(1)
    def pick(key: str):
        val = ra.get(key)
        if val is None or val == "" or val == MISSING:
            val = info.get(key)
        return MISSING if val in (None, "", MISSING) else val
    out = {
        "pool_workers": (pool_workers if pool_workers is not None else MISSING),
        "pool_workers_reason": (
            None if pool_workers is not None else
            "engine_flags/engine_info expose no --pool-workers"),
        "engine_flags": pick("engine_flags"),
        "kv_cache_caps": pick("kv_cache_caps"),
        "spec_flags": pick("spec_flags"),
        "max_running": pick("max_running"),
        "max_queue": pick("max_queue"),
        "slots_per_gpu": pick("slots_per_gpu"),
        "gpu_mode": pick("gpu_mode"),
        "kv": pick("kv"),
        "ple_io": pick("ple_io"),
        "row_cache": pick("row_cache"),
        "cuda_graphs": pick("cuda_graphs"),
        "spec": pick("spec"),
        "model_max_context": pick("max_context"),
    }
    return out


def build_run_b4(results: dict, provenance: dict | None = None) -> dict:
    """Model shared by HTML and Markdown for the owner-required fields."""
    results = results if isinstance(results, dict) else {}
    prov = provenance if isinstance(provenance, dict) else None
    sv = server_values(results, prov)
    gpus = _gpu_list(sv)
    pm = power_model(results)
    erows = energy_rows(results)

    telemetry = _telemetry_model(results)
    source = ("provenance.json.server" if prov and prov.get("server")
              else "results machine.server/server_adapter")

    gpu_names = []
    for g in gpus:
        name = _clean(g.get("name"))
        if name != MISSING:
            gpu_names.append(name)
    if not gpu_names:
        for key in ("gpu0", "gpu1"):
            if _clean(sv.get(key)) != MISSING:
                gpu_names.append(_clean(sv.get(key)))
    gpu_model = " · ".join(gpu_names) if gpu_names else MISSING

    limits = []
    vrams = []
    for idx, g in enumerate(gpus):
        tag = f"GPU{idx}"
        lim = _num(g.get("power_limit_w"))
        limits.append(f"{tag} {lim:g} W" if lim is not None else f"{tag} {MISSING}")
        used = _num(g.get("vram_used_mib"))
        total = _num(g.get("vram_total_mib"))
        if used is not None and total is not None and total > 0:
            vrams.append(f"{tag} {used:,.0f} / {total:,.0f} MiB "
                         f"({used / total * 100:.1f}%)")
        elif used is not None or total is not None:
            vrams.append(f"{tag} {_fmt_num(used, 0)} / {_fmt_num(total, 0)} MiB")
        else:
            vrams.append(f"{tag} {MISSING}")
    power_limit = " · ".join(limits) if limits else (
        _clean(sv.get("power_limit")) if _clean(sv.get("power_limit")) != MISSING
        else MISSING)
    vram = " · ".join(vrams) if vrams else MISSING

    if pm.get("available"):
        bits = []
        for key, g in pm["gpus"].items():
            label = g.get("gpu_uuid") or key
            bits.append(f"{label}: last {g['last_w']:.1f} W · peak {g['peak_w']:.1f} W")
        watt_value = "; ".join(bits)
        watt_source = "power_series (1-Hz, last/peak per GPU)"
    else:
        meta_draw = []
        for idx, g in enumerate(gpus):
            draw = _num(g.get("power_draw_w"))
            if draw is not None:
                meta_draw.append(f"GPU{idx} {draw:g} W")
        if meta_draw:
            watt_value = ("; ".join(meta_draw) +
                          " (server-meta snapshot; no power_series)")
            watt_source = "server-meta snapshot"
        else:
            reason = pm.get("reason") or "no power log supplied"
            watt_value = f"{MISSING} ({reason})"
            watt_source = "power_series unavailable"

    storage_medium = _clean(sv.get("storage_medium"))
    filesystem = _clean(sv.get("filesystem"))
    if storage_medium == MISSING and filesystem == MISSING:
        ssd_value = MISSING
    else:
        parts = [p for p in (storage_medium, filesystem) if p != MISSING]
        ssd_value = " · ".join(dict.fromkeys(parts))
    size_bits = []
    for key in ("storage_size_bytes", "disk_size_bytes", "ssd_size_bytes",
                "storage_size_gb", "ssd_size_gb"):
        val = _num(sv.get(key))
        if val is not None:
            if key.endswith("_gb"):
                size_bits.append(f"{val:,.0f} GB")
            else:
                size_bits.append(_fmt_bytes(val))
            break
    ssd_value += (" · size " + size_bits[0]) if size_bits else \
        f" · size {MISSING} (not in guest meta)"

    ck_path = _clean(sv.get("pack_path"))
    ck_size = _fmt_bytes(sv.get("pack_size_bytes"))
    quant = _clean(sv.get("quant"))
    ck_sha = _clean(sv.get("pack_sha256"))
    engine_bits = []
    for key in ("binary_path", "binary_version", "build_commit"):
        val = _clean(sv.get(key))
        if val != MISSING:
            engine_bits.append(f"{key}={val}")
    engine_ver = " · ".join(engine_bits) if engine_bits else MISSING
    engine_sha = _clean(sv.get("binary_sha256"))
    patches = _patches(sv, results, prov)

    rows = [
        {"key": "gpu_model", "label": "GPU-Modell", "value": gpu_model},
        {"key": "gpu_power_limit", "label": "GPU-Wattlimit", "value": power_limit},
        {"key": "gpu_vram", "label": "GPU-VRAM belegt / gesamt", "value": vram},
        {"key": "gpu_power_draw", "label": "GPU-Wattverbrauch (letzte Probe / Peak)",
         "value": watt_value, "source": watt_source},
        {"key": "cpu_model", "label": "CPU-Modell", "value": _clean(sv.get("cpu_model"))},
        {"key": "cpu_load", "label": "CPU-Last", "value": _clean(sv.get("cpu_load"))},
        {"key": "ssd", "label": "SSD-Typ / Größe", "value": ssd_value},
        {"key": "ssd_read", "label": "SSD-Leserate",
         "value": (_fmt_num(sv.get("ssd_read_gbps"), 2, " GB/s")
                   if _num(sv.get("ssd_read_gbps")) is not None
                   else f"{MISSING} (not derivable from guest meta)")},
        {"key": "residency_hit_rate", "label": "KV-/Expert-Hit-Rate",
         "value": (_fmt_num(telemetry.get("expert_demand_hit_rate"), 4)
                   if telemetry.get("expert_demand_hit_rate") is not None
                   else f"{MISSING} ({telemetry.get('expert_demand_reason') or 'keine verifizierte Server-Telemetrie; ein Stock-Sample ist keine Demand-Hit-Rate'})")},
        {"key": "residency_volume", "label": "KV-/Expert-Residency-Volumen",
         "value": (telemetry.get("residency_volume_str") or
                   f"{MISSING} (keine Server-KV-/Expert-Volumina im Rohergebnis; kein Client-History-/VRAM-Proxy)")},
        {"key": "checkpoint_path", "label": "Checkpoint-Pfad", "value": ck_path},
        {"key": "checkpoint_size", "label": "Checkpoint-Größe / Quantisierung",
         "value": (f"{ck_size} · quant {quant}" if ck_size != MISSING or
                   quant != MISSING else MISSING)},
        {"key": "checkpoint_sha", "label": "Checkpoint-SHA-256", "value": ck_sha},
        {"key": "engine_version", "label": "Engine-Version / Pfad",
         "value": engine_ver},
        {"key": "engine_sha", "label": "Engine-SHA-256", "value": engine_sha},
        {"key": "tested_patches", "label": "Getestete PR-Patches", "value": patches},
    ]
    for row in rows:
        row["missing"] = (row["value"] == MISSING or
                          str(row["value"]).startswith(MISSING))
    ept, ept_src = total_energy_per_token(erows)
    pref, pref_src = _headline_prefill(results)
    dec, dec_src = _headline_decode(results)
    from .report import budget_limits_line, claim_type, effective_env
    env = effective_env(results, prov)
    claim, claim_reason = claim_type(results, prov)
    budget, budget_reason = budget_limits_line(results)
    cfg = results.get("config") if isinstance(results.get("config"), dict) else {}
    measurement = results.get("measurement") if isinstance(
        results.get("measurement"), dict) else {}
    method_bits = []
    if results.get("schema") == "smart-run/1":
        method_bits.append("smart-run/1 (wachsende Kontexte, Engine-Timings)")
    else:
        method_bits.append("client_http_stream (HTTP-Stream, inkl. Netz/Parse)")
    if measurement.get("tokenization"):
        method_bits.append(f"Tokenisierung: {measurement['tokenization']}")
    if cfg.get("unique_nonce") is True:
        method_bits.append("Prefix-Cache kalt (Nonce je Lauf)")
    limits = []
    synthetic = bool(results.get("synthetic") is True
                     or (prov or {}).get("synthetic") is True)
    if not synthetic and isinstance(results.get("server_adapter"), dict):
        synthetic = bool(is_synthetic_server_meta(results["server_adapter"]))
    if synthetic:
        limits.append("Datenstatus: synthetisch / kein Hardwarelauf (Fixture-Daten)")
    if any(r.get("key") == "ssd_read" and r.get("missing") for r in rows):
        limits.append("SSD-Leserate nicht geliefert (not supplied)")
    missing_owner = [r["label"] for r in rows if r.get("missing")]
    if missing_owner:
        limits.append(f"{len(missing_owner)} Pflichtfelder fehlen: " +
                      ", ".join(missing_owner[:5]) +
                      (" …" if len(missing_owner) > 5 else ""))
    if not pm.get("available"):
        limits.append("keine Leistungsreihe (Wattkurve/Energie ehrlich offen)")
    if ept is None:
        limits.append("kein Energie/Token-Wert (Energie oder Tokenzahl fehlt)")
    if not results.get("system"):
        limits.append("kein Client-System-Sampler im Rohergebnis")
    if results.get("status") == "partial":
        limits.append("Teilbericht: " + str(results.get("partial_reason") or "Grund fehlt"))
    client_pc = _client_pc_model(results)
    server_pc = _server_pc_model(results)
    engine_params = _engine_params_model(results)
    latency = _latency_model(results)
    notes = ((results.get("env") or {}).get("notes") or {})
    run_block = results.get("run") if isinstance(results.get("run"), dict) else {}
    provider = (env.get("provider")
                or (notes.get("provider") if isinstance(notes, dict) else None)
                or run_block.get("provider")
                or results.get("provider"))
    prov_dict = prov if isinstance(prov, dict) else {}
    bb_ver = (results.get("betterbench_version")
              or (((results.get("machine") or {}).get("tools") or {})
                  .get("betterbench") or {}).get("version")
              or prov_dict.get("betterbench_version")
              or MISSING)
    bb_rev = (env.get("revision")
              or (((results.get("machine") or {}).get("tools") or {})
                  .get("betterbench") or {}).get("revision")
              or prov_dict.get("git_commit")
              or MISSING)
    tele_latest = telemetry.get("latest_sample") if isinstance(
        telemetry.get("latest_sample"), dict) else {}
    server_swapped = (tele_latest.get("requests_swapped")
                      if isinstance(tele_latest, dict) else None)
    overview = {
        "model": _clean(env.get("model")),
        "provider": (_clean(provider) if provider not in (None, "")
                     else MISSING),
        "provider_reason": (
            None if provider not in (None, "") else
            "provider not supplied (--provider or --note provider missing)"),
        "betterbench_version": _clean(bb_ver),
        "betterbench_revision": _clean(bb_rev),
        "endpoint": _clean(env.get("endpoint")),
        "host": _clean(sv.get("host")),
        "timestamp": _clean(env.get("timestamp") or sv.get("timestamp")),
        "client_pc": client_pc,
        "server_pc": server_pc,
        "engine_params": engine_params,
        "latency": latency,
        "swapping": {
            "client_swap_used_gib_mean": client_pc.get("swap_used_gib_mean"),
            "client_swap_used_gib_min": client_pc.get("swap_used_gib_min"),
            "client_swap_used_gib_max": client_pc.get("swap_used_gib_max"),
            "client_swap_used_gib_delta": client_pc.get("swap_used_gib_delta"),
            "client_swap_reason": client_pc.get("swap_reason"),
            "server_requests_swapped": server_swapped,
            "server_swap_reason": (
                None if server_swapped is not None else
                "server telemetry exposes no requests_swapped"),
        },
        "gpu": gpu_model,
        "checkpoint": ck_path,
        "checkpoint_sha": ck_sha,
        "engine": engine_ver,
        "engine_sha": engine_sha,
        "patches": patches,
        "method": " · ".join(method_bits),
        "prefill_tps": pref,
        "prefill_source": pref_src,
        "decode_tps": dec,
        "decode_source": dec_src,
        "energy_per_token_j": ept,
        "energy_source": ept_src,
        "claim_type": claim,
        "claim_type_reason": claim_reason,
        "budget_limits": budget,
        "budget_limits_reason": budget_reason,
        "limitations": limits,
        "verdict": _run_verdict(pref, dec, ept, limits),
        "concurrency": _concurrency_series(results),
        "synthetic": synthetic,
        "data_status": ("synthetisch / kein Hardwarelauf" if synthetic
                        else "gespeicherte Rohdaten"),
    }
    peer = _peer_metrics(results)
    fair = _fairness_for(results)
    return {
        "source": source,
        "server_values": sv,
        "owner_fields": rows,
        "power": pm,
        "energy_rows": erows,
        "energy_total_per_token": (ept, ept_src),
        "overview": overview,
        "latency": latency,
        "client_pc": client_pc,
        "server_pc": server_pc,
        "engine_params": engine_params,
        "peer": peer,
        "telemetry": telemetry,
        "peer_group_id": peer["peer_group_id"],
        "peer_group_agg_output_tps": peer["peer_group_agg_output_tps"],
        "peer_group_common_wall_ms": peer["peer_group_common_wall_ms"],
        "missing": peer["missing"],
        "fairness": fair,
        "sota": _sota_model(results, fair, telemetry),
        "trajectory": _trajectory_model(results, fair, telemetry),
    }


def owner_fields_html(model: dict) -> str:
    body = []
    for row in model["owner_fields"]:
        cls = ' class="missing"' if row.get("missing") else ""
        src = (f' <span class="src">{_esc(row["source"])}</span>'
               if row.get("source") else "")
        body.append(f"<tr><td>{_esc(row['label'])}</td>"
                    f"<td{cls}>{_esc(row['value'])}{src}</td></tr>")
    return (
        '<section class="b4 b4-owner">'
        '<h2>Pflichtfelder je Lauf</h2>'
        f'<p class="note">Quelle: {_esc(model["source"])}. Fehlende Metadaten '
        f'bleiben <code>{MISSING}</code>; nichts wird aus dem Client abgeleitet.</p>'
        '<div class="tscroll"><table class="kv">'
        '<caption>Vom Owner geforderte Maschinen-, Checkpoint- und Engine-Felder</caption>'
        '<thead><tr><th>Feld</th><th>Wert</th></tr></thead><tbody>'
        + "\n".join(body) + "</tbody></table></div></section>"
    )


def owner_fields_md(model: dict) -> str:
    out = ["### Pflichtfelder je Lauf", "",
           f"*Quelle: {model['source']}. Fehlende Metadaten bleiben `{MISSING}`.*", "",
           "| Feld | Wert |", "|---|---|"]
    for row in model["owner_fields"]:
        val = str(row["value"]).replace("|", "\\|").replace("\n", " ")
        out.append(f"| {row['label']} | {val} |")
    return "\n".join(out) + "\n"


def energy_table_html(model: dict) -> str:
    erows = model.get("energy_rows") or []
    if not erows:
        reason = ((model.get("power") or {}).get("reason")
                  or "kein power_energy-Block geliefert")
        return (f'<p class="note">Energie je Stufe/Token: {MISSING} '
                f'({_esc(reason)}).</p>')
    body = []
    for row in erows:
        e = _fmt_num(row.get("energy_j"), 1, " J")
        tok = (f"{row['tokens']:,}" if isinstance(row.get("tokens"), (int, float))
               and not isinstance(row.get("tokens"), bool) else MISSING)
        ept = _fmt_num(row.get("energy_per_token_j"), 4, " J/tok")
        cov = _fmt_num(row.get("coverage_s"), 1, " s")
        body.append(f"<tr><td>{_esc(row['scope'])}: {_esc(row['stage'])}</td>"
                    f"<td class=\"num\">{e}</td><td class=\"num\">{tok}</td>"
                    f"<td class=\"num\">{ept}</td><td class=\"num\">{cov}</td></tr>")
    return ('<div class="tscroll"><table><caption>Energie je Stufe '
            '(Trapez-Integration über 1-Hz-Leistungsreihe)</caption>'
            '<thead><tr><th>Stufe</th><th>Energie</th><th>Tokens</th>'
            '<th>Energie / Token</th><th>Abdeckung</th></tr></thead><tbody>'
            + "\n".join(body) + "</tbody></table></div>")


def energy_table_md(model: dict) -> str:
    erows = model.get("energy_rows") or []
    if not erows:
        reason = ((model.get("power") or {}).get("reason")
                  or "kein power_energy-Block geliefert")
        return f"Energie je Stufe/Token: {MISSING} ({reason}).\n"
    out = ["| Stufe | Energie (J) | Tokens | Energie/Token (J) | Abdeckung (s) |",
           "|---|---:|---:|---:|---:|"]
    for row in erows:
        out.append(f"| {row['scope']}: {row['stage']} | "
                   f"{_fmt_num(row.get('energy_j'), 1)} | "
                   f"{row.get('tokens') if row.get('tokens') is not None else MISSING} | "
                   f"{_fmt_num(row.get('energy_per_token_j'), 4)} | "
                   f"{_fmt_num(row.get('coverage_s'), 1)} |")
    return "\n".join(out) + "\n"


def needs_run_b4_section(results: dict, provenance: dict | None = None) -> bool:
    if provenance is not None:
        return True
    if not isinstance(results, dict):
        return False
    if any(k in results for k in ("machine", "server_adapter", "server_meta",
                                  "power_series", "power_energy", "provenance",
                                  "events", "measurements")):
        return True
    if results.get("schema") == "smart-run/1":
        return True
    return False


def _fairness_for(results: dict) -> dict | None:
    """Fairness block from the run or recomputed for a smart-run document."""
    fair = results.get("fairness")
    if isinstance(fair, dict):
        return fair
    if (results.get("schema") == "smart-run/1"
            or isinstance(results.get("measurements"), list)):
        from . import fairness
        try:
            return fairness.fairness_summary(
                results, power_series=results.get("power_series"))
        except Exception:
            return None
    return None


def _fair_num(value: Any, digits: int = 4, reason: Any = None,
              unit: str = "") -> str:
    v = _num(value)
    if v is None:
        return MISSING + (f" ({reason})" if reason else "")
    return f"{v:,.{digits}f}{unit}"


def _fair_verified_source(fair: dict) -> str:
    prov = ((fair.get("provenance") or {}).get("usefulness")
            if isinstance(fair.get("provenance"), dict) else {}) or {}
    source = prov.get("verified_source")
    if not isinstance(source, str) or not source:
        return MISSING
    detail = prov.get("verified_source_detail")
    return source + (f" ({detail})" if isinstance(detail, str) and detail else "")


def _fairness_core_rows(fair: dict) -> list[tuple[str, str]]:
    return [
        ("Fairness-Index Jain (useful completions / aktive Agent-Zeit)",
         _fair_num(fair.get("fairness_index_useful_rate"), 4,
                   fair.get("fairness_index_useful_rate_reason"))),
        ("Verified-Quelle (quality_verified)",
         _fair_verified_source(fair)),
        ("Fairness-Index Jain (Decode-TPOT-Rate)",
         _fair_num(fair.get("fairness_index_tpot_rate"), 4,
                   fair.get("fairness_index_tpot_rate_reason"))),
        ("Useful completions/s (N_useful / wall_s)",
         _fair_num(fair.get("useful_completions_per_s"), 4,
                   fair.get("useful_completions_per_s_reason"))),
        ("Productive output tokens/s",
         _fair_num(fair.get("productive_output_tokens_per_s"), 2,
                   fair.get("productive_output_tokens_per_s_reason"))),
        ("Compaction summary tokens/s",
         _fair_num(fair.get("compaction_summary_tokens_per_s"), 2,
                   fair.get("compaction_summary_tokens_per_s_reason"))),
        ("Energie pro nützlichem Task (J)",
         _fair_num(fair.get("energy_per_useful_task_j"), 4,
                   fair.get("energy_reason"))),
        ("Energie gesamt (J)", _fair_num(fair.get("energy_j"), 2,
                                         fair.get("energy_reason"))),
        ("Energie-Abdeckung", _fair_num(fair.get("energy_coverage_fraction"), 3,
                                        fair.get("energy_reason"))),
        ("min/max Rate", _fair_num(fair.get("min_max_ratio"), 4,
                                   fair.get("min_max_ratio_reason")
                                   or "no numeric useful rates available")),
        ("matched_strata", ", ".join(fair.get("matched_strata") or []) or MISSING),
    ]


def _fairness_html(fair: dict | None, *, hide_detail: bool = False) -> str:
    if not isinstance(fair, dict):
        return ""
    rows = "".join(
        f"<tr><td>{_esc(label)}</td><td>{_esc(value)}</td></tr>"
        for label, value in _fairness_core_rows(fair))
    per_agent = fair.get("per_agent") or {}
    pa_rows = "".join(
        "<tr>"
        f"<td>{_esc(aid)}</td>"
        f"<td class=\"num\">{_esc(_fair_num(pa.get('useful_completions'), 0))}</td>"
        f"<td class=\"num\">{_esc(_fair_num(pa.get('active_s'), 3))}</td>"
        f"<td class=\"num\">{_esc(_fair_num(pa.get('useful_rate'), 4, pa.get('useful_rate_reason')))}</td>"
        f"<td class=\"num\">{_esc(_fair_num(pa.get('mean_tpot_ms'), 2))}</td>"
        f"<td class=\"num\">{_esc(str(pa.get('unknown_turns', MISSING)))}</td>"
        f"<td>{_esc('; '.join(pa.get('not_useful_reasons') or []) or MISSING)}</td>"
        f"<td class=\"num\">{_esc(_fair_num(pa.get('energy_j'), 3, pa.get('energy_reason')))}</td>"
        "</tr>"
        for aid, pa in per_agent.items() if isinstance(pa, dict))
    scaling = fair.get("scaling_by_concurrency") or {}
    sc_rows = "".join(
        "<tr>"
        f"<td>C{_esc(entry.get('level', lv))}</td>"
        f"<td class=\"num\">{_esc(_fair_num(entry.get('useful_rate_c'), 4, entry.get('useful_rate_c_reason')))}</td>"
        f"<td class=\"num\">{_esc(_fair_num(entry.get('dwell_s'), 3))}</td>"
        f"<td>{_esc(entry.get('status') or MISSING)}"
        f"{(' — ' + _esc(entry.get('reason'))) if entry.get('reason') else ''}</td>"
        "</tr>"
        for lv, entry in sorted(scaling.items(), key=lambda kv: int(kv[0]))
        if isinstance(entry, dict))
    missing_rows = "".join(
        f"<li>{_esc(entry.get('agent'))} · {_esc(entry.get('stratum'))}: "
        f"{_esc(entry.get('reason'))}</li>"
        for entry in fair.get("missing_strata") or []
        if isinstance(entry, dict))
    unknown = fair.get("unknown_reasons") or []
    den = fair.get("denominators") or {}
    return (
        '<section class="b4 b4-fairness"><h3>Fairness, useful completions und Energie</h3>'
        + '<div class="tscroll"><table class="kv"><caption>Fairness P0-5</caption>'
        '<thead><tr><th>Feld</th><th>Wert</th></tr></thead><tbody>'
        + rows + '</tbody></table></div>'
        + ('<div class="tscroll"><table><caption>Per-Agent</caption><thead><tr>'
           '<th>Agent</th><th>useful_completions</th><th>active_s</th>'
           '<th>useful_rate</th><th>mean_tpot_ms</th><th>unknown_turns</th>'
           '<th>not_useful_reasons</th><th>energy_j</th></tr></thead><tbody>'
           + pa_rows + '</tbody></table></div>'
           if pa_rows and not hide_detail else '')
        + ('<div class="tscroll"><table><caption>C1..CX Scaling</caption><thead><tr>'
           '<th>Level</th><th>useful_rate_c</th><th>dwell_s</th>'
           '<th>status/reason</th></tr></thead><tbody>'
           + sc_rows + '</tbody></table></div>'
           if sc_rows and not hide_detail else '')
        + ('<p class="note">missing_strata:</p><ul>' + missing_rows + '</ul>'
           if missing_rows else '<p class="note">missing_strata: none</p>')
        + ('<p class="note">unknown_reasons: ' + _esc('; '.join(unknown)) + '</p>'
           if unknown else '')
        + ('<p class="note">Denominatoren: wall_s='
           + _esc(_fair_num(den.get('wall_s'), 3))
           + ' · n_admitted=' + _esc(str(den.get('n_admitted', MISSING)))
           + ' · matched_strata=' + _esc(str(den.get('matched_strata_count', MISSING)))
           + ' · unknown_turns=' + _esc(str(den.get('unknown_turns_count', MISSING)))
           + ' · energy_scope=' + _esc(str(den.get('energy_scope', MISSING)))
           + '</p>')
        + '</section>')


def _fairness_md(fair: dict | None, *, hide_detail: bool = False) -> str:
    if not isinstance(fair, dict):
        return ""
    out = ["### Fairness, useful completions und Energie", "",
           "| Feld | Wert |", "|---|---|"]
    for label, value in _fairness_core_rows(fair):
        out.append(f"| {label} | {value} |")
    per_agent = fair.get("per_agent") or {}
    if per_agent and not hide_detail:
        out += ["", "| Agent | useful_completions | active_s | useful_rate | "
                    "mean_tpot_ms | unknown_turns | not_useful_reasons | energy_j |",
                "|---|---:|---:|---:|---:|---:|---|---:|"]
        for aid, pa in per_agent.items():
            if not isinstance(pa, dict):
                continue
            reasons = "; ".join(pa.get("not_useful_reasons") or []) or MISSING
            out.append(
                f"| {aid} | {_fair_num(pa.get('useful_completions'), 0)} | "
                f"{_fair_num(pa.get('active_s'), 3)} | "
                f"{_fair_num(pa.get('useful_rate'), 4, pa.get('useful_rate_reason'))} | "
                f"{_fair_num(pa.get('mean_tpot_ms'), 2)} | "
                f"{pa.get('unknown_turns', MISSING)} | {reasons} | "
                f"{_fair_num(pa.get('energy_j'), 3, pa.get('energy_reason'))} |")
    scaling = fair.get("scaling_by_concurrency") or {}
    if scaling and not hide_detail:
        out += ["", "| Level | useful_rate_c | dwell_s | status/reason |",
                "|---|---:|---:|---|"]
        for lv, entry in sorted(scaling.items(), key=lambda kv: int(kv[0])):
            if not isinstance(entry, dict):
                continue
            reason = (f" — {entry.get('reason')}" if entry.get("reason") else "")
            out.append(
                f"| C{entry.get('level', lv)} | "
                f"{_fair_num(entry.get('useful_rate_c'), 4, entry.get('useful_rate_c_reason'))} | "
                f"{_fair_num(entry.get('dwell_s'), 3, entry.get('reason'))} | "
                f"{entry.get('status') or MISSING}{reason} |")
    missing = fair.get("missing_strata") or []
    out.append("")
    if missing:
        out.append("**missing_strata:**")
        out += [f"- {e.get('agent')} · {e.get('stratum')}: {e.get('reason')}"
                for e in missing if isinstance(e, dict)]
    else:
        out.append("**missing_strata:** none")
    unknown = fair.get("unknown_reasons") or []
    if unknown:
        out.append("")
        out.append("**unknown_reasons:** " + "; ".join(unknown))
    den = fair.get("denominators") or {}
    out.append("")
    out.append("**Denominatoren:** wall_s="
               + _fair_num(den.get("wall_s"), 3)
               + f" · n_admitted={den.get('n_admitted', MISSING)}"
               + f" · matched_strata={den.get('matched_strata_count', MISSING)}"
               + f" · unknown_turns={den.get('unknown_turns_count', MISSING)}"
               + f" · energy_scope={den.get('energy_scope', MISSING)}")
    out.append("")
    return "\n".join(out)


def _trajectory_missing(value: Any, reason: Any = None) -> str:
    if value is not None:
        return str(value)
    return f"{MISSING} ({reason or 'reason not recorded'})"


def _trajectory_group(measurements: list[dict], *, useful_fn=None) -> dict:
    """One matched stratum: explicit denominators, no comparison fallback."""
    prod = [m for m in measurements if m.get("kind") == "productive"]
    comp = [m for m in measurements if m.get("kind") == "compaction"]
    ok = [m for m in prod if m.get("status") == "ok"]
    def vals(key: str, population: list[dict] | None = None) -> list[float]:
        return [v for v in (_num(m.get(key)) for m in (population or measurements))
                if v is not None]
    prompts = [v for v in (_num(m.get("prompt_tokens")) for m in prod)
               if v is not None]
    def useful(m: dict) -> bool:
        if useful_fn is not None:
            return useful_fn(m) == "verified"
        return m.get("usefulness") == "verified"
    return {
        "turns": len(measurements), "productive_turns": len(prod),
        "compaction_turns": len(comp), "ok_turns": len(ok),
        "errors": sum(1 for m in measurements if m.get("status") == "error"),
        "unknown": sum(1 for m in measurements if m.get("status") == "unknown"),
        "useful_completions": sum(1 for m in measurements if useful(m)),
        "productive_completion_tokens": sum(
            m.get("completion_tokens") or 0 for m in ok
            if isinstance(m.get("completion_tokens"), int)),
        "mean_prompt_tokens": (sum(prompts) / len(prompts) if prompts else None),
        "wall_ms_median": (statistics.median(vals("wall_ms"))
                           if vals("wall_ms") else None),
        "ttft_ms_median": (statistics.median(vals("ttft_ms"))
                           if vals("ttft_ms") else None),
    }


def _trajectory_model(results: dict, fair: dict | None,
                      telemetry: dict) -> dict:
    """Single normalized trajectory model for the HTML and Markdown reports."""
    root, nested = _trajectory_measurement_list(results)
    measurements = root if root else nested
    sessions = [s for s in (results.get("sessions") or []) if isinstance(s, dict)]
    if not measurements and not sessions:
        return {"present": False}
    fair = fair if isinstance(fair, dict) else {}
    rollups: dict = {}
    rollup_reason = None
    if measurements:
        try:
            from . import trajectory
            rollups = trajectory.summarize_trajectory(results)
        except Exception as exc:  # keep the raw strata readable if rollups fail
            rollup_reason = f"trajectory.summarize_trajectory failed: {exc}"
    included = [m for m in measurements if not m.get("excluded_from_aggregates")]
    excluded = [m for m in measurements if m.get("excluded_from_aggregates")]
    # One normalized usefulness source for the report tables, identical to
    # fairness.fairness_summary (no renderer-private useful_turn counting).
    from . import fairness as fairness_mod
    run_events_all, _ = fairness_mod._events_measurements(results)

    def _useful_state(m: dict) -> str:
        return fairness_mod.usefulness_of(
            m, run_events_all, sessions, results)[0]

    by_category: dict[str, list[dict]] = {}
    by_block: dict[str, list[dict]] = {}
    by_c: dict[str, list[dict]] = {}
    all_category: dict[str, list[dict]] = {}
    all_block: dict[str, list[dict]] = {}
    all_c: dict[str, list[dict]] = {}
    for m in measurements:
        all_category.setdefault(str(m.get("category") or "unknown"), []).append(m)
        all_block.setdefault(
            f"{m.get('agent_id') or 'unknown'}:b{m.get('block')}"
            f":{m.get('block_id') or m.get('category')}", []).append(m)
        all_c.setdefault(f"C{m.get('client_count') or 1}", []).append(m)
    for m in included:
        by_category.setdefault(str(m.get("category") or "unknown"), []).append(m)
        by_block.setdefault(
            f"{m.get('agent_id') or 'unknown'}:b{m.get('block')}"
            f":{m.get('block_id') or m.get('category')}", []).append(m)
        by_c.setdefault(f"C{m.get('client_count') or 1}", []).append(m)

    def with_rollup(key: str, raw: dict, roll_key: str,
                    totals: dict[str, list[dict]]) -> dict:
        roll = (rollups.get(roll_key) or {}).get(key) if isinstance(
            rollups.get(roll_key), dict) else None
        raw["total"] = len(totals.get(key, []))
        return {"key": key, "raw": raw,
                "rollup": roll if isinstance(roll, dict) else None}

    category_rows = [with_rollup(k, _trajectory_group(v, useful_fn=_useful_state),
                                 "per_category", all_category)
                     for k, v in sorted(by_category.items())]
    block_rows = [with_rollup(k, _trajectory_group(v, useful_fn=_useful_state),
                              "per_block", all_block)
                  for k, v in sorted(by_block.items())]
    scaling = fair.get("scaling_by_concurrency") or {}

    def _c_num(value) -> int:
        return int(re.sub(r"\D", "", str(value)) or 0)

    scaling_by_num = {_c_num(k): v for k, v in scaling.items()
                      if isinstance(v, dict)}
    by_c_by_num = {_c_num(k): v for k, v in by_c.items()}
    all_c_by_num = {_c_num(k): v for k, v in all_c.items()}
    per_c_rollups = rollups.get("per_c") if isinstance(
        rollups.get("per_c"), dict) else {}
    roll_by_num = {_c_num(k): v for k, v in per_c_rollups.items()
                   if isinstance(v, dict)}
    c_levels = sorted(set(scaling_by_num) | set(by_c_by_num))
    c_rows = []
    for lv in c_levels:
        key = f"C{lv}"
        entry = scaling_by_num.get(lv)
        roll = roll_by_num.get(lv)
        c_raw = _trajectory_group(by_c_by_num.get(lv, []),
                                  useful_fn=_useful_state)
        c_raw["total"] = len(all_c_by_num.get(lv, []))
        c_rows.append({"key": key, "raw": c_raw, "scaling": entry,
                       "rollup": roll if isinstance(roll, dict) else None})

    run = results.get("run") if isinstance(results.get("run"), dict) else {}
    sessions_by_agent = {str(s.get("agent_id")): s for s in sessions
                         if s.get("agent_id") is not None}
    run_events = [e for e in (telemetry.get("run_events") or [])
                  if isinstance(e, dict)]
    bad_event_kinds = ("refusal", "cancellation_observed", "session_error",
                       "compaction_failed", "admission_stopped", "run_ended")
    bad_events = [e for e in run_events
                  if str(e.get("event") or "") in bad_event_kinds]
    agent_rows = []
    agent_ids = list((fair.get("per_agent") or {}).keys()) or [
        str(a) for a in (run.get("admitted_agents") or [])] or sorted(sessions_by_agent)
    for aid in agent_ids:
        pa = (fair.get("per_agent") or {}).get(aid)
        pa = pa if isinstance(pa, dict) else {"agent_id": aid}
        sess = sessions_by_agent.get(aid, {})
        evs = [e for e in run_events if str(e.get("agent_id") or "") == aid]
        agent_rows.append({
            **pa, "session_id": sess.get("session_id"),
            "status": sess.get("status"), "stop_reason": sess.get("stop_reason"),
            "compactions": len(sess.get("compactions") or []),
            "refusal_events": sum(1 for e in evs if e.get("event") == "refusal"),
            "cancellation_events": sum(1 for e in evs
                                        if e.get("event") == "cancellation_observed"),
            "error_events": sum(1 for e in evs
                                 if e.get("event") in ("session_error",
                                                        "compaction_failed")),
        })
    error_rows = [{"kind": "measurement", "agent_id": m.get("agent_id"),
                   "category": m.get("category"), "turn": m.get("turn"),
                   "status": m.get("status"),
                   "reason": (m.get("empty_response_reason")
                              or m.get("terminal_status")
                              or ", ".join(m.get("missing") or [])
                              or "reason not recorded")}
                  for m in included if m.get("status") != "ok"]
    error_rows += [{"kind": "event", "agent_id": e.get("agent_id"),
                    "category": e.get("category"), "turn": e.get("turn"),
                    "status": e.get("event"),
                    "reason": e.get("reason") or e.get("error")
                    or "reason not recorded"}
                   for e in bad_events]
    cap = run.get("capability_decision") if isinstance(
        run.get("capability_decision"), dict) else (
        run.get("capability") if isinstance(run.get("capability"), dict) else {})
    arm = run.get("spec_control_arm")
    arm_match = run.get("spec_control_arm_match")
    raw_ms = [m for m in measurements if str(m.get("category") or "").lower() == "raw"]
    raw_excluded = [m for m in raw_ms if m.get("excluded_from_aggregates")]
    raw_spec = {
        "capability_decision": cap.get("state") or cap.get("status"),
        "capability_reason": cap.get("reason"),
        "verified": cap.get("verified"),
        "raw_spec_mode": run.get("raw_spec_mode") or cap.get("spec_mode"),
        "evidence_kind": cap.get("evidence_kind"),
        "spec_control_arm": arm,
        "spec_control_arm_match": arm_match,
        "raw_measurements": len(raw_ms),
        "raw_excluded_unsupported": len(raw_excluded),
        "raw_exclusion_reason": (raw_excluded[0].get("excluded_reason")
                                 if raw_excluded else None),
    }
    q = (((fair.get("provenance") or {}).get("usefulness") or {})
         .get("quality_verified_counts") or {})
    synthetic = bool(results.get("synthetic") is True
                     or (is_synthetic_server_meta(results.get("server_adapter"))))
    observed_c = [r for r in c_rows
                  if isinstance(r.get("scaling"), dict)
                  and r["scaling"].get("status") == "observed"
                  and _num(r["scaling"].get("useful_rate_c")) is not None]
    best_c = max(observed_c, key=lambda r: (
        float(r["scaling"]["useful_rate_c"]),
        float(r["scaling"].get("dwell_s") or 0.0))) if observed_c else None
    evidence = [
        f"status={_clean(results.get('status'))}",
        f"measurements={len(measurements)} (included={len(included)}, "
        f"excluded={len(excluded)})",
        f"useful_completions={_clean(fair.get('useful_completions_total'))}",
        f"quality_verified_with_source={_clean(q.get('true_with_source'))}",
        f"energy_j={_trajectory_missing(fair.get('energy_j'), fair.get('energy_reason'))}",
    ]
    if best_c is not None:
        evidence.append("best observed C=" + best_c["key"] + " useful_rate_c="
                        + _fair_num(best_c["scaling"].get("useful_rate_c"), 4))
    if synthetic:
        recommendation = ("No hardware recommendation from synthetic fixture data; "
                          "use a measured hardware run before a decision.")
    elif str(results.get("status") or "") != "complete":
        recommendation = ("Do not treat this run as a complete hardware decision; "
                          "status and stop reason remain part of the evidence.")
    elif not q.get("true_with_source") or not fair.get("useful_completions_total"):
        recommendation = ("No production recommendation yet: useful completions are "
                          "not verified; retain the measured throughput evidence.")
    elif (_num(fair.get("energy_coverage_fraction")) is None
          or _num(fair.get("energy_coverage_fraction")) < 0.999999):
        recommendation = ("Measure energy before an optimization decision; the "
                          "throughput/useful-work evidence is recorded below.")
    else:
        recommendation = ("Proceed with the measured configuration as the evidence "
                          "baseline; use the best observed concurrency level only "
                          "for the next matched run, not as a causal claim.")
    return {"present": True, "rollup_reason": rollup_reason,
            "measurements": len(measurements), "included": len(included),
            "excluded": len(excluded), "rollups": rollups,
            "category_rows": category_rows, "block_rows": block_rows,
            "c_rows": c_rows, "agent_rows": agent_rows,
            "error_rows": error_rows, "raw_spec": raw_spec,
            "series": telemetry.get("series") or {},
            "recommendation": recommendation, "recommendation_evidence": evidence}


def _traj_num(value: Any, digits: int = 2, reason: Any = None) -> str:
    v = _num(value)
    if v is None:
        return MISSING + (f" ({reason})" if reason else "")
    return f"{v:,.{digits}f}"


def _traj_roll_value(row: dict, key: str, raw_value: Any,
                     rollup_reason: Any = None) -> Any:
    roll = row.get("rollup")
    if isinstance(roll, dict) and roll.get(key) is not None:
        return roll.get(key)
    return raw_value


def _md_row(cells: list[str]) -> str:
    return "| " + " | ".join(str(c).replace("|", "\\|").replace("\n", " ")
                              for c in cells) + " |"


def _html_row(cells: list[str], num_from: int = 1) -> str:
    out = []
    for i, c in enumerate(cells):
        cls = ' class="num"' if i >= num_from else ""
        out.append(f"<td{cls}>{_esc(c)}</td>")
    return "<tr>" + "".join(out) + "</tr>"


def _trajectory_category_c_html(traj: dict) -> str:
    if not traj.get("present"):
        return ""
    reason = traj.get("rollup_reason") or "trajectory rollup not present"
    cat = []
    for row in traj.get("category_rows") or []:
        raw = row.get("raw") or {}
        cat.append(_html_row([
            row.get("key", MISSING),
            _traj_roll_value(row, "turns", raw.get("turns"), reason),
            _traj_roll_value(row, "productive_turns", raw.get("productive_turns"), reason),
            _traj_roll_value(row, "compaction_turns", raw.get("compaction_turns"), reason),
            _traj_roll_value(row, "useful_completions_total", raw.get("useful_completions"), reason),
            _traj_roll_value(row, "productive_completion_tokens", raw.get("productive_completion_tokens"), reason),
            _traj_num(_traj_roll_value(row, "mean_prompt_tokens", raw.get("mean_prompt_tokens"), reason), 1,
                      "no numeric prompt_tokens in included measurements"),
            _traj_num(raw.get("wall_ms_median"), 1,
                      "no numeric wall_ms in included measurements"),
            _traj_num(raw.get("ttft_ms_median"), 1,
                      "no numeric ttft_ms in included measurements"),
            f"{raw.get('errors', 0)}/{raw.get('total', 0)}",
        ]))
    c = []
    for row in traj.get("c_rows") or []:
        raw = row.get("raw") or {}
        entry = row.get("scaling") if isinstance(row.get("scaling"), dict) else {}
        status = entry.get("status") or MISSING
        status_reason = entry.get("reason")
        if not entry:
            status = MISSING
            status_reason = "fairness.scaling_by_concurrency entry missing"
        c.append(_html_row([
            row.get("key", MISSING),
            f"{raw.get('turns', 0)}/{raw.get('total', 0)}",
            _traj_roll_value(row, "useful_completions_total", raw.get("useful_completions"), reason),
            _fair_num(entry.get("useful_rate_c"), 4,
                      entry.get("useful_rate_c_reason")
                      or entry.get("reason")
                      or ("not observed" if status == "not_observed"
                          else status_reason)),
            _fair_num(entry.get("dwell_s"), 3, status_reason),
            _fair_num(entry.get("decode_rate_c"), 2,
                      entry.get("decode_rate_c_reason") or status_reason),
            f"{status}{(' — ' + str(status_reason)) if status_reason else ''}",
        ]))
    return (
        '<section class="b4 b4-trajectory-summary"><h3>Trajectory: category and C levels</h3>'
        '<p class="note">Matched denominators: included/total measurements; missing '
        'strata stay <code>not supplied (reason)</code>, never a comparison fallback. '
        'Rollups come from <code>trajectory.summarize_trajectory</code> where present.'
        + (f' Rollup fallback: {_esc(traj.get("rollup_reason"))}.'
           if traj.get("rollup_reason") else '') + '</p>'
        '<div class="tscroll"><table><caption>Per category</caption><thead><tr>'
        '<th>Category</th><th>Turns</th><th>Productive</th><th>Compaction</th>'
        '<th>Useful</th><th>Productive tokens</th><th>Mean prompt</th>'
        '<th>Wall median (ms)</th><th>TTFT median (ms)</th><th>Errors/total</th>'
        '</tr></thead><tbody>' + "".join(cat) + '</tbody></table></div>'
        '<div class="tscroll"><table><caption>Per C level</caption><thead><tr>'
        '<th>Level</th><th>Turns included/total</th><th>Useful</th>'
        '<th>useful_rate_c</th><th>dwell_s</th><th>decode_rate_c</th>'
        '<th>Status/reason</th></tr></thead><tbody>' + "".join(c) + '</tbody></table></div>'
        '</section>')


def _trajectory_category_c_md(traj: dict) -> str:
    if not traj.get("present"):
        return ""
    reason = traj.get("rollup_reason") or "trajectory rollup not present"
    out = ["### Trajectory: category and C levels", "",
           "*Matched denominators: included/total measurements; missing strata stay "
           "`not supplied (reason)`, never a comparison fallback. Rollups come from "
           "`trajectory.summarize_trajectory` where present."
           + (f" Rollup fallback: {traj.get('rollup_reason')}."
              if traj.get("rollup_reason") else "") + "*", "",
           "**Per category**", "",
           _md_row(["Category", "Turns", "Productive", "Compaction", "Useful",
                    "Productive tokens", "Mean prompt", "Wall median (ms)",
                    "TTFT median (ms)", "Errors/total"]),
           _md_row(["---"] * 10)]
    for row in traj.get("category_rows") or []:
        raw = row.get("raw") or {}
        out.append(_md_row([
            row.get("key", MISSING),
            _traj_roll_value(row, "turns", raw.get("turns"), reason),
            _traj_roll_value(row, "productive_turns", raw.get("productive_turns"), reason),
            _traj_roll_value(row, "compaction_turns", raw.get("compaction_turns"), reason),
            _traj_roll_value(row, "useful_completions_total", raw.get("useful_completions"), reason),
            _traj_roll_value(row, "productive_completion_tokens", raw.get("productive_completion_tokens"), reason),
            _traj_num(_traj_roll_value(row, "mean_prompt_tokens", raw.get("mean_prompt_tokens"), reason), 1,
                      "no numeric prompt_tokens in included measurements"),
            _traj_num(raw.get("wall_ms_median"), 1,
                      "no numeric wall_ms in included measurements"),
            _traj_num(raw.get("ttft_ms_median"), 1,
                      "no numeric ttft_ms in included measurements"),
            f"{raw.get('errors', 0)}/{raw.get('total', 0)}",
        ]))
    out += ["", "**Per C level**", "",
            _md_row(["Level", "Turns included/total", "Useful", "useful_rate_c",
                     "dwell_s", "decode_rate_c", "Status/reason"]),
            _md_row(["---"] * 7)]
    for row in traj.get("c_rows") or []:
        raw = row.get("raw") or {}
        entry = row.get("scaling") if isinstance(row.get("scaling"), dict) else {}
        status = entry.get("status") or MISSING
        status_reason = entry.get("reason")
        if not entry:
            status = MISSING
            status_reason = "fairness.scaling_by_concurrency entry missing"
        out.append(_md_row([
            row.get("key", MISSING),
            f"{raw.get('turns', 0)}/{raw.get('total', 0)}",
            _traj_roll_value(row, "useful_completions_total", raw.get("useful_completions"), reason),
            _fair_num(entry.get("useful_rate_c"), 4,
                      entry.get("useful_rate_c_reason")
                      or entry.get("reason")
                      or ("not observed" if status == "not_observed"
                          else status_reason)),
            _fair_num(entry.get("dwell_s"), 3, status_reason),
            _fair_num(entry.get("decode_rate_c"), 2,
                      entry.get("decode_rate_c_reason") or status_reason),
            f"{status}{(' — ' + str(status_reason)) if status_reason else ''}",
        ]))
    out.append("")
    return "\n".join(out)


def _trajectory_recommendation_html(traj: dict) -> str:
    if not traj.get("present"):
        return ""
    evidence = "".join(f"<li>{_esc(x)}</li>"
                       for x in traj.get("recommendation_evidence") or [])
    return ('<div class="b4-limits"><h3>Recommendation (single report)</h3>'
            f'<p class="b4-conclusion">{_esc(traj.get("recommendation", MISSING))}</p>'
            f'<p class="note">Evidence:</p><ul>{evidence}</ul></div>')


def _trajectory_recommendation_md(traj: dict) -> str:
    if not traj.get("present"):
        return ""
    out = ["**Recommendation (single report):** "
           + str(traj.get("recommendation", MISSING)), "", "**Evidence:**", ""]
    out += [f"- {x}" for x in traj.get("recommendation_evidence") or []]
    out.append("")
    return "\n".join(out)


def _trajectory_details_html(traj: dict) -> str:
    if not traj.get("present"):
        return ""
    series = traj.get("series") or {}
    parts = ['<section class="b4 b4-trajectory"><h2>Trajectory evidence</h2>']

    def series_table(name: str, rows: list[dict], headers: list[str],
                     keys: list[str], empty_reason: str) -> str:
        if not rows:
            return (f'<p class="note">{_esc(name)}: {MISSING} '
                    f'({_esc(empty_reason)}).</p>')
        body = "".join(_html_row([
            _trajectory_missing(r.get(k), "not recorded" if r.get(k) is None else None)
            for k in keys]) for r in rows)
        return ('<div class="tscroll"><table><caption>' + _esc(name) +
                '</caption><thead><tr>' +
                "".join(f"<th>{_esc(h)}</th>" for h in headers) +
                '</tr></thead><tbody>' + body + '</tbody></table></div>')

    parts.append('<h3>KV / expert / compaction time series</h3>')
    parts.append(series_table(
        "KV samples", series.get("kv") or [],
        ["source", "t_ns", "start ms", "agent", "turn", "status", "kv_used",
         "kv_capacity", "kv_free", "ratio", "reason"],
        ["source", "t_ns", "start_monotonic_ms", "agent_id", "turn", "status",
         "kv_used_tokens", "kv_capacity_tokens", "kv_free_tokens", "ratio", "reason"],
        "no KV samples in doc.telemetry or measurements[].telemetry"))
    parts.append(series_table(
        "Expert samples", series.get("expert") or [],
        ["source", "t_ns", "agent", "resident bytes", "demand hit rate"],
        ["source", "t_ns", "agent_id", "expert_resident_bytes",
         "expert_demand_hit_rate"],
        "no expert counter/residency values supplied"))
    parts.append(series_table(
        "Compactions", series.get("compaction") or [],
        ["source", "agent", "turn", "status", "pre tokens", "post tokens",
         "summary in", "summary out", "reason"],
        ["source", "agent_id", "turn", "status", "pre_tokens", "post_tokens",
         "summary_input_tokens", "summary_output_tokens", "reason"],
        "no sessions[].compactions[] or compaction measurements supplied"))
    raw = traj.get("raw_spec") or {}
    parts.append('<h3>Raw / spec evidence</h3>')
    parts.append('<div class="tscroll"><table><caption>Capability decision</caption>'
                 '<thead><tr><th>Field</th><th>Value</th></tr></thead><tbody>'
                 + "".join(_html_row([k, _trajectory_missing(raw.get(k),
                                      "not recorded in run capability/spec fields")])
                           for k in ("capability_decision", "capability_reason",
                                     "verified", "raw_spec_mode", "evidence_kind",
                                     "spec_control_arm", "spec_control_arm_match",
                                     "raw_measurements", "raw_excluded_unsupported",
                                     "raw_exclusion_reason"))
                 + '</tbody></table></div>')
    parts.append('<p class="note">native_exact and api_timing are distinct evidence '
                 'kinds; unsupported RAW rows remain excluded and are not compared '
                 'as spec-off.</p>')
    parts.append('<h3>Per-agent details</h3>')
    agent_headers = ["agent", "status", "stop_reason", "turns", "useful",
                     "useful_rate", "mean_tpot_ms", "active_s", "errors",
                     "unknown", "compactions", "refusal events",
                     "cancellation events", "energy_j", "not_useful_reasons"]
    agent_keys = ["agent_id", "status", "stop_reason", "turns",
                  "useful_completions", "useful_rate", "mean_tpot_ms",
                  "active_s", "errors", "unknown_turns", "compactions",
                  "refusal_events", "cancellation_events", "energy_j",
                  "not_useful_reasons"]
    parts.append('<div class="tscroll"><table><caption>Per agent</caption><thead><tr>'
                 + "".join(f"<th>{_esc(h)}</th>" for h in agent_headers)
                 + '</tr></thead><tbody>' + "".join(_html_row([
                     _trajectory_missing(r.get(k), "not recorded")
                     for k in agent_keys]) for r in traj.get("agent_rows") or [])
                 + '</tbody></table></div>')
    parts.append('<h3>Errors / refusals / cancellations</h3>')
    if traj.get("error_rows"):
        parts.append('<div class="tscroll"><table><caption>Recorded failures</caption>'
                     '<thead><tr><th>kind</th><th>agent</th><th>category</th>'
                     '<th>turn</th><th>status</th><th>reason</th></tr></thead><tbody>'
                     + "".join(_html_row([
                         _trajectory_missing(r.get(k), "not recorded")
                         for k in ("kind", "agent_id", "category", "turn",
                                   "status", "reason")])
                         for r in traj["error_rows"]) + '</tbody></table></div>')
    else:
        parts.append(f'<p class="note">errors/refusals/cancellations: {MISSING} '
                     '(no matching measurement status or event recorded).</p>')
    parts.append("</section>")
    return "\n".join(parts)


def _trajectory_details_md(traj: dict) -> str:
    if not traj.get("present"):
        return ""
    series = traj.get("series") or {}
    out = ["## Trajectory evidence", "", "### KV / expert / compaction time series", ""]

    def md_series(name: str, rows: list[dict], keys: list[str],
                  headers: list[str], empty_reason: str) -> str:
        if not rows:
            return (f"*{name}: {MISSING} ({empty_reason}.*\n")
        return "\n".join([_md_row(headers), _md_row(["---"] * len(headers))] +
                         [_md_row([_trajectory_missing(r.get(k), "not recorded")
                                   for k in keys]) for r in rows]) + "\n"

    out.append(md_series("KV samples", series.get("kv") or [],
        ["source", "t_ns", "start_monotonic_ms", "agent_id", "turn", "status",
         "kv_used_tokens", "kv_capacity_tokens", "kv_free_tokens", "ratio", "reason"],
        ["source", "t_ns", "start ms", "agent", "turn", "status", "kv_used",
         "kv_capacity", "kv_free", "ratio", "reason"],
        "no KV samples in doc.telemetry or measurements[].telemetry"))
    out.append(md_series("Expert samples", series.get("expert") or [],
        ["source", "t_ns", "agent_id", "expert_resident_bytes",
         "expert_demand_hit_rate"],
        ["source", "t_ns", "agent", "resident bytes", "demand hit rate"],
        "no expert counter/residency values supplied"))
    out.append(md_series("Compactions", series.get("compaction") or [],
        ["source", "agent_id", "turn", "status", "pre_tokens", "post_tokens",
         "summary_input_tokens", "summary_output_tokens", "reason"],
        ["source", "agent", "turn", "status", "pre tokens", "post tokens",
         "summary in", "summary out", "reason"],
        "no sessions[].compactions[] or compaction measurements supplied"))
    raw = traj.get("raw_spec") or {}
    out += ["", "### Raw / spec evidence", "",
            _md_row(["Field", "Value"]), _md_row(["---", "---"])]
    for k in ("capability_decision", "capability_reason", "verified",
              "raw_spec_mode", "evidence_kind", "spec_control_arm",
              "spec_control_arm_match", "raw_measurements",
              "raw_excluded_unsupported", "raw_exclusion_reason"):
        out.append(_md_row([k, _trajectory_missing(raw.get(k),
                                                  "not recorded in run capability/spec fields")]))
    out += ["", "*native_exact and api_timing are distinct evidence kinds; "
                "unsupported RAW rows remain excluded and are not compared as "
                "spec-off.*", "", "### Per-agent details", ""]
    headers = ["agent", "status", "stop_reason", "turns", "useful",
               "useful_rate", "mean_tpot_ms", "active_s", "errors", "unknown",
               "compactions", "refusal events", "cancellation events",
               "energy_j", "not_useful_reasons"]
    keys = ["agent_id", "status", "stop_reason", "turns", "useful_completions",
            "useful_rate", "mean_tpot_ms", "active_s", "errors",
            "unknown_turns", "compactions", "refusal_events",
            "cancellation_events", "energy_j", "not_useful_reasons"]
    out += [_md_row(headers), _md_row(["---"] * len(headers))]
    for r in traj.get("agent_rows") or []:
        out.append(_md_row([_trajectory_missing(r.get(k), "not recorded")
                            for k in keys]))
    out += ["", "### Errors / refusals / cancellations", ""]
    if traj.get("error_rows"):
        out += [_md_row(["kind", "agent", "category", "turn", "status", "reason"]),
                _md_row(["---"] * 6)]
        for r in traj["error_rows"]:
            out.append(_md_row([_trajectory_missing(r.get(k), "not recorded")
                                for k in ("kind", "agent_id", "category", "turn",
                                          "status", "reason")]))
    else:
        out.append(f"*errors/refusals/cancellations: {MISSING} (no matching "
                   "measurement status or event recorded).*")
    out.append("")
    return "\n".join(out)


def _run_verdict(pref, dec, ept, limits) -> str:
    bits = []
    if pref is not None:
        bits.append(f"Prefill {pref:,.1f} tok/s")
    if dec is not None:
        bits.append(f"Decode {dec:,.1f} tok/s")
    if ept is not None:
        bits.append(f"Energie {ept:.4f} J/tok")
    if not bits:
        return "Kein belastbares Headline-Ergebnis in den Rohdaten (ehrlich offen)."
    text = " · ".join(bits)
    if limits:
        text += " — Einschränkung: " + limits[0]
    return text


def _latency_table_rows(ov: dict) -> list[dict]:
    lat = ov.get("latency") if isinstance(ov, dict) else {}
    lat = lat if isinstance(lat, dict) else {}
    rows: list[dict] = []
    for cat, entry in (lat.get("single_stream") or {}).items():
        if not isinstance(entry, dict):
            continue
        e2e = entry.get("e2e") or {}
        ft2t = entry.get("ft2t") or {}
        rows.append({
            "scope": "single", "key": str(cat), "n": entry.get("n"),
            "e2e_p50": e2e.get("p50_ms"), "e2e_p95": e2e.get("p95_ms"),
            "ft2t_p50": ft2t.get("p50_ms"), "ft2t_p95": ft2t.get("p95_ms"),
            "reason": entry.get("reason") or e2e.get("reason")
                      or ft2t.get("reason"),
        })
    for lv, entry in (lat.get("concurrency") or {}).items():
        if not isinstance(entry, dict):
            continue
        e2e = entry.get("e2e") or {}
        ft2t = entry.get("ft2t") or {}
        rows.append({
            "scope": "concurrency", "key": f"C{lv}", "n": e2e.get("n") or ft2t.get("n"),
            "e2e_p50": e2e.get("p50_ms"), "e2e_p95": e2e.get("p95_ms"),
            "ft2t_p50": ft2t.get("p50_ms"), "ft2t_p95": ft2t.get("p95_ms"),
            "reason": entry.get("reason") or e2e.get("reason")
                      or ft2t.get("reason"),
        })
    for key, entry in (lat.get("trajectory") or {}).items():
        if not isinstance(entry, dict):
            continue
        e2e = entry.get("e2e") or {}
        ft2t = entry.get("ft2t") or {}
        rows.append({
            "scope": "trajectory",
            "key": "all (productive)" if key == "all" else str(key),
            "n": entry.get("n") or e2e.get("n") or ft2t.get("n"),
            "e2e_p50": e2e.get("p50_ms"), "e2e_p95": e2e.get("p95_ms"),
            "ft2t_p50": ft2t.get("p50_ms"), "ft2t_p95": ft2t.get("p95_ms"),
            "reason": entry.get("reason") or e2e.get("reason")
                      or ft2t.get("reason"),
        })
    return rows


def _ov_pc_rows(ov: dict) -> list[tuple[str, str]]:
    pc = ov.get("client_pc") if isinstance(ov.get("client_pc"), dict) else {}
    spc = ov.get("server_pc") if isinstance(ov.get("server_pc"), dict) else {}
    ep = ov.get("engine_params") if isinstance(
        ov.get("engine_params"), dict) else {}
    sw = ov.get("swapping") if isinstance(ov.get("swapping"), dict) else {}
    cpu = f"{pc.get('cpu_model', MISSING)} · {_clean(pc.get('cpu_logical'))} logical"
    gpus = pc.get("gpus") or []
    gpu_bits = []
    for g in gpus:
        if not isinstance(g, dict):
            continue
        pl = _num(g.get("power_limit_w"))
        gpu_bits.append(f"{g.get('name', MISSING)}" + (
            f" (Wattlimit {pl:g} W)" if pl is not None else
            f" (Wattlimit {MISSING}: {pc.get('gpu_power_limit_reason', MISSING)})"))
    gpu = " · ".join(gpu_bits) if gpu_bits else MISSING
    load = (_fmt_num(pc.get("cpu_load_mean_1m"), 2)
            if pc.get("cpu_load_mean_1m") is not None
            else f"{MISSING} ({pc.get('cpu_load_reason', MISSING)})")
    swap = (_fmt_num(pc.get("swap_used_gib_mean"), 2, " GiB")
            if pc.get("swap_used_gib_mean") is not None
            else f"{MISSING} ({pc.get('swap_reason', MISSING)})")
    swap_delta = ""
    if pc.get("swap_used_gib_delta") is not None:
        swap_delta = (f" (min {_fmt_num(pc.get('swap_used_gib_min'), 2)} / "
                      f"max {_fmt_num(pc.get('swap_used_gib_max'), 2)} / "
                      f"delta {_fmt_num(pc.get('swap_used_gib_delta'), 2)} GiB)")
    spc_cpu = (f"{spc.get('host', MISSING)} · {spc.get('cpu_model', MISSING)}"
               + (f" · {_clean(spc.get('cpu_logical'))} logical"
                  if spc.get("cpu_logical") is not None else ""))
    spc_gpus = []
    for g in spc.get("gpus") or []:
        if not isinstance(g, dict):
            continue
        bits = [str(g.get("name", MISSING))]
        pl = _num(g.get("power_limit_w"))
        dr = _num(g.get("power_draw_w"))
        bits.append(f"Wattlimit {pl:g} W" if pl is not None
                    else f"Wattlimit {MISSING}")
        if dr is not None:
            bits.append(f"draw {dr:g} W (snapshot)")
        vu, vt = _num(g.get("vram_used_mib")), _num(g.get("vram_total_mib"))
        if vu is not None and vt is not None:
            bits.append(f"VRAM {vu:,.0f}/{vt:,.0f} MiB")
        spc_gpus.append(" / ".join(bits))
    spc_gpu = " · ".join(spc_gpus) if spc_gpus else MISSING
    la = spc.get("loadavg") if isinstance(spc.get("loadavg"), dict) else {}
    spc_load = (" · ".join(f"{k}={_fmt_num(v, 2)}"
                           for k, v in la.items() if _num(v) is not None)
                if any(_num(v) is not None for v in la.values())
                else f"{MISSING} ({spc.get('reason') or 'snapshot loadavg missing'})")
    rows = [
        ("Provider", f"{ov.get('provider', MISSING)}"
         + (f" ({ov['provider_reason']})" if ov.get("provider_reason") else "")),
        ("Modellname", ov.get("model", MISSING)),
        ("BetterBench-Version", f"{ov.get('betterbench_version', MISSING)} @ "
         f"{ov.get('betterbench_revision', MISSING)}"),
        ("Server-PC: Host / CPU", spc_cpu),
        ("Server-PC: GPU / Wattlimit", spc_gpu),
        ("Server-PC: Load (Snapshot 1m/5m/15m)", spc_load),
        ("Client-PC: CPU", cpu),
        ("Client-PC: GPU / Wattlimit", gpu),
        ("Client-PC: Avg Load 1m / CPU %", f"{load} · "
         f"{_fmt_num(pc.get('cpu_pct_mean'), 1, ' %')}"),
        ("Client-PC: Swap belegt (mean/min/max/delta)", swap + swap_delta),
        ("Engine: Worker Pools / Parameter",
         f"pool_workers={_clean(ep.get('pool_workers'))}"
         + (f" ({ep['pool_workers_reason']})" if ep.get("pool_workers_reason") else "")
         + f" · max_running={_clean(ep.get('max_running'))}"
         f" · max_queue={_clean(ep.get('max_queue'))}"
         f" · kv={_clean(ep.get('kv'))}"
         f" · spec_flags={_clean(ep.get('spec_flags'))}"
         f" · ple_io={_clean(ep.get('ple_io'))}"),
        ("Engine: Flags / KV-Caps / Row-Cache",
         f"{_clean(ep.get('engine_flags'))} · KV-Caps={_clean(ep.get('kv_cache_caps'))}"
         f" · row_cache={_clean(ep.get('row_cache'))}"
         f" · cuda_graphs={_clean(ep.get('cuda_graphs'))}"),
        ("Swapping (Client / Server)",
         f"client swap mean={swap}{swap_delta} "
         f"(delta>0 = active growth during run) · server requests_swapped="
         f"{_clean(sw.get('server_requests_swapped'))}"
         + (f" ({sw['server_swap_reason']})" if sw.get("server_swap_reason") else "")),
    ]
    return rows


def render_run_overview_html(model: dict) -> str:
    ov = model.get("overview") or {}
    def row(label, value):
        return f"<tr><td>{_esc(label)}</td><td>{_esc(value)}</td></tr>"
    meta_rows = [
        row("Modell", ov.get("model", MISSING)),
        row("GPU", ov.get("gpu", MISSING)),
        row("Checkpoint", f"{ov.get('checkpoint', MISSING)} · "
                          f"SHA {ov.get('checkpoint_sha', MISSING)}"),
        row("Engine", f"{ov.get('engine', MISSING)} · "
                      f"SHA {ov.get('engine_sha', MISSING)}"),
        row("Getestete PR-Patches", ov.get("patches", MISSING)),
        row("Methode", ov.get("method", MISSING)),
        row("Claim-Typ", f"{ov.get('claim_type', MISSING)} "
                         f"({ov.get('claim_type_reason', 'reason not recorded')})"),
        row("Budget / Grenzen", f"{ov.get('budget_limits', MISSING)}"
                                + (f" ({ov['budget_limits_reason']})"
                                   if ov.get("budget_limits_reason") else "")),
        row("Host / Zeit", f"{ov.get('host', MISSING)} · "
                           f"{ov.get('timestamp', MISSING)}"),
    ]
    meta_rows += [row(k, v) for k, v in _ov_pc_rows(ov)]
    latency_rows = _latency_table_rows(ov)
    if latency_rows:
        lat_html = "".join(
            "<tr>"
            f"<td>{_esc(r['scope'])}</td><td>{_esc(r['key'])}</td>"
            f"<td class=\"num\">{_esc(_clean(r.get('n')))}</td>"
            f"<td class=\"num\">{_esc(_fmt_num(r.get('e2e_p50'), 1))}</td>"
            f"<td class=\"num\">{_esc(_fmt_num(r.get('e2e_p95'), 1))}</td>"
            f"<td class=\"num\">{_esc(_fmt_num(r.get('ft2t_p50'), 1))}</td>"
            f"<td class=\"num\">{_esc(_fmt_num(r.get('ft2t_p95'), 1))}</td>"
            f"<td>{_esc(_clean(r.get('reason')) if r.get('reason') else '—')}</td></tr>"
            for r in latency_rows)
        latency_html = (
            '<div class="tscroll"><table><caption>E2E und FT2T Latenz '
            '(ms, Client, p50/p95 nearest-rank)</caption><thead><tr>'
            '<th>Scope</th><th>Kategorie/Level</th><th>n</th>'
            '<th>E2E p50</th><th>E2E p95</th><th>FT2T p50</th>'
            '<th>FT2T p95</th><th>Reason</th></tr></thead><tbody>'
            + lat_html + "</tbody></table></div>")
    else:
        latency_html = ""
    kpis = [
        ("Prefill tok/s (Headline)", _fmt_num(ov.get("prefill_tps"), 1),
         ov.get("prefill_source", MISSING)),
        ("Decode tok/s", _fmt_num(ov.get("decode_tps"), 1),
         ov.get("decode_source", MISSING)),
        ("Energie / Token", _fmt_num(ov.get("energy_per_token_j"), 4, " J/tok"),
         ov.get("energy_source") or MISSING),
    ]
    cards = "".join(
        f'<div class="b4-kpi"><span class="k">{_esc(k)}</span>'
        f'<strong>{_esc(v)}</strong><small>{_esc(s)}</small></div>'
        for k, v, s in kpis)
    limits = ov.get("limitations") or []
    lim_html = ("<ul>" + "".join(f"<li>{_esc(x)}</li>" for x in limits[:6]) +
                "</ul>") if limits else "<p class=\"note\">Keine bekannte Einschränkung aus den Rohdaten.</p>"
    status = ov.get("data_status") or "gespeicherte Rohdaten"
    status_cls = " synth" if ov.get("synthetic") else ""
    conc = ov.get("concurrency") or {}
    chart = ""
    c1_html = ""
    if len(conc) > 1:
        chart = render_concurrency_svg(
            [{"label": str(ov.get("model") or "Lauf"), "concurrency": conc}],
            height=172, ytick_count=3)
        c1_rows = "".join(
            f"<tr><td>C{_esc(lv)}</td><td class=\"num\">"
            f"{_esc(_fmt_num(val, 1))}</td></tr>"
            for lv, val in sorted(conc.items(), key=lambda kv: float(kv[0])))
        c1_html = ('<div class="tscroll"><table><caption>C1..CX Werte '
                   '(Aggregat tok/s)</caption><thead><tr><th>Level</th>'
                   '<th>Aggregat tok/s</th></tr></thead><tbody>'
                   + c1_rows + "</tbody></table></div>")
    if not chart:
        # OC-V-01b: exactly ONE compact key chart sits directly after the
        # overview KPIs so the first screen stays informative at 1600/1024/
        # 390 px even without a C1..CX series: a compact Wattkurve from the
        # same normalized power model (full curve stays in the power
        # section). No power data -> no fabricated chart.
        pm = model.get("power") or {}
        if pm.get("available") and pm.get("gpus"):
            chart = render_watt_svg(
                [{"label": str(ov.get("model") or "Lauf"), "power": pm}],
                height=172)
    context = (
        f'<p class="decision-context"><strong>Modell:</strong> '
        f'{_esc(ov.get("model", MISSING))} · <strong>GPU:</strong> '
        f'{_esc(ov.get("gpu", MISSING))} · <strong>Engine/Patch:</strong> '
        f'{_esc(ov.get("engine", MISSING))}; '
        f'{_esc(ov.get("patches", MISSING))} · <strong>Methode:</strong> '
        f'{_esc(ov.get("method", MISSING))}</p>'
        f'<p class="decision-context"><strong>Claim-Typ:</strong> '
        f'{_esc(ov.get("claim_type", MISSING))} '
        f'({_esc(ov.get("claim_type_reason", "reason not recorded"))}) · '
        f'<strong>Budget / Grenzen:</strong> '
        f'{_esc(ov.get("budget_limits", MISSING))}'
        + (f' ({_esc(ov["budget_limits_reason"])})'
           if ov.get("budget_limits_reason") else '') + '</p>')
    traj = model.get("trajectory") or {}
    return (
        '<section class="b4 b4-overview">'
        '<h2>Überblick: was wurde gemessen</h2>'
        f'<p class="data-status{status_cls}"><strong>Datenstatus:</strong> '
        f'{_esc(status)}</p>'
        f'<p class="finding b4-verdict">{_esc(ov.get("verdict", MISSING))}</p>'
        + context
        + f'<div class="b4-kpis">{cards}</div>'
        + chart + c1_html
        + _trajectory_category_c_html(traj)
        + latency_html
        + '<div class="tscroll"><table class="kv"><caption>Messgegenstand</caption>'
        '<thead><tr><th>Feld</th><th>Wert</th></tr></thead><tbody>'
        + "".join(meta_rows) + "</tbody></table></div>"
        + _trajectory_recommendation_html(traj)
        + '<div class="b4-limits"><h3>Wichtigste Einschränkungen / Urteil</h3>'
        + lim_html + "</div>"
        + _fairness_html(model.get("fairness"),
                         hide_detail=bool(traj.get("present")))
        + "</section>"
    )


def render_run_overview_md(model: dict) -> str:
    ov = model.get("overview") or {}
    status = ov.get("data_status") or "gespeicherte Rohdaten"
    out = ["## Überblick: was wurde gemessen", "",
           f"**Datenstatus:** {status}", "",
           f"**Urteil / Kurzfassung:** {ov.get('verdict', MISSING)}", "",
           f"**Modell:** {ov.get('model', MISSING)} · **GPU:** {ov.get('gpu', MISSING)} · "
           f"**Engine/Patch:** {ov.get('engine', MISSING)}; {ov.get('patches', MISSING)} · "
           f"**Methode:** {ov.get('method', MISSING)}", "",
           f"**Claim-Typ:** {ov.get('claim_type', MISSING)} "
           f"({ov.get('claim_type_reason', 'reason not recorded')})", "",
           f"**Budget / Grenzen:** {ov.get('budget_limits', MISSING)}"
           + (f" ({ov['budget_limits_reason']})"
              if ov.get("budget_limits_reason") else ""), "",
           "| Headline | Wert | Quelle |", "|---|---:|---|",
           f"| Prefill tok/s (Headline) | {_fmt_num(ov.get('prefill_tps'), 1)} | {ov.get('prefill_source', MISSING)} |",
           f"| Decode tok/s | {_fmt_num(ov.get('decode_tps'), 1)} | {ov.get('decode_source', MISSING)} |",
           f"| Energie / Token | {_fmt_num(ov.get('energy_per_token_j'), 4, ' J/tok')} | {ov.get('energy_source') or MISSING} |"]
    conc = ov.get("concurrency") or {}
    if len(conc) > 1:
        out += ["", "### C1..CX gesamt (Aggregat tok/s)", "",
                "| Level | Aggregat tok/s |", "|---|---:|"]
        for lv, val in sorted(conc.items(), key=lambda kv: float(kv[0])):
            out.append(f"| C{lv} | {_fmt_num(val, 1)} |")
    traj = model.get("trajectory") or {}
    out += _trajectory_category_c_md(traj).splitlines() if traj.get("present") else []
    latency_rows = _latency_table_rows(ov)
    if latency_rows:
        out += ["", "### E2E und FT2T Latenz (ms, Client, p50/p95 nearest-rank)", "",
                "| Scope | Kategorie/Level | n | E2E p50 | E2E p95 | FT2T p50 | FT2T p95 | Reason |",
                "|---|---|---:|---:|---:|---:|---:|---|"]
        for r in latency_rows:
            out.append(
                f"| {_clean(r['scope'])} | {_clean(r['key'])} | "
                f"{_clean(r.get('n'))} | {_fmt_num(r.get('e2e_p50'), 1)} | "
                f"{_fmt_num(r.get('e2e_p95'), 1)} | "
                f"{_fmt_num(r.get('ft2t_p50'), 1)} | "
                f"{_fmt_num(r.get('ft2t_p95'), 1)} | "
                f"{_clean(r.get('reason')) if r.get('reason') else '—'} |")
    out += ["", "| Messgegenstand | Wert |", "|---|---|",
            f"| Modell | {ov.get('model', MISSING)} |",
            f"| GPU | {ov.get('gpu', MISSING)} |",
            f"| Checkpoint | {ov.get('checkpoint', MISSING)} · SHA {ov.get('checkpoint_sha', MISSING)} |",
            f"| Engine | {ov.get('engine', MISSING)} · SHA {ov.get('engine_sha', MISSING)} |",
            f"| Getestete PR-Patches | {ov.get('patches', MISSING)} |",
            f"| Methode | {ov.get('method', MISSING)} |",
            f"| Host / Zeit | {ov.get('host', MISSING)} · {ov.get('timestamp', MISSING)} |"]
    out += [f"| {k} | {v} |" for k, v in _ov_pc_rows(ov)]
    out += _trajectory_recommendation_md(traj).splitlines() if traj.get("present") else []
    limits = ov.get("limitations") or []
    out += ["", "**Wichtigste Einschränkungen / Urteil:**", ""]
    out += [f"- {x}" for x in limits] if limits else ["- Keine bekannte Einschränkung aus den Rohdaten."]
    out.append("")
    fair_md = _fairness_md(model.get("fairness"),
                           hide_detail=bool(traj.get("present")))
    if fair_md:
        out.append(fair_md)
    return "\n".join(out)


def _power_series_rows_from_power(pm: dict, label: str) -> list[tuple]:
    rows = []
    if not isinstance(pm, dict) or not pm.get("available"):
        return rows
    for key, g in (pm.get("gpus") or {}).items():
        for sample in g.get("samples") or []:
            t = _num(sample.get("t_rel_s"))
            w = _num(sample.get("power_w"))
            if t is not None and w is not None:
                rows.append((label, key, t, w))
    return rows


def _power_series_table_html(rows: list[tuple]) -> str:
    if rows:
        ts_rows = "".join(
            f"<tr><td>{_esc(lbl)}</td><td>{_esc(gpu)}</td>"
            f"<td class=\"num\">{t:.1f}</td>"
            f"<td class=\"num\">{w:.1f}</td></tr>"
            for lbl, gpu, t, w in rows)
        return ('<div class="tscroll"><table><caption>Watt-Zeitreihe '
                '(1-Hz, t_rel_s / W)</caption><thead><tr><th>Variante</th>'
                '<th>GPU</th><th>t_rel_s</th><th>Leistung W</th></tr></thead>'
                '<tbody>' + ts_rows + "</tbody></table></div>")
    return f'<p class="note">Watt-Zeitreihe: {MISSING}.</p>'


def _power_series_table_md(rows: list[tuple]) -> str:
    out = ["### Watt-Zeitreihe (1-Hz, t_rel_s / W)", ""]
    if rows:
        out += ["| Variante | GPU | t_rel_s | Leistung W |",
                "|---|---|---:|---:|"]
        for label, gpu, t, w in rows:
            out.append(f"| {label} | {gpu} | {t:.1f} | {w:.1f} |")
    else:
        out.append(f"Keine Watt-Zeitreihe ({MISSING}).")
    out.append("")
    return "\n".join(out)



def _sota_rows(sota: dict) -> list[tuple[str, str]]:
    """One value list shared verbatim by HTML and Markdown."""
    sota = sota if isinstance(sota, dict) else {}
    outcome = sota.get("outcome") or {}
    engine = sota.get("engine_telemetry") or {}
    compaction = sota.get("compaction") or {}
    slo = sota.get("slo") or {}
    energy = sota.get("energy") or {}
    checks = outcome.get("outcome_checks") or {}
    facts = outcome.get("fact_probes") or {}
    rows = [
        ("Outcome pass^k", _fair_num(
            outcome.get("pass_pow_k"), 4, outcome.get("pass_pow_k_reason"))),
        ("pass^k k / Gruppen / all passed / unknown",
         f"{_clean(outcome.get('pass_pow_k_k'))} / "
         f"{_clean(outcome.get('pass_pow_k_groups'))} / "
         f"{_clean(outcome.get('pass_pow_k_all_passed'))} / "
         f"{_clean(outcome.get('pass_pow_k_unknown_groups'))}"),
        ("pass^k Basis", _clean(outcome.get("pass_pow_k_basis"))),
        ("pass^k by k", _clean(outcome.get("pass_pow_k_by_k"))),
        ("Outcome / deklarierte Tasks / Messungen",
         f"passed={_clean(checks.get('passed'))}, "
         f"failed={_clean(checks.get('failed'))}, "
         f"unknown={_clean(checks.get('unknown'))}, "
         f"missing={_clean(checks.get('missing'))}; "
         f"declared_task_keys={_clean(outcome.get('declared_task_keys'))}; "
         f"measurements={_clean(outcome.get('measurements'))}"),
        ("Fact-Probes (getrennte Diagnose)",
         f"with_retained_facts={_clean(facts.get('with_probes'))}, "
         f"probed={_clean(facts.get('probed'))}, "
         f"passed={_clean(facts.get('passed'))}, "
         f"failed={_clean(facts.get('failed'))}, "
         f"unknown={_clean(facts.get('unknown'))}"),
        ("Engine-Telemetrie Quelle",
         _clean(engine.get("source")) + " · engine="
         + _clean(engine.get("engine")) + " · map="
         + _clean(engine.get("engine_metric_map"))),
    ]
    if not engine.get("available"):
        rows.append(("Engine-Telemetrie",
                     f"{MISSING} ({_clean(engine.get('reason'))})"))
    else:
        for key, entry in (engine.get("fields") or {}).items():
            if not isinstance(entry, dict):
                continue
            value = _fair_num(entry.get("value"), 4)
            detail = []
            if entry.get("source"):
                detail.append(f"source={entry['source']}")
            if entry.get("type"):
                detail.append(f"type={entry['type']}")
            if entry.get("value") is None and entry.get("reason"):
                detail.append(f"reason={entry['reason']}")
            rows.append((key, value + (" (" + " · ".join(detail) + ")"
                                        if detail else "")))
    rows += [
        ("Compaction Prefix-Cache total",
         _clean(compaction.get("total"))),
        ("Prefix-Cache pre / post / drop",
         f"{_fair_num(compaction.get('hit_rate_pre'), 4, compaction.get('hit_rate_pre_reason'))} / "
         f"{_fair_num(compaction.get('hit_rate_post'), 4, compaction.get('hit_rate_post_reason'))} / "
         f"{_fair_num(compaction.get('hit_rate_drop'), 4, compaction.get('hit_rate_drop_reason'))}"),
        ("Prefix-Cache drop max",
         _fair_num(compaction.get("hit_rate_drop_max"), 4)),
        ("Compaction Critical-Path Share",
         _fair_num(compaction.get("critical_path_share"), 4,
                   compaction.get("critical_path_share_reason"))),
        ("Critical-Path Basis",
         _clean(compaction.get("critical_path_basis"))),
        ("SLO deklariert / Schwellen",
         f"{_clean(slo.get('declared'))} · {_clean(slo.get('thresholds'))}"),
        ("SLO goodput / s",
         _fair_num(slo.get("goodput_per_s"), 4, slo.get("goodput_reason"))),
        ("SLO attainment %",
         _fair_num(slo.get("attainment_pct"), 2, slo.get("attainment_reason"))),
        ("SLO Turns qualified/evaluated/error/miss/missing-metric",
         f"{_clean(slo.get('qualified_turns'))}/{_clean(slo.get('evaluated_turns'))}/"
         f"{_clean(slo.get('error_turns'))}/{_clean(slo.get('miss_turns'))}/"
         f"{_clean(slo.get('missing_metric_turns'))}"),
        ("SLO by metric", _clean(slo.get("by_metric"))),
        ("SLO Basis / getrennt von",
         f"{_clean(slo.get('basis'))} · separate from "
         f"{_clean(slo.get('separate_from'))}"),
        ("SLO Reason", _clean(slo.get("reason"))),
        ("Gross energy J",
         _fair_num(energy.get("gross_energy_j"), 3,
                   energy.get("gross_energy_reason"))),
        ("Energy / output token J",
         _fair_num(energy.get("energy_per_output_token_j"), 6,
                   energy.get("energy_per_output_token_reason"))),
        ("ISL / OSL Median",
         f"{_fair_num(energy.get('isl_median'), 1, energy.get('isl_median_reason'))} / "
         f"{_fair_num(energy.get('osl_median'), 1, energy.get('osl_median_reason'))}"),
        ("ISL / OSL Distribution",
         f"{_clean(energy.get('isl_distribution'))} · "
         f"{_clean(energy.get('osl_distribution'))}"),
        ("Energy boundary / non-GPU",
         f"{_clean(energy.get('boundary'))} · {_clean(energy.get('non_gpu_energy'))}"),
        ("Non-GPU Caveat", _clean(energy.get("non_gpu_caveat"))),
        ("Energy denominator", _clean(energy.get("denominator"))),
    ]
    pc = sota.get("power_counter") or {}
    if pc.get("present"):
        rows += [
            ("NVML Counter-Delta Energie J",
             _fair_num(pc.get("energy_j"), 3, pc.get("reason"))),
            ("NVML Counter Methode / Coverage / separater Pfad",
             f"{_clean(pc.get('method'))} / "
             f"{_fair_num(pc.get('coverage_fraction'), 3, pc.get('reason'))} / "
             f"separate from {_clean(pc.get('separate_from'))}"),
            ("NVML Counter Serie (n / UUIDs / reset / gaps)",
             f"{_clean(pc.get('n'))} / {_clean(pc.get('gpu_uuids'))} / "
             f"{_clean(pc.get('reset_detected'))} / "
             f"{_clean(pc.get('invalid_counter_gap_count'))}"),
            ("NVML Counter Crosscheck vs 1-Hz Trapez",
             f"comparable={_clean(pc.get('check_comparable'))}, "
             f"counter={_fair_num(pc.get('check_counter_energy_j'), 3)}, "
             f"trapez={_fair_num(pc.get('check_trapezoid_energy_j'), 3)}, "
             f"diff={_fair_num(pc.get('check_absolute_diff_j'), 3)} J / "
             f"{_fair_num(pc.get('check_relative_diff_pct'), 3)} %"
             + (f" ({_clean(pc.get('check_reason'))})"
                if pc.get("check_reason") else "")),
        ]
    return rows


def _sota_compaction_rows(sota: dict) -> list[list[str]]:
    out: list[list[str]] = []
    for row in (sota.get("compaction") or {}).get("rows") or []:
        out.append([
            _clean(row.get("agent_id")), _clean(row.get("turn")),
            _clean(row.get("status")),
            _fair_num(row.get("prefix_cache_hit_rate_pre"), 4,
                      row.get("prefix_cache_hit_rate_pre_reason")),
            _fair_num(row.get("prefix_cache_hit_rate_post"), 4,
                      row.get("prefix_cache_hit_rate_post_reason")),
            _fair_num(row.get("prefix_cache_hit_rate_drop"), 4,
                      row.get("prefix_cache_hit_rate_drop_reason")),
            _fair_num(row.get("compaction_wall_ms"), 1),
            _fair_num(row.get("compaction_critical_path_share"), 4,
                      row.get("compaction_critical_path_share_reason")),
            _clean(row.get("prefix_cache_pre_source")),
            _clean(row.get("prefix_cache_post_source")),
        ])
    return out


_SOTA_COMPACTION_HEADERS = [
    "agent", "turn", "status", "pre hit rate", "post hit rate", "drop",
    "compaction wall ms", "critical-path share", "pre source", "post source",
]


def _sota_html(model: dict) -> str:
    sota = model.get("sota") or {}
    rows = "".join(
        f"<tr><td>{_esc(label)}</td><td>{_esc(value)}</td></tr>"
        for label, value in _sota_rows(sota))
    compaction_rows = _sota_compaction_rows(sota)
    compaction = ""
    if compaction_rows:
        head = "".join(f"<th>{_esc(x)}</th>" for x in _SOTA_COMPACTION_HEADERS)
        compaction = (
            '<details class="chart-data"><summary>Compaction-Rohdaten '
            '(dieselben normalisierten Felder wie Markdown)</summary>'
            '<div class="tscroll"><table><thead><tr>' + head
            + '</tr></thead><tbody>'
            + "".join(_html_row(row) for row in compaction_rows)
            + '</tbody></table></div></details>')
    else:
        compaction = (f'<p class="note">Compaction-Rohdaten: {MISSING} '
                      '(keine Compactions in der normalisierten Zeitreihe).</p>')
    return (
        '<section class="b4 b4-sota"><h2>SOTA: Outcome, Engine, Compaction, SLO, Energie</h2>'
        '<p class="note">Ein normalisiertes Modell aus gemeldeten Producer-Feldern; '
        'fehlende Werte bleiben <code>not supplied</code> mit Reason. Outcome ist '
        'getrennt von Fact-Probes; SLO ist getrennt von useful completions.</p>'
        '<div class="tscroll"><table class="kv"><caption>SOTA-Kurzübersicht</caption>'
        '<thead><tr><th>Feld</th><th>Wert</th></tr></thead><tbody>'
        + rows + '</tbody></table></div>' + compaction + '</section>')


def _sota_md(model: dict) -> str:
    sota = model.get("sota") or {}
    out = ["## SOTA: Outcome, Engine, Compaction, SLO, Energie", "",
           "*Ein normalisiertes Modell aus gemeldeten Producer-Feldern; "
           "fehlende Werte bleiben `not supplied` mit Reason. Outcome ist "
           "getrennt von Fact-Probes; SLO ist getrennt von useful completions.*", "",
           "| Feld | Wert |", "|---|---|"]
    out += [_md_row([label, value]) for label, value in _sota_rows(sota)]
    compaction_rows = _sota_compaction_rows(sota)
    if compaction_rows:
        out += ["", "### Compaction-Rohdaten", "",
                _md_row(_SOTA_COMPACTION_HEADERS),
                _md_row(["---"] * len(_SOTA_COMPACTION_HEADERS))]
        out += [_md_row(row) for row in compaction_rows]
    else:
        out += ["", f"*Compaction-Rohdaten: {MISSING} (keine Compactions "
                    "in der normalisierten Zeitreihe).*"]
    out.append("")
    return "\n".join(out)


def _tele_reason(tele: dict, key: str) -> str | None:
    """Reason for one missing field from missing[] or <field>_reason."""
    for entry in (tele.get("missing") or []):
        if isinstance(entry, dict) and entry.get("field") == key:
            reason = entry.get("reason")
            return str(reason) if reason else None
    reason = tele.get(f"{key}_reason")
    return str(reason) if reason else None


def _tele_cell(tele: dict, key: str, *, fmt=None) -> str:
    """One telemetry table cell: value, or 'not supplied (reason)' (§4.5)."""
    val = (tele.get("kv_taxonomy") or {}).get(key)
    if val is None:
        val = tele.get(key)
    if val is not None:
        return fmt(val) if fmt else _clean(val)
    reason = _tele_reason(tele, key)
    return f"not supplied ({reason})" if reason else "not supplied"


_TELEMETRY_KV_KEYS = (
    "kv_allocated_tokens", "kv_reserved_tokens", "kv_used_tokens",
    "kv_capacity_tokens", "kv_free_tokens", "kv_active_tokens",
    "kv_retained_tokens", "kv_pinned_tokens", "kv_reclaimable_tokens",
    "kv_active_blocks", "kv_retained_blocks", "kv_pinned_blocks",
    "kv_reclaimable_blocks")
_TELEMETRY_BYTE_KEYS = (
    "expert_resident_gpu_bytes", "expert_resident_peer_bytes",
    "expert_resident_ram_bytes", "expert_resident_ssd_bytes",
    "ple_logical_bytes", "ple_allocated_bytes", "ple_mapped_bytes",
    "ple_resident_unique_bytes", "ple_ssd_only_bytes")


def _telemetry_html(model: dict) -> str:
    tele = model.get("telemetry") or {}
    if not isinstance(tele, dict):
        return ""
    parts = ['<section class="b4 b4-telemetry"><h2>Server-Telemetrie (KV / Expert / PLE)</h2>']
    # KV taxonomy
    rows = []
    for key in _TELEMETRY_KV_KEYS:
        rows.append(f"<tr><td>{_esc(key)}</td>"
                    f"<td>{_esc(_tele_cell(tele, key))}</td></tr>")
    # demand
    dhr = tele.get("expert_demand_hit_rate")
    if dhr is not None:
        dhr_cell = _fmt_num(dhr, 4)
    else:
        reason = tele.get("expert_demand_reason")
        dhr_cell = f"not supplied ({reason})" if reason else "not supplied"
    rows.append(f"<tr><td>expert_demand_hit_rate</td><td>{_esc(dhr_cell)}</td></tr>")
    for key in ("expert_lookups_total", "expert_lookups_delta",
                "expert_eligible_lookups_delta"):
        rows.append(f"<tr><td>{_esc(key)}</td>"
                    f"<td>{_esc(_tele_cell(tele, key))}</td></tr>")
    # residency + PLE bytes (same formatting as Markdown)
    for key in _TELEMETRY_BYTE_KEYS:
        rows.append(f"<tr><td>{_esc(key)}</td>"
                    f"<td>{_esc(_tele_cell(tele, key, fmt=_fmt_bytes))}</td></tr>")
    parts.append('<div class="tscroll"><table class="kv"><caption>KV / Expert / PLE</caption>'
                '<thead><tr><th>Feld</th><th>Wert</th></tr></thead><tbody>'
                + "".join(rows) + "</tbody></table></div>")
    # events
    evs = tele.get("events") or []
    if evs:
        ev_rows = []
        for ev in evs:
            if not isinstance(ev, dict):
                continue
            ev_rows.append(
                f"<tr><td>{_esc(_clean(ev.get('event_id')))}</td>"
                f"<td>{_esc(_clean(ev.get('kind')))}</td>"
                f"<td>{_esc(_clean(ev.get('started_ns')))}</td>"
                f"<td>{_esc(_clean(ev.get('ended_ns')))}</td>"
                f"<td>{_esc(_clean(ev.get('duration_ms')))}</td>"
                f"<td>{_esc(_clean(ev.get('before_used')))}</td>"
                f"<td>{_esc(_clean(ev.get('after_used')))}</td>"
                f"<td>{_esc(_clean(ev.get('reason')))}</td>"
                f"<td>{_esc(_clean(ev.get('source')))}</td></tr>")
        parts.append('<div class="tscroll"><table><caption>Lifecycle events</caption>'
                    '<thead><tr><th>event_id</th><th>kind</th><th>started_ns</th>'
                    '<th>ended_ns</th><th>duration_ms</th><th>before_used</th>'
                    '<th>after_used</th><th>reason</th><th>source</th></tr></thead>'
                    '<tbody>' + "".join(ev_rows) + "</tbody></table></div>")
    else:
        reason = tele.get("events_reason")
        detail = _esc(reason) if reason else "keine serverseitigen Lifecycle-Events"
        parts.append(f'<p class="note">events: not supplied ({detail}).</p>')
    parts.append("</section>")
    return "\n".join(parts)


def _telemetry_md(model: dict) -> str:
    tele = model.get("telemetry") or {}
    if not isinstance(tele, dict):
        return ""
    out = ["### Server-Telemetrie (KV / Expert / PLE)", ""]
    out += ["| Feld | Wert |", "|---|---|"]
    for key in _TELEMETRY_KV_KEYS:
        out.append(f"| {key} | {_tele_cell(tele, key)} |")
    dhr = tele.get("expert_demand_hit_rate")
    if dhr is not None:
        dhr_cell = _fmt_num(dhr, 4)
    else:
        reason = tele.get("expert_demand_reason")
        dhr_cell = f"not supplied ({reason})" if reason else "not supplied"
    out.append(f"| expert_demand_hit_rate | {dhr_cell} |")
    for key in ("expert_lookups_total", "expert_lookups_delta",
                "expert_eligible_lookups_delta"):
        out.append(f"| {key} | {_tele_cell(tele, key)} |")
    for key in _TELEMETRY_BYTE_KEYS:
        out.append(f"| {key} | {_tele_cell(tele, key, fmt=_fmt_bytes)} |")
    evs = tele.get("events") or []
    if evs:
        out += ["", "| event_id | kind | started_ns | ended_ns | duration_ms | before_used | after_used | reason | source |",
                "|---|---|---:|---:|---:|---:|---:|---|---|"]
        for ev in evs:
            if not isinstance(ev, dict):
                continue
            out.append("| " + " | ".join(
                _clean(ev.get(k)) for k in ("event_id", "kind", "started_ns",
                                            "ended_ns", "duration_ms",
                                            "before_used", "after_used",
                                            "reason", "source")) + " |")
    else:
        reason = tele.get("events_reason")
        detail = reason or "keine serverseitigen Lifecycle-Events"
        out += ["", f"events: not supplied ({detail})"]
    out.append("")
    return "\n".join(out)


def render_run_b4_html(results: dict, provenance: dict | None = None) -> str:
    """Combined owner-fields + power/energy HTML section (details area)."""
    model = build_run_b4(results, provenance)
    pm = model["power"]
    single_label = str((model.get("overview") or {}).get("model") or "Lauf")
    traj = model.get("trajectory") or {}
    parts = []
    if traj.get("present"):
        parts.append(_trajectory_details_html(traj))
    else:
        parts.append(owner_fields_html(model))
    parts.append(_telemetry_html(model))
    parts.append(_sota_html(model))
    parts.append('<section class="b4 b4-power"><h2>Leistung, Wattkurve und Energie</h2>')
    if pm.get("available") and pm.get("gpus"):
        parts.append(render_watt_svg([{"label": single_label, "power": pm}]))
        gif_parts = animated_watt_gif_parts(
            [{"label": single_label, "power": pm}])
        if gif_parts:
            parts.append(_gif_figure_html(
                "bb-gif-watt-single", "Animierte Wattkurve (Playhead über die Zeit)",
                "Animierte Wattkurve je GPU mit Playhead; erster Frame zeigt alle Kurven",
                gif_parts, "Die statische SVG-Kurve und die Tabelle enthalten "
                "dieselben Werte."))
    else:
        parts.append(f'<p class="note">Wattkurve: {MISSING} '
                     f'({_esc(pm.get("reason") or "kein Power-Log geliefert")}).</p>')
    parts.append(_power_series_table_html(
        _power_series_rows_from_power(pm, single_label)))
    parts.append(energy_table_html(model))
    parts.append("</section>")
    if traj.get("present"):
        parts.append(owner_fields_html(model))
    return "\n".join(parts)


def render_run_b4_markdown(results: dict, provenance: dict | None = None) -> str:
    model = build_run_b4(results, provenance)
    out = render_run_overview_md(model)
    traj = model.get("trajectory") or {}
    if traj.get("present"):
        out += "\n" + _trajectory_details_md(traj)
    else:
        out += "\n" + owner_fields_md(model)
    out += "\n" + _telemetry_md(model)
    out += "\n" + _sota_md(model)
    pm = model["power"]
    out += "\n### Leistung, Wattkurve und Energie\n\n"
    if pm.get("available"):
        for key, g in pm["gpus"].items():
            out += (f"- **Wattkurve {key}**: n={g['n']}, letzte Probe "
                    f"{g['last_w']:.1f} W, Peak {g['peak_w']:.1f} W, Mittel "
                    f"{g['mean_w']:.1f} W\n")
    else:
        out += f"- Wattkurve: {MISSING} ({pm.get('reason')})\n"
    single_label = str((model.get("overview") or {}).get("model") or "Lauf")
    out += "\n" + _power_series_table_md(
        _power_series_rows_from_power(pm, single_label))
    out += "\n" + energy_table_md(model)
    if traj.get("present"):
        out += "\n" + owner_fields_md(model)
    return out


# --------------------------------------------------------------------------- #
# Additive CSV sidecars projected from the same normalized report model
# --------------------------------------------------------------------------- #
def _csv_value(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    if (isinstance(value, float) and value.is_integer()
            and abs(value) < 1e16):
        return str(int(value))
    return str(value)


def _measurement_reason(measurement: dict, key: str,
                        fallback: str = "not recorded") -> str:
    explicit = measurement.get(f"{key}_reason")
    if explicit not in (None, ""):
        return str(explicit)
    for entry in measurement.get("missing") or []:
        if isinstance(entry, dict) and entry.get("field") == key:
            reason = entry.get("reason")
            if reason not in (None, ""):
                return str(reason)
    return fallback


def _csv_rows_to_text(rows: list[dict], columns: list[str]) -> str:
    import io
    out = io.StringIO(newline="")
    writer = csv.DictWriter(out, fieldnames=columns, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue()


def build_csv_sidecars(doc: dict, *, model: dict | None = None) -> dict[str, str]:
    """Project ``measurements.csv`` and ``rollups.csv`` without remeasuring.

    The input document is the sole source. Nullable fields are emitted empty
    and paired with an explicit ``*_reason`` column; no zero is substituted.
    """
    doc = doc if isinstance(doc, dict) else {}
    model = model if isinstance(model, dict) else build_run_b4(doc)
    root, nested = _trajectory_measurement_list(doc)
    measurements = root if root else nested
    measurement_columns = [
        "source_index", "agent_id", "session_id", "cycle", "block", "block_id",
        "category", "stage", "turn", "kind", "status", "prompt_tokens",
        "prompt_tokens_reason", "completion_tokens", "completion_tokens_reason",
        "wall_ms", "wall_ms_reason", "ttft_ms", "ttft_ms_reason",
        "decode_tps", "decode_tps_reason", "prefill_tps", "prefill_tps_reason",
        "energy_per_token_j", "energy_per_token_j_reason", "useful_turn",
        "useful_turn_reason", "quality_verified", "quality_verified_reason",
        "excluded_from_aggregates", "excluded_reason", "terminal_status",
        "terminal_status_reason", "empty_response_reason", "telemetry_status",
        "telemetry_reason", "kv_used_tokens", "kv_used_tokens_reason",
        "kv_capacity_tokens", "kv_capacity_tokens_reason",
        "kv_free_tokens", "kv_free_tokens_reason",
        "expert_demand_hit_rate", "expert_demand_hit_rate_reason",
    ]
    measurement_rows: list[dict] = []
    for idx, m in enumerate(measurements):
        tele = m.get("telemetry") if isinstance(m.get("telemetry"), dict) else {}
        row = {"source_index": idx}
        for key in ("agent_id", "session_id", "cycle", "block", "block_id",
                    "category", "stage", "turn", "kind", "status",
                    "excluded_from_aggregates", "excluded_reason",
                    "terminal_status", "empty_response_reason"):
            row[key] = _csv_value(m.get(key))
        for key in ("prompt_tokens", "completion_tokens", "wall_ms", "ttft_ms",
                    "decode_tps", "prefill_tps", "energy_per_token_j"):
            value = _num(m.get(key))
            row[key] = _csv_value(value)
            row[f"{key}_reason"] = ("" if value is not None else
                                    _measurement_reason(m, key))
        for key in ("useful_turn", "quality_verified"):
            value = m.get(key)
            row[key] = _csv_value(value)
            row[f"{key}_reason"] = ("" if value is not None else
                                    _measurement_reason(m, key))
        row["telemetry_status"] = _csv_value(tele.get("status"))
        row["telemetry_reason"] = _csv_value(tele.get("reason"))
        for key in ("kv_used_tokens", "kv_capacity_tokens", "kv_free_tokens",
                    "expert_demand_hit_rate"):
            value = _num(tele.get(key))
            row[key] = _csv_value(value)
            row[f"{key}_reason"] = ("" if value is not None else
                                    _measurement_reason(tele, key,
                                                        "telemetry not recorded"))
        measurement_rows.append(row)

    traj = model.get("trajectory") or {}
    fair = model.get("fairness") or {}
    rollup_columns = [
        "scope", "key", "turns", "turns_reason", "productive_turns",
        "productive_turns_reason", "compaction_turns",
        "compaction_turns_reason", "ok_turns", "ok_turns_reason", "errors",
        "errors_reason", "unknown_turns", "unknown_turns_reason", "unknown",
        "unknown_reason", "useful_completions",
        "useful_completions_reason", "productive_completion_tokens",
        "productive_completion_tokens_reason", "mean_prompt_tokens",
        "mean_prompt_tokens_reason", "wall_ms_median", "wall_ms_median_reason",
        "ttft_ms_median", "ttft_ms_median_reason", "total", "total_reason",
        "useful_rate", "useful_rate_reason", "mean_tpot_ms",
        "mean_tpot_ms_reason", "active_s", "active_s_reason",
        "compactions", "compactions_reason", "refusal_events",
        "refusal_events_reason", "cancellation_events",
        "cancellation_events_reason", "energy_j", "energy_j_reason",
        "status", "status_reason", "stop_reason", "stop_reason_reason",
        "not_useful_reasons", "not_useful_reasons_reason", "source_reason",
    ]
    rollup_rows: list[dict] = []

    def add_rollup(scope: str, key: str, raw: dict, roll: dict | None,
                   source_reason: str | None = None) -> None:
        row = {"scope": scope, "key": key}
        for field in ("turns", "productive_turns", "compaction_turns", "ok_turns",
                      "errors", "unknown_turns", "unknown", "useful_completions",
                      "productive_completion_tokens", "mean_prompt_tokens",
                      "wall_ms_median", "ttft_ms_median", "useful_rate",
                      "mean_tpot_ms", "active_s", "compactions",
                      "refusal_events", "cancellation_events", "energy_j"):
            candidate = raw.get(field)
            if candidate is None and isinstance(roll, dict):
                candidate = roll.get(field)
            if candidate is None and field == "unknown_turns":
                candidate = raw.get("unknown")
            value = _num(candidate)
            row[field] = _csv_value(value)
            row[f"{field}_reason"] = ("" if value is not None else
                                      (source_reason or "rollup value not recorded"))
        total = _num(raw.get("total"))
        row["total"] = _csv_value(total)
        row["total_reason"] = "" if total is not None else "not recorded"
        for field in ("status", "stop_reason", "not_useful_reasons"):
            value = raw.get(field)
            if value is None and isinstance(roll, dict):
                value = roll.get(field)
            row[field] = _csv_value(value)
            row[f"{field}_reason"] = ("" if value not in (None, "") else
                                      (source_reason or "rollup value not recorded"))
        row["source_reason"] = source_reason or ""
        rollup_rows.append(row)

    for row in traj.get("category_rows") or []:
        add_rollup("category", str(row.get("key")), row.get("raw") or {},
                   row.get("rollup"), traj.get("rollup_reason"))
    for row in traj.get("block_rows") or []:
        add_rollup("block", str(row.get("key")), row.get("raw") or {},
                   row.get("rollup"), traj.get("rollup_reason"))
    for row in traj.get("c_rows") or []:
        add_rollup("concurrency", str(row.get("key")), row.get("raw") or {},
                   row.get("rollup"), traj.get("rollup_reason"))
    prod_ms = [m for m in measurements
               if isinstance(m, dict) and m.get("kind") == "productive"]
    ok_ms = [m for m in prod_ms if m.get("status") == "ok"]
    prompt_vals = [v for v in (_num(m.get("prompt_tokens")) for m in prod_ms)
                   if v is not None]
    wall_vals = [v for v in (_num(m.get("wall_ms")) for m in measurements
                             if isinstance(m, dict)) if v is not None]
    ttft_vals = [v for v in (_num(m.get("ttft_ms")) for m in measurements
                             if isinstance(m, dict)) if v is not None]
    run_events = [e for e in (doc.get("events") or []) if isinstance(e, dict)]
    den = fair.get("denominators") if isinstance(fair.get("denominators"), dict) else {}
    unknown_turns = den.get("unknown_turns_count")
    if unknown_turns is None:
        unknown_turns = sum(1 for m in measurements
                            if isinstance(m, dict)
                            and m.get("status") == "unknown")
    compactions_count = sum(
        len(s.get("compactions") or []) for s in (doc.get("sessions") or [])
        if isinstance(s, dict))
    overall = {
        "turns": len(measurements), "productive_turns": fair.get("productive_turns"),
        "compaction_turns": fair.get("compaction_turns"),
        "ok_turns": len(ok_ms),
        "errors": sum(1 for m in measurements
                      if isinstance(m, dict) and m.get("status") == "error"),
        "unknown_turns": unknown_turns,
        "unknown": sum(1 for m in measurements
                       if isinstance(m, dict) and m.get("status") == "unknown"),
        "useful_completions": fair.get("useful_completions_total"),
        "productive_completion_tokens": fair.get("productive_completion_tokens"),
        "mean_prompt_tokens": (sum(prompt_vals) / len(prompt_vals)
                               if prompt_vals else None),
        "wall_ms_median": (statistics.median(wall_vals) if wall_vals else None),
        "ttft_ms_median": (statistics.median(ttft_vals) if ttft_vals else None),
        "total": len(measurements),
        "useful_rate": fair.get("useful_completions_per_s"),
        "mean_tpot_ms": None, "active_s": None,
        "compactions": compactions_count,
        "refusal_events": sum(1 for e in run_events
                              if e.get("event") == "refusal"),
        "cancellation_events": sum(1 for e in run_events
                                   if e.get("event") == "cancellation_observed"),
        "energy_j": fair.get("energy_j"),
    }
    add_rollup("overall", "run", overall, {},
               traj.get("rollup_reason") or "overall run rollup")

    for row in traj.get("agent_rows") or []:
        raw = dict(row)
        raw.setdefault("unknown_turns", raw.get("unknown_turns"))
        raw.setdefault("compactions", raw.get("compactions"))
        raw.setdefault("refusal_events", raw.get("refusal_events"))
        raw.setdefault("cancellation_events", raw.get("cancellation_events"))
        add_rollup("agent", str(row.get("agent_id") or MISSING), raw, {},
                   "agent rollup from normalized fairness/trajectory model")
        out = rollup_rows[-1]
        for key in ("status", "stop_reason", "not_useful_reasons"):
            out[key] = _csv_value(row.get(key))
            out[f"{key}_reason"] = ("" if row.get(key) not in (None, "")
                                    else "agent rollup not recorded")

    return {
        "measurements.csv": _csv_rows_to_text(measurement_rows,
                                               measurement_columns),
        "rollups.csv": _csv_rows_to_text(rollup_rows, rollup_columns),
    }


def write_csv_sidecars(doc: dict, out_dir: str | Path,
                       *, model: dict | None = None) -> list[Path]:
    """Write both additive CSV files and return their paths."""
    directory = Path(out_dir)
    directory.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for name, text in build_csv_sidecars(doc, model=model).items():
        path = directory / name
        _atomic_write_csv(path, text)
        paths.append(path)
    return paths


def _atomic_write_csv(path: Path, text: str) -> None:
    import os
    import secrets
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{secrets.token_hex(8)}.tmp")
    try:
        tmp.write_text(text, encoding="utf-8", newline="")
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


# --------------------------------------------------------------------------- #
# Multi-run extraction and comparison (ABBA diff, C1..CX, watt, Pareto)
# --------------------------------------------------------------------------- #
def _median(vals: list[float]) -> float | None:
    return statistics.median(vals) if vals else None


def _headline_prefill(doc: dict) -> tuple[float | None, str]:
    explicit = _num(doc.get("prefill_tps"))
    if explicit is not None:
        return explicit, "explicit prefill_tps"
    prefill = doc.get("prefill")
    if isinstance(prefill, list) and prefill:
        live = [d for d in prefill if isinstance(d, dict) and not d.get("skipped")]
        live.sort(key=lambda d: _num(d.get("target_depth")) or 0)
        for d in reversed(live):
            from .report import prefill_rows
            rows = prefill_rows({"prefill": [d]})
            if rows and rows[0].get("pp_med") is not None:
                return float(rows[0]["pp_med"]), f"prefill median @ {rows[0]['target_depth']}"
    meas = doc.get("measurements")
    if isinstance(meas, list) and meas:
        rates = []
        for m in meas:
            if not isinstance(m, dict):
                continue
            for key in ("prefill_tps", "incremental_prefill_tps"):
                v = _num(m.get(key))
                if v is not None:
                    rates.append(v)
        if rates:
            return _median(rates), "smart-run prefill rate median"
        timing_rates = []
        for m in meas:
            t = m.get("timings") if isinstance(m, dict) else None
            if isinstance(t, dict):
                v = _num(t.get("prompt_per_second"))
                if v is not None:
                    timing_rates.append(v)
        if timing_rates:
            return _median(timing_rates), "timings.prompt_per_second median"
    # Fallback: client TTFT-based single-stream prefill rate.
    single = doc.get("single_stream")
    if isinstance(single, dict):
        rates = []
        for recs in single.values():
            for r in recs or []:
                if isinstance(r, dict) and r.get("ok"):
                    v = _num(r.get("pp_tps"))
                    if v is not None:
                        rates.append(v)
        if rates:
            return _median(rates), "single_stream pp_tps median (client TTFT)"
    return None, MISSING


def _headline_decode(doc: dict) -> tuple[float | None, str]:
    explicit = _num(doc.get("decode_tps"))
    if explicit is not None:
        return explicit, "explicit decode_tps"
    single = doc.get("single_stream")
    if isinstance(single, dict) and single:
        from .report import single_rows
        rows = single_rows(doc)
        vals = [r.get("decode_weighted") for r in rows
                if r.get("decode_weighted") is not None]
        if vals:
            total_runs = sum(r.get("runs") or 0 for r in rows)
            if total_runs:
                weighted = sum((r["decode_weighted"] * (r.get("runs") or 0))
                               for r in rows if r.get("decode_weighted") is not None)
                return weighted / total_runs, "single-stream token-weighted decode"
            return sum(vals) / len(vals), "single-stream decode weighted"
        vals = []
        for recs in single.values():
            for r in recs or []:
                if isinstance(r, dict) and r.get("ok"):
                    v = _num(r.get("decode_tps"))
                    if v is not None:
                        vals.append(v)
        if vals:
            return _median(vals), "single_stream decode median"
    meas = doc.get("measurements")
    if isinstance(meas, list) and meas:
        vals = []
        for m in meas:
            if not isinstance(m, dict):
                continue
            v = _num(m.get("decode_tps"))
            if v is None and isinstance(m.get("timings"), dict):
                t = m["timings"]
                pn = _num(t.get("predicted_n"))
                pm = _num(t.get("predicted_ms"))
                if pn is not None and pm and pm > 0:
                    v = pn / pm * 1000.0
            if v is not None:
                vals.append(v)
        if vals:
            return _median(vals), "smart-run decode median"
    blocks = doc.get("blocks")
    if isinstance(blocks, list) and blocks:
        vals = [_num(b.get("decode_tps_med")) for b in blocks
                if isinstance(b, dict) and _num(b.get("decode_tps_med")) is not None]
        if vals:
            return _median(vals), "abba block decode median"
    return None, MISSING


def _concurrency_series(doc: dict) -> dict[str, float]:
    out: dict[str, float] = {}
    explicit = doc.get("concurrency_tps")
    if isinstance(explicit, dict):
        for level, val in explicit.items():
            v = _num(val)
            if v is not None:
                out[str(level)] = v
    rows = doc.get("concurrency")
    if isinstance(rows, list):
        for row in rows:
            if not isinstance(row, dict):
                continue
            level = row.get("level")
            if level is None:
                continue
            v = _num(row.get("aggregate_tps"))
            if v is None:
                v = _num(row.get("aggregate_decode_tps"))
            if v is not None:
                out.setdefault(str(level), v)
    return out


def extract_run(doc: dict, *, label: str | None = None,
                provenance: dict | None = None,
                source_path: str | None = None) -> dict:
    """Extract one variant/arm record from raw report JSON (+ provenance)."""
    doc = doc if isinstance(doc, dict) else {}
    prov = provenance if isinstance(provenance, dict) else None
    env = doc.get("env") if isinstance(doc.get("env"), dict) else {}
    run_id = doc.get("run_id") or env.get("run_id")
    arm = doc.get("arm") or doc.get("side")
    lbl = label or doc.get("label") or arm or run_id
    if not lbl:
        stem = Path(source_path).stem if source_path else "run"
        lbl = stem
    # Pull power_series from sibling raw CSV if absent in the JSON.
    ps = power_from_raw_csv(doc, Path(source_path).parent if source_path else None)
    work_doc = doc
    if ps is not None and not isinstance(doc.get("power_series"), dict):
        work_doc = dict(doc)
        work_doc["power_series"] = ps
    pm = power_model(work_doc)
    erows = energy_rows(work_doc)
    energy_by_stage = {r["stage"]: r["energy_per_token_j"] for r in erows
                       if r.get("scope") == "stage" and
                       r.get("energy_per_token_j") is not None}
    # Explicit synthetic fields override extraction for raw-data tests.
    pref, pref_src = _headline_prefill(doc)
    if pref is None:
        pref = _num(doc.get("headline_prefill_tps"))
    dec, dec_src = _headline_decode(doc)
    if dec is None:
        dec = _num(doc.get("headline_decode_tps"))
    explicit_e = doc.get("energy_per_token_j")
    if isinstance(explicit_e, dict):
        for k, v in explicit_e.items():
            nv = _num(v)
            if nv is not None:
                energy_by_stage.setdefault(str(k), nv)
    elif _num(explicit_e) is not None:
        energy_by_stage.setdefault("total", _num(explicit_e))
    sv = server_values(doc, prov)
    ck = prov.get("comment_keys") if prov and isinstance(prov.get("comment_keys"), dict) else {}
    meta = {
        "engine": _clean(sv.get("binary_version")),
        "patch": _patches(sv, doc, prov),
        "gpu": _clean(sv.get("gpu0")) if _clean(sv.get("gpu0")) != MISSING else
               next((str(g.get("name")) for g in _gpu_list(sv)
                     if g.get("name")), MISSING),
        "peer": _clean(sv.get("gpu_mode")),
        "model": _clean(env.get("model")),
        "host": _clean(sv.get("host")),
        "run_id": run_id or ck.get("commit") or MISSING,
        "branch": _clean(sv.get("branch") or ck.get("branch")),
    }
    # Smart-run stages for Pareto/ABBA when no power_energy is stored yet.
    if not energy_by_stage and isinstance(doc.get("measurements"), list):
        # Keep honest: only use an explicit per-stage energy/token field.
        for m in doc["measurements"]:
            if not isinstance(m, dict):
                continue
            stage = m.get("stage")
            v = _num(m.get("energy_per_token_j"))
            if stage is not None and v is not None:
                energy_by_stage[str(stage)] = v
    total_ept, total_src = total_energy_per_token(erows)
    if total_ept is None and energy_by_stage:
        vals = [v for v in energy_by_stage.values() if v is not None]
        if vals:
            total_ept = sum(vals) / len(vals)
            total_src = "mean of stage energy/token"
    b4_model = build_run_b4(work_doc, prov)
    peer = b4_model["peer"]
    return {
        "label": str(lbl),
        "source_path": source_path,
        "arm": _arm_of(str(lbl), arm),
        "prefill_tps": pref,
        "prefill_source": pref_src,
        "decode_tps": dec,
        "decode_source": dec_src,
        "energy_by_stage": energy_by_stage,
        "energy_per_token_j": total_ept,
        "energy_per_token_source": total_src,
        "energy_rows": erows,
        "power": pm,
        "concurrency": _concurrency_series(doc),
        "server": sv,
        "meta": meta,
        "peer": peer,
        "peer_group_id": peer["peer_group_id"],
        "peer_group_agg_output_tps": peer["peer_group_agg_output_tps"],
        "peer_group_common_wall_ms": peer["peer_group_common_wall_ms"],
        "missing": peer["missing"],
        "model": b4_model,
    }


def _arm_of(label: str, explicit: Any = None) -> str | None:
    if isinstance(explicit, str):
        m = explicit.strip().upper()
        if m.startswith(("A", "B")):
            return m[0]
    text = label.strip().upper()
    if text and text[0] in ("A", "B") and (
            len(text) == 1 or text[1].isdigit() or text[1] in ("_", "-", " ")):
        return text[0]
    if text in ("A", "B"):
        return text
    return None


def load_run_file(path: str | Path, label: str | None = None) -> dict:
    """Load a run directory or JSON file into an extracted run record."""
    p = Path(path)
    if p.is_dir() and label is None:
        label = p.name
    if p.is_dir():
        for name in ("report.json", "smart-run.json", "results.json"):
            if (p / name).is_file():
                p = p / name
                break
        else:
            raise FileNotFoundError(f"no report.json/smart-run.json/results.json in {path}")
    doc = json.loads(p.read_text(encoding="utf-8"))
    prov = load_provenance(str(p))
    return extract_run(doc, label=label, provenance=prov, source_path=str(p))


def _records_from(runs: list) -> list[dict]:
    out = []
    for i, item in enumerate(runs):
        if isinstance(item, (str, Path)):
            out.append(load_run_file(item))
        elif isinstance(item, dict) and "model" in item and "owner_fields" in item.get("model", {}):
            out.append(item)
        elif isinstance(item, dict):
            # Raw results dict: allow label override inside the dict.
            lbl = item.get("label") or item.get("arm")
            out.append(extract_run(item, label=lbl))
        else:
            raise TypeError(f"unsupported run input {type(item).__name__}")
    return out


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def _abba_metric_row(metric: str, label: str, higher_better: bool,
                     a_vals: list[float], b_vals: list[float]) -> dict:
    mean_a = _mean(a_vals)
    mean_b = _mean(b_vals)
    delta = (mean_b - mean_a) if mean_a is not None and mean_b is not None else None
    pct = (delta / abs(mean_a) * 100.0
           if delta is not None and mean_a not in (None, 0) else None)
    return {
        "metric": metric, "label": label, "higher_is_better": higher_better,
        "n_a": len(a_vals), "n_b": len(b_vals),
        "mean_a": mean_a, "mean_b": mean_b,
        "delta_abs": delta, "delta_pct": pct, "values_a": a_vals,
        "values_b": b_vals,
        "n_complete_cycles": 0,
        "ci_low_pct": None, "ci_high_pct": None,
        "ci_half_width_pct": None, "noise_floor_pct": None,
        "paired_verdict": "inconclusive",
        "stats_reason": "not a strict ABBA cycle; no paired CI computed",
    }


def _abba_cycle_value(cycle: list[dict], label: str, getter) -> float | None:
    rec = next((r for r in cycle if str(r.get("label")) == label), None)
    return None if rec is None else getter(rec)


def _abba_paired_row(metric: str, label: str, higher_better: bool,
                     cycles: list[list[dict]], getter) -> dict:
    """Strict cycle-paired B-A row with 95% CI and within-arm noise floor.

    Each complete ``A1,B1,B2,A2`` cycle contributes one paired observation:
    the within-cycle arm mean is only the pair's summary; it is never a
    fallback across incomplete cycles. Missing metric values withhold the CI.
    """
    a_by_cycle: list[float] = []
    b_by_cycle: list[float] = []
    complete = True
    for cycle in cycles:
        vals = {name: _abba_cycle_value(cycle, name, getter)
                for name in ("A1", "B1", "B2", "A2")}
        if any(vals[name] is None for name in ("A1", "B1", "B2", "A2")):
            complete = False
            continue
        a_by_cycle.append((vals["A1"] + vals["A2"]) / 2.0)
        b_by_cycle.append((vals["B1"] + vals["B2"]) / 2.0)
    a_vals = [getter(rec) for cycle in cycles for rec in (cycle[0], cycle[3])
              if getter(rec) is not None]
    b_vals = [getter(rec) for cycle in cycles for rec in (cycle[1], cycle[2])
              if getter(rec) is not None]
    row = _abba_metric_row(metric, label, higher_better, a_vals, b_vals)
    row["n_complete_cycles"] = len(a_by_cycle)
    if not complete:
        row.update({
            "n_a": len(a_vals), "n_b": len(b_vals),
            "mean_a": None, "mean_b": None,
            "delta_abs": None, "delta_pct": None,
            "ci_low_pct": None, "ci_high_pct": None,
            "ci_half_width_pct": None, "noise_floor_pct": None,
            "paired_verdict": "inconclusive",
            "stats_reason": ("metric missing in at least one complete "
                             "A1,B1,B2,A2 cycle; no partial mean fallback"),
        })
        return row
    if len(a_by_cycle) < 2:
        row["stats_reason"] = (f"only {len(a_by_cycle)} complete cycle(s); "
                               "at least 2 are required for a 95% CI")
        return row
    paired = paired_compare(a_by_cycle, b_by_cycle, metric=metric,
                            conf=0.95, higher_is_better=higher_better)
    row["ci_low_pct"] = paired.ci_low_pct
    row["ci_high_pct"] = paired.ci_high_pct
    row["ci_half_width_pct"] = (paired.ci_high_pct - paired.ci_low_pct) / 2.0
    noise_terms: list[float] = []
    for first, second in (("A1", "A2"), ("B1", "B2")):
        arm_values = [_abba_cycle_value(c, first, getter) for c in cycles]
        arm_values += [_abba_cycle_value(c, second, getter) for c in cycles]
        arm_mean = _mean([v for v in arm_values if v is not None])
        drifts = [abs(_abba_cycle_value(c, first, getter)
                      - _abba_cycle_value(c, second, getter))
                  for c in cycles]
        drifts = [d for d in drifts if d is not None]
        if arm_mean not in (None, 0) and drifts:
            noise_terms.append(max(drifts) / abs(arm_mean) * 100.0)
    row["noise_floor_pct"] = max(noise_terms) if noise_terms else None
    if row["noise_floor_pct"] is None:
        row["stats_reason"] = "within-arm noise floor denominator is zero"
        return row
    if not paired.significant:
        row["paired_verdict"] = "inconclusive"
        row["stats_reason"] = ("95% CI straddles 0; B-A difference is not "
                               "distinguishable from paired noise")
        return row
    if row["ci_half_width_pct"] > row["noise_floor_pct"]:
        row["paired_verdict"] = "inconclusive"
        row["stats_reason"] = (f"95% CI half-width {row['ci_half_width_pct']:.2f}% "
                               f"exceeds within-arm noise floor "
                               f"{row['noise_floor_pct']:.2f}%")
        return row
    row["paired_verdict"] = "supported"
    row["stats_reason"] = ("95% CI excludes 0 and its spread does not exceed "
                           "the within-arm noise floor")
    return row


_ABBA_CYCLE = ("A1", "B1", "B2", "A2")


def _abba_none(reason: str) -> dict:
    """Strict ABBA failure: null rows plus one specific reason."""
    return {"baseline": MISSING, "candidate": MISSING, "rows": [],
            "mode": "none", "groups": {}, "reason": reason}


def build_abba_diff(records: list[dict]) -> dict:
    """ABBA/variant diff table B - A for prefill, decode and energy/token.

    Strict ABBA requires exact cycle slices of four in the order A1, B1,
    B2, A2 and matched corpus/config/hardware/block identity across all
    records (arm identity differs by definition and is not an identity key).
    A missing member, an order mismatch or an identity mismatch yields
    mode="none" with null rows and a specific reason — never an unweighted
    mean fallback.
    """
    if not records:
        return _abba_none("no run records supplied")
    labels = [str(r.get("label") or "") for r in records]

    def _meta(rec, key):
        if isinstance(rec.get(key), str):
            return rec.get(key)
        meta = rec.get("meta") if isinstance(rec.get("meta"), dict) else {}
        v = meta.get(key)
        if isinstance(v, str):
            return v
        sv = rec.get("server") if isinstance(rec.get("server"), dict) else {}
        return sv.get(key)

    abba_token = set(_ABBA_CYCLE)
    if any(l in abba_token for l in labels):
        # Strict ABBA path: every label must be a cycle member.
        stray = [l for l in labels if l not in abba_token]
        if stray:
            return _abba_none(
                "order mismatch: non-ABBA label(s) " + ", ".join(stray))
        missing_members = [l for l in _ABBA_CYCLE if l not in set(labels)]
        if missing_members:
            return _abba_none("missing member: " + ", ".join(missing_members))
        if len(labels) % 4 != 0:
            return _abba_none(
                "order mismatch: incomplete cycle "
                f"({len(labels)} records, need multiples of 4)")
        for c in range(0, len(labels), 4):
            if tuple(labels[c:c + 4]) != _ABBA_CYCLE:
                return _abba_none(
                    "order mismatch: cycle "
                    f"{c // 4 + 1} is {list(labels[c:c + 4])}, "
                    f"expected {list(_ABBA_CYCLE)}")
        # Matched identity across all records; arm is NOT an identity key.
        for key in ("corpus_hash", "config_hash", "hardware",
                    "block_id", "block"):
            vals = [_meta(r, key) for r in records]
            known = [v for v in vals if v is not None]
            if known and len(set(known)) > 1:
                return _abba_none(f"identity mismatch: {key}")
        a_recs = [records[i] for i in range(len(records)) if i % 4 in (0, 3)]
        b_recs = [records[i] for i in range(len(records)) if i % 4 in (1, 2)]
        groups = [("A", a_recs, "B", b_recs)]
        mode = "abba"
    else:
        # duplicate label check (variants path)
        if len(set(labels)) != len(labels):
            return _abba_none("duplicate run labels")
        labels_u: list[str] = []
        by_label: dict[str, list[dict]] = {}
        for rec in records:
            lbl = str(rec.get("label") or MISSING)
            if lbl not in by_label:
                labels_u.append(lbl)
                by_label[lbl] = []
            by_label[lbl].append(rec)
        if len(labels_u) < 2:
            return {"baseline": labels_u[0] if labels_u else MISSING,
                    "candidate": MISSING, "rows": [], "mode": "single",
                    "groups": {l: by_label[l] for l in labels_u}}
        groups = [(labels_u[0], by_label[labels_u[0]], lbl, by_label[lbl])
                  for lbl in labels_u[1:]]
        mode = "variants"

    rows: list[dict] = []
    stage_names: list[str] = []
    for rec in records:
        for stage in (rec.get("energy_by_stage") or {}):
            if stage not in stage_names:
                stage_names.append(stage)
    for baseline, a_recs, candidate, b_recs in groups:
        if mode == "abba":
            cycles = [records[i:i + 4] for i in range(0, len(records), 4)]
            rows.append({**_abba_paired_row(
                "prefill_tps", "Prefill tok/s (headline)", True, cycles,
                lambda r: r.get("prefill_tps")),
                "baseline": baseline, "candidate": candidate})
            rows.append({**_abba_paired_row(
                "decode_tps", "Decode tok/s", True, cycles,
                lambda r: r.get("decode_tps")),
                "baseline": baseline, "candidate": candidate})
            for stage in stage_names:
                rows.append({**_abba_paired_row(
                    f"energy_per_token:{stage}",
                    f"Energy/Token @ {stage} (J/tok)", False, cycles,
                    lambda r, stage=stage: (r.get("energy_by_stage") or {}).get(stage)),
                    "baseline": baseline, "candidate": candidate})
            continue
        a_pre = [r["prefill_tps"] for r in a_recs if r.get("prefill_tps") is not None]
        b_pre = [r["prefill_tps"] for r in b_recs if r.get("prefill_tps") is not None]
        if a_pre or b_pre:
            rows.append({**_abba_metric_row(
                "prefill_tps", "Prefill tok/s (headline)", True, a_pre, b_pre),
                "baseline": baseline, "candidate": candidate})
        a_dec = [r["decode_tps"] for r in a_recs if r.get("decode_tps") is not None]
        b_dec = [r["decode_tps"] for r in b_recs if r.get("decode_tps") is not None]
        if a_dec or b_dec:
            rows.append({**_abba_metric_row(
                "decode_tps", "Decode tok/s", True, a_dec, b_dec),
                "baseline": baseline, "candidate": candidate})
        for stage in stage_names:
            a_e = [r["energy_by_stage"][stage] for r in a_recs
                   if stage in (r.get("energy_by_stage") or {}) and
                   r["energy_by_stage"][stage] is not None]
            b_e = [r["energy_by_stage"][stage] for r in b_recs
                   if stage in (r.get("energy_by_stage") or {}) and
                   r["energy_by_stage"][stage] is not None]
            if a_e or b_e:
                rows.append({**_abba_metric_row(
                    f"energy_per_token:{stage}",
                    f"Energy/Token @ {stage} (J/tok)", False, a_e, b_e),
                    "baseline": baseline, "candidate": candidate})
    return {
        "mode": mode,
        "baseline": groups[0][0] if groups else MISSING,
        "candidate": groups[0][2] if groups else MISSING,
        "pairs": [{"baseline": b, "candidate": c, "n_a": len(a), "n_b": len(bb)}
                  for b, a, c, bb in groups],
        "rows": rows,
        "reason": None,
        "groups": {l: [r["label"] for r in recs]
                   for l, recs in [(r.get("label"), []) for r in []]},
    }


def pareto_front(points: list[dict]) -> list[dict]:
    """Mark points on the Pareto front (maximize x, minimize y)."""
    pts = [p for p in points
           if _num(p.get("x")) is not None and _num(p.get("y")) is not None]
    out = []
    for p in points:
        if p not in pts:
            out.append(dict(p, on_front=False, dominated_by=None))
            continue
        x, y = float(p["x"]), float(p["y"])
        dominated = None
        for q in pts:
            if q is p:
                continue
            qx, qy = float(q["x"]), float(q["y"])
            if qx >= x and qy <= y and (qx > x or qy < y):
                dominated = q.get("label")
                break
        out.append(dict(p, on_front=dominated is None, dominated_by=dominated))
    return out


def _drift_rows(records: list[dict]) -> list[dict]:
    """Within-arm drift: later repeat minus earlier repeat (A2-A1, B2-B1)."""
    groups: dict[str, list[tuple[int, dict]]] = {}
    for rec in records:
        m = re.match(r"^([A-Za-z]+)(\d+)$", str(rec.get("label") or ""))
        if not m:
            continue
        groups.setdefault(m.group(1), []).append((int(m.group(2)), rec))
    rows: list[dict] = []
    for arm in sorted(groups):
        items = sorted(groups[arm], key=lambda x: x[0])
        if len(items) < 2:
            continue
        a_idx, a = items[0]
        b_idx, b = items[-1]
        metrics = [
            ("prefill_tps", "Prefill tok/s (Headline)", True,
             a.get("prefill_tps"), b.get("prefill_tps")),
            ("decode_tps", "Decode tok/s", True,
             a.get("decode_tps"), b.get("decode_tps")),
            ("energy_per_token_j", "Energie/Token (J/tok)", False,
             a.get("energy_per_token_j"), b.get("energy_per_token_j")),
        ]
        for metric, label, higher, av, bv in metrics:
            if av is None and bv is None:
                continue
            row = _abba_metric_row(metric, label, higher,
                                   [] if av is None else [float(av)],
                                   [] if bv is None else [float(bv)])
            row["baseline"] = f"{arm}{a_idx}"
            row["candidate"] = f"{arm}{b_idx}"
            rows.append(row)
    return rows


def build_comparison(runs: list) -> dict:
    records = _records_from(runs)
    abba = build_abba_diff(records)
    stages: list[str] = []
    levels: list[str] = []
    for rec in records:
        for s in rec.get("energy_by_stage") or {}:
            if s not in stages:
                stages.append(s)
        for lv in rec.get("concurrency") or {}:
            if lv not in levels:
                levels.append(lv)
        for row in rec.get("energy_rows") or []:
            if row.get("scope") == "stage" and row["stage"] not in stages:
                stages.append(row["stage"])
    has_ept = any(rec.get("energy_per_token_j") is not None for rec in records)
    has_power = any((rec.get("power") or {}).get("available") for rec in records)
    if has_ept:
        pareto_metric = "energy_per_token"
        pareto_y_kind = "energy/token (J/tok)"
    elif has_power:
        pareto_metric = "mean_power"
        pareto_y_kind = "mean power (W)"
    else:
        pareto_metric = None
        pareto_y_kind = MISSING
    # One X metric per Pareto plot: never fall back from missing prefill to
    # decode on the same axis. Prefer prefill when at least one variant has
    # it; variants lacking it are listed as missing instead of mixed in.
    if any(rec.get("prefill_tps") is not None for rec in records):
        pareto_x_metric, pareto_x_kind = "prefill_tps", "prefill tok/s"
    elif any(rec.get("decode_tps") is not None for rec in records):
        pareto_x_metric, pareto_x_kind = "decode_tps", "decode tok/s"
    else:
        pareto_x_metric, pareto_x_kind = None, MISSING
    pareto_points = []
    pareto_missing: list[str] = []
    for rec in records:
        x = None
        if pareto_x_metric == "prefill_tps":
            x = rec.get("prefill_tps")
        elif pareto_x_metric == "decode_tps":
            x = rec.get("decode_tps")
        if pareto_x_metric is not None and x is None:
            pareto_missing.append(rec["label"])
        y = None
        if pareto_metric == "energy_per_token":
            y = rec.get("energy_per_token_j")
        elif pareto_metric == "mean_power":
            total = ((rec.get("power") or {}).get("total") or {})
            y = total.get("mean_w")
        pareto_points.append({
            "label": rec["label"], "x": x, "y": y,
            "speed_kind": pareto_x_kind,
            "y_kind": pareto_y_kind if y is not None else MISSING,
        })
    if pareto_metric and pareto_x_metric:
        pareto_caveat = (
            "Pareto-Caveat: RAM/VRAM sind nicht Teil der Pareto-Achsen; es "
            "gibt keine durchgehend vergleichbare VRAM-/RAM-Auslastung je "
            "Variante in den Rohdaten (ehrlich keine zweite Achse/Filter). "
            f"Gezeigt wird nur {pareto_x_kind} × {pareto_y_kind}.")
        if pareto_missing:
            pareto_caveat += (
                f" Nicht im Pareto-Plot (fehlende X-Metrik {pareto_x_kind}): "
                + ", ".join(pareto_missing) + ".")
    elif pareto_metric:
        pareto_caveat = (
            "Pareto-Caveat: keine Speed-X-Metrik (weder Prefill noch Decode) "
            "je Variante vorhanden; RAM/VRAM werden nicht als Ersatzproxy "
            "verwendet.")
    else:
        pareto_caveat = (
            "Pareto-Caveat: keine gemeinsame Speed-/Energie- oder "
            "Leistungsmetrik; RAM/VRAM werden nicht als Ersatzproxy verwendet.")
    return {
        "runs": records,
        "abba": abba,
        "drift": _drift_rows(records),
        "stages": stages,
        "levels": levels,
        "pareto": pareto_front(pareto_points),
        "pareto_metric": pareto_metric,
        "pareto_x_metric": pareto_x_metric,
        "pareto_x_kind": pareto_x_kind,
        "pareto_y_kind": pareto_y_kind,
        "pareto_missing": pareto_missing,
        "pareto_caveat": pareto_caveat,
    }




# --------------------------------------------------------------------------- #
# Static SVG charts (no JS dependency, no third-party chart library)
# --------------------------------------------------------------------------- #
_COLORS = ("var(--s1)", "var(--s2)", "#4f8a3d", "#c26a1f",
           "#8d4bb5", "#2d7d7d", "#a3263f", "#626775")
_GIF_COLORS = (
    (255, 255, 255), (240, 242, 245), (198, 201, 210), (69, 73, 87),
    (215, 50, 80), (8, 125, 169), (79, 138, 61), (194, 106, 31),
    (141, 75, 181), (45, 125, 125), (163, 38, 63), (98, 103, 117),
    (255, 214, 221), (217, 240, 248), (232, 232, 232), (0, 0, 0),
)
_GIF_SERIES = (4, 5, 6, 7, 8, 9, 10, 11)


def _axis_tick_values(lo: float, hi: float, n: int = 5):
    """Readable, unique tick values/labels for a numeric range."""
    span = abs(hi - lo)
    if span >= 100:
        digits = 0
    elif span >= 10:
        digits = 1
    elif span >= 1:
        digits = 2
    elif span >= 0.1:
        digits = 3
    elif span >= 0.01:
        digits = 4
    elif span >= 0.001:
        digits = 5
    else:
        digits = 6
    vals = [lo + (hi - lo) * i / (n - 1) for i in range(n)]
    while digits < 10:
        labels = [f"{v:,.{digits}f}" for v in vals]
        if len(set(labels)) == n:
            return vals, labels
        digits += 1
    return vals, [f"{v:,.{digits}f}" for v in vals]


# Worst-case tick font in viewBox units.  The <=520px media query in
# html_report.py renders .b4-chart .tick/.lab at 26 viewBox px
# (26 * 390/860 ~= 10.1 px effective at a 390px viewport).  SVG generation
# is viewport-independent, so tick spacing is computed from this worst-case
# font: no adjacent tick may overlap below 2px at 390px.
_TICK_FONT_VB = 26.0
_TICK_CHAR_W = 0.6  # mean glyph-width ratio of the monospace tick font


def _est_lab_w(label: Any) -> float:
    """Estimated rendered label width in viewBox units for the actual font."""
    return len(str(label)) * _TICK_FONT_VB * _TICK_CHAR_W + 4.0


def _thin_tick_indices(xs: list[float], need: float) -> list[int]:
    """Greedy selection on rendered positions: keep first, keep any tick
    whose x is >= need px past the last kept tick, and always keep the
    last tick (dropping the previous kept tick if that gap is violated)."""
    if len(xs) <= 2:
        return list(range(len(xs)))
    keep = [0]
    last_x = xs[0]
    for i in range(1, len(xs) - 1):
        if xs[i] - last_x >= need:
            keep.append(i)
            last_x = xs[i]
    last = len(xs) - 1
    if len(keep) >= 2 and xs[last] - xs[keep[-2]] < need:
        keep.pop()
    if last not in keep:
        keep.append(last)
    return keep


def _svg_axes(width: int, height: int, pad: dict, xr, yr, xlabel, ylabel,
              *, xtick_values=None, xtick_labels=None, ytick_count: int = 5):
    x0, x1 = xr
    y0, y1 = yr
    yvals, ylabs = _axis_tick_values(y0, y1, ytick_count)
    if xtick_values is not None:
        xvls = [float(v) for v in xtick_values]
        xlabs = [str(l) for l in
                 (xtick_labels or [f"{v:g}" for v in xtick_values])]
    else:
        xvls, xlabs = _axis_tick_values(x0, x1, 3)
    # Reserve the actual (worst-case 26px viewBox) label widths so y tick
    # labels and edge x tick labels cannot clip outside the viewBox at any
    # viewport (CONTRACT-INTERFACE §10: y labels not clipped).
    pad = dict(pad)
    edge_w = max((_est_lab_w(l) for l in xlabs), default=0.0)
    pad["l"] = max(pad["l"],
                   max((_est_lab_w(l) for l in ylabs), default=0.0) + 6.0,
                   edge_w / 2.0 + 2.0)
    pad["r"] = max(pad["r"], edge_w / 2.0 + 2.0)

    def sx(v):
        return pad["l"] + (width - pad["l"] - pad["r"]) * (
            (v - x0) / ((x1 - x0) or 1.0))

    def sy(v):
        return height - pad["b"] - (height - pad["t"] - pad["b"]) * (
            (v - y0) / ((y1 - y0) or 1.0))

    parts = [f'<svg class="b4-chart" viewBox="0 0 {width} {height}" '
             f'width="100%" height="{height}" role="img" '
             f'aria-label="{_esc(xlabel)} gegen {_esc(ylabel)}">']
    for yv, ylab in zip(yvals, ylabs):
        yy = sy(yv)
        parts.append(f'<line class="gridline" x1="{pad["l"]}" x2="{width - pad["r"]}" '
                     f'y1="{yy:.1f}" y2="{yy:.1f}"/>')
        parts.append(f'<text class="tick" x="{pad["l"] - 6}" y="{yy + 4:.1f}" '
                     f'text-anchor="end">{ylab}</text>')
    if len(xvls) > 2:
        need = max(_est_lab_w(l) for l in xlabs) + 2.0
        keep = _thin_tick_indices([sx(v) for v in xvls], need)
        xvls = [xvls[i] for i in keep]
        xlabs = [xlabs[i] for i in keep]
    for xv, xlab in zip(xvls, xlabs):
        xx = sx(float(xv))
        parts.append(f'<text class="tick" x="{xx:.1f}" y="{height - pad["b"] + 17}" '
                     f'text-anchor="middle">{_esc(xlab)}</text>')
    return parts, sx, sy


def _range(vals: list[float], pad_frac: float = 0.08):
    lo, hi = min(vals), max(vals)
    pad = (hi - lo) * pad_frac or abs(hi) * pad_frac or 1.0
    return lo - pad, hi + pad


def _svg_data_details(title: str, desc: str, headers: list[str],
                      rows: list[list[str]]) -> str:
    head = "".join(f"<th>{_esc(x)}</th>" for x in headers)
    body = "".join(_html_row([_clean(x) for x in row]) for row in rows)
    return (f'<details class="chart-data"><summary>Daten & kurze Beschreibung: '
            f'{_esc(title)}</summary><div class="tscroll"><table><thead><tr>'
            f'{head}</tr></thead><tbody>{body}</tbody></table></div>'
            f'<p class="chart-text">{_esc(desc)}</p></details>')


def render_watt_svg(records: list[dict], *, width: int = 860, height: int = 250) -> str:
    """Watt curve: one polyline per (record/arm, GPU), never merged."""
    lines = []
    data_rows: list[list[str]] = []
    all_t = []
    all_w = []
    for rec in records:
        label = str(rec.get("label") or "Lauf")
        power = rec.get("power") if isinstance(rec.get("power"), dict) else \
            (rec.get("model") or {}).get("power") or {}
        if not power.get("available"):
            continue
        for key, gpu in (power.get("gpus") or {}).items():
            samples = gpu.get("samples") or []
            if not samples:
                continue
            name = f"{label}: {gpu.get('gpu_uuid') or key}"
            lines.append((name, samples))
            watts = [float(s["power_w"]) for s in samples]
            data_rows.append([name, len(samples), samples[0]["t_rel_s"],
                              samples[-1]["t_rel_s"], min(watts),
                              statistics.median(watts), max(watts),
                              samples[-1]["power_w"]])
            all_t.extend(s["t_rel_s"] for s in samples)
            all_w.extend(s["power_w"] for s in samples)
    if not lines:
        return f'<p class="note">Wattkurve: {MISSING} (keine Leistungsreihe).</p>'
    pad = {"l": 58, "r": 16, "t": 38, "b": 36}
    xr = _range(all_t) if len(set(all_t)) > 1 else (all_t[0] - 1, all_t[0] + 1)
    yr = _range(all_w)
    yr = (max(0.0, yr[0]), yr[1])
    parts, sx, sy = _svg_axes(width, height, pad, xr, yr,
                              "Zeit seit erster Probe (s)", "Leistung (W)")
    legend = []
    for idx, (name, samples) in enumerate(lines):
        color = _COLORS[idx % len(_COLORS)]
        pts = " ".join(f"{sx(s['t_rel_s']):.1f},{sy(s['power_w']):.1f}"
                       for s in samples)
        parts.append(f'<polyline fill="none" stroke="{color}" stroke-width="2" '
                     f'points="{pts}"/>')
        legend.append(f'<span><span class="swatch" style="background:{color}">'
                      f'</span>{_esc(name)}</span>')
        last = samples[-1]
        parts.append(f'<circle cx="{sx(last["t_rel_s"]):.1f}" '
                     f'cy="{sy(last["power_w"]):.1f}" r="3" fill="{color}"/>')
    parts.append("</svg>")
    return ('<figure class="b4-chart-card"><figcaption><span class="t">'
            'Wattkurve je GPU (1-Hz power_series)</span> '
            '<span class="axis-caption">X: Zeit seit erster Probe (s)'
            ' · Y: Leistung (W)</span></figcaption>'
            '<div class="legend">' + "".join(legend) + "</div>"
            + "".join(parts)
            + _svg_data_details(
                "Wattkurve je GPU",
                "Jede Zeile ist eine GPU-Leistungsreihe; Mittel, Median und Ende "
                "stammen aus derselben 1-Hz-Reihe wie die Kurve.",
                ["Reihe", "n", "t_start", "t_ende", "min W", "median W",
                 "max W", "last W"], data_rows)
            + "</figure>")


def _concurrency_points(rec: dict) -> list[tuple[float, float]]:
    pts = []
    for level, val in (rec.get("concurrency") or {}).items():
        try:
            x = float(level)
        except (TypeError, ValueError):
            continue
        v = _num(val)
        if v is not None:
            pts.append((x, v))
    pts.sort()
    return pts


def render_concurrency_svg(records: list[dict], *,
                           width: int = 860, height: int = 250,
                           ytick_count: int = 4) -> str:
    series = []
    data_rows: list[list[str]] = []
    all_x = []
    all_y = []
    for rec in records:
        pts = _concurrency_points(rec)
        if pts:
            series.append((str(rec.get("label") or "Lauf"), pts))
            for x, y in pts:
                data_rows.append([str(rec.get("label") or "Lauf"), f"C{x:g}",
                                  _fmt_num(y, 1)])
            all_x.extend(p[0] for p in pts)
            all_y.extend(p[1] for p in pts)
    if not series:
        return f'<p class="note">C1..CX-Diagramm: {MISSING} (keine Concurrency-Reihe).</p>'
    pad = {"l": 66, "r": 16, "t": 38, "b": 36}
    xr = (min(all_x), max(all_x)) if min(all_x) != max(all_x) else (
        min(all_x) - 0.5, max(all_x) + 0.5)
    yr = _range(all_y)
    level_vals = sorted({x for _, pts in series for x, _ in pts})
    level_labels = [f"C{int(x) if float(x).is_integer() else x:g}"
                    for x in level_vals]
    parts, sx, sy = _svg_axes(width, height, pad, xr, yr,
                              "Parallelität Cx (C1..CX)", "Aggregat tok/s",
                              xtick_values=level_vals, xtick_labels=level_labels,
                              ytick_count=ytick_count)
    legend = []
    for idx, (name, pts) in enumerate(series):
        color = _COLORS[idx % len(_COLORS)]
        poly = " ".join(f"{sx(x):.1f},{sy(y):.1f}" for x, y in pts)
        parts.append(f'<polyline fill="none" stroke="{color}" stroke-width="2" '
                     f'points="{poly}"/>')
        for x, y in pts:
            parts.append(f'<circle cx="{sx(x):.1f}" cy="{sy(y):.1f}" r="3" '
                         f'fill="{color}"/>')
        legend.append(f'<span><span class="swatch" style="background:{color}">'
                      f'</span>{_esc(name)}</span>')
    parts.append("</svg>")
    return ('<figure class="b4-chart-card"><figcaption><span class="t">'
            'C1..CX Gesamt-Diagramm (Aggregat tok/s)</span> '
            '<span class="axis-caption">X: Parallelität Cx (C1..CX)'
            ' · Y: Aggregat tok/s</span></figcaption>'
            '<div class="legend">' + "".join(legend) + "</div>"
            + "".join(parts)
            + _svg_data_details(
                "C1..CX Aggregat-Daten",
                "Jede Zeile ist ein gemessener Concurrency-Punkt derselben "
                "normalisierten Aggregat-Reihe.",
                ["Variante", "Level", "Aggregat tok/s"], data_rows)
            + "</figure>")


def render_pareto_svg(points: list[dict], *,
                      width: int = 860, height: int = 280) -> str:
    usable = [p for p in points
              if _num(p.get("x")) is not None and _num(p.get("y")) is not None]
    if not usable:
        return (f'<p class="note">Pareto-Diagramm: {MISSING} '
                '(braucht Speed und Energie/Token oder Leistung).</p>')
    data_rows = [[p.get("label"), _fmt_num(p.get("x"), 2),
                  _fmt_num(p.get("y"), 4),
                  "ja" if p.get("on_front") else "nein",
                  p.get("dominated_by") or MISSING] for p in points]
    pad = {"l": 66, "r": 20, "t": 38, "b": 36}
    xs = [float(p["x"]) for p in usable]
    ys = [float(p["y"]) for p in usable]
    xr = _range(xs)
    yr = _range(ys)
    xlabel = usable[0].get("speed_kind") or "Speed"
    ylabel = usable[0].get("y_kind") or "Energie/Token"
    parts, sx, sy = _svg_axes(width, height, pad, xr, yr, xlabel, ylabel)
    front = sorted([p for p in points if p.get("on_front")],
                   key=lambda p: float(p["x"]))
    if len(front) > 1:
        poly = " ".join(f"{sx(float(p['x'])):.1f},{sy(float(p['y'])):.1f}"
                        for p in front)
        parts.append(f'<polyline fill="none" stroke="var(--s1)" '
                     f'stroke-width="1.5" stroke-dasharray="5 4" points="{poly}"/>')
    legend = []
    idx = 0
    for p in points:
        if _num(p.get("x")) is None or _num(p.get("y")) is None:
            continue
        color = _COLORS[idx % len(_COLORS)]
        idx += 1
        px, py = sx(float(p["x"])), sy(float(p["y"]))
        parts.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="4.5" fill="{color}" '
                     f'stroke="var(--surface)" stroke-width="1.5"/>')
        marker = " ★" if p.get("on_front") else ""
        tag = f"{p.get('label')}{marker}"
        parts.append(f'<text class="lab" x="{px + 8:.1f}" '
                     f'y="{py - 7 if idx % 2 else py + 15:.1f}">'
                     f'{_esc(tag)}</text>')
        legend.append(f'<span><span class="swatch" style="background:{color}">'
                      f'</span>{_esc(tag)}</span>')
    parts.append("</svg>")
    xunit = xlabel if any(u in xlabel for u in ("tok/s", "ms", "W")) else f"{xlabel} (tok/s)"
    # keep the axis title explicit with unit where the model supplied a kind
    parts = [p.replace(f'>{_esc(xlabel)}</text>', f'>{_esc(xunit)}</text>')
             if "axtitle" in p and xlabel in p else p for p in parts]
    return ('<figure class="b4-chart-card"><figcaption><span class="t">'
            f'Pareto: {_esc(xlabel)} gegen {_esc(ylabel)} '
            '(Punkt = Variante, ★ = Front)</span> '
            f'<span class="axis-caption">X: {_esc(xlabel)}'
            f' · Y: {_esc(ylabel)}</span></figcaption>'
            '<div class="legend">' + "".join(legend) + "</div>"
            + "".join(parts)
            + _svg_data_details(
                "Pareto-Punktdaten",
                "Jede Zeile ist ein Variante-Paar aus derselben normalisierten "
                "Pareto-Metrik; fehlende Achswerte bleiben ehrlich leer.",
                ["Variante", xlabel, ylabel, "Auf Front", "Dominiert von"],
                data_rows)
            + "</figure>")


# --------------------------------------------------------------------------- #
# Minimal pure-Python animated GIF encoder (no Pillow, no new dependency)
# --------------------------------------------------------------------------- #
_FONT = {
    " ": ("00000",) * 7,
    "0": ("01110", "10001", "10011", "10101", "11001", "10001", "01110"),
    "1": ("00100", "01100", "00100", "00100", "00100", "00100", "01110"),
    "2": ("01110", "10001", "00001", "00010", "00100", "01000", "11111"),
    "3": ("11110", "00001", "00001", "01110", "00001", "00001", "11110"),
    "4": ("00010", "00110", "01010", "10010", "11111", "00010", "00010"),
    "5": ("11111", "10000", "11110", "00001", "00001", "10001", "01110"),
    "6": ("00110", "01000", "10000", "11110", "10001", "10001", "01110"),
    "7": ("11111", "00001", "00010", "00100", "01000", "01000", "01000"),
    "8": ("01110", "10001", "10001", "01110", "10001", "10001", "01110"),
    "9": ("01110", "10001", "10001", "01111", "00001", "00010", "01100"),
    ".": ("00000", "00000", "00000", "00000", "00000", "00110", "00110"),
    ":": ("00000", "00110", "00110", "00000", "00110", "00110", "00000"),
    "/": ("00001", "00010", "00010", "00100", "01000", "01000", "10000"),
    "-": ("00000", "00000", "00000", "11111", "00000", "00000", "00000"),
    "=": ("00000", "00000", "11111", "00000", "11111", "00000", "00000"),
    "%": ("11001", "11010", "00100", "01000", "10110", "00110", "00000"),
    "A": ("01110", "10001", "10001", "11111", "10001", "10001", "10001"),
    "B": ("11110", "10001", "10001", "11110", "10001", "10001", "11110"),
    "C": ("01110", "10001", "10000", "10000", "10000", "10001", "01110"),
    "D": ("11110", "10001", "10001", "10001", "10001", "10001", "11110"),
    "E": ("11111", "10000", "10000", "11110", "10000", "10000", "11111"),
    "F": ("11111", "10000", "10000", "11110", "10000", "10000", "10000"),
    "H": ("10001", "10001", "10001", "11111", "10001", "10001", "10001"),
    "M": ("10001", "11011", "10101", "10101", "10001", "10001", "10001"),
    "Q": ("01110", "10001", "10001", "10001", "10101", "10010", "01101"),
    "Y": ("10001", "10001", "01010", "00100", "00100", "00100", "00100"),
    "Z": ("11111", "00001", "00010", "00100", "01000", "10000", "11111"),
    "G": ("01110", "10001", "10000", "10111", "10001", "10001", "01110"),
    "I": ("01110", "00100", "00100", "00100", "00100", "00100", "01110"),
    "J": ("00001", "00001", "00001", "00001", "00001", "10001", "01110"),
    "K": ("10001", "10010", "10100", "11000", "10100", "10010", "10001"),
    "L": ("10000", "10000", "10000", "10000", "10000", "10000", "11111"),
    "N": ("10001", "11001", "10101", "10011", "10001", "10001", "10001"),
    "O": ("01110", "10001", "10001", "10001", "10001", "10001", "01110"),
    "P": ("11110", "10001", "10001", "11110", "10000", "10000", "10000"),
    "R": ("11110", "10001", "10001", "11110", "10100", "10010", "10001"),
    "S": ("01111", "10000", "10000", "01110", "00001", "00001", "11110"),
    "T": ("11111", "00100", "00100", "00100", "00100", "00100", "00100"),
    "U": ("10001", "10001", "10001", "10001", "10001", "10001", "01110"),
    "V": ("10001", "10001", "10001", "10001", "10001", "01010", "00100"),
    "W": ("10001", "10001", "10001", "10101", "10101", "11011", "10001"),
    "X": ("10001", "10001", "01010", "00100", "01010", "10001", "10001"),
}


class _Canvas:
    def __init__(self, width: int, height: int):
        self.w = width
        self.h = height
        self.px = bytearray(width * height)

    def set(self, x: int, y: int, c: int) -> None:
        if 0 <= x < self.w and 0 <= y < self.h:
            self.px[y * self.w + x] = c

    def rect(self, x0, y0, x1, y1, c):
        x0, x1 = sorted((max(0, int(x0)), min(self.w - 1, int(x1))))
        y0, y1 = sorted((max(0, int(y0)), min(self.h - 1, int(y1))))
        for y in range(y0, y1 + 1):
            base = y * self.w
            for x in range(x0, x1 + 1):
                self.px[base + x] = c

    def line(self, x0, y0, x1, y1, c, width=1):
        x0, y0, x1, y1 = int(round(x0)), int(round(y0)), int(round(x1)), int(round(y1))
        dx, dy = abs(x1 - x0), abs(y1 - y0)
        sx = 1 if x0 < x1 else -1
        sy = 1 if y0 < y1 else -1
        err = dx - dy
        while True:
            for ox in range(-(width // 2), width // 2 + 1):
                for oy in range(-(width // 2), width // 2 + 1):
                    self.set(x0 + ox, y0 + oy, c)
            if x0 == x1 and y0 == y1:
                break
            e2 = 2 * err
            if e2 > -dy:
                err -= dy
                x0 += sx
            if e2 < dx:
                err += dx
                y0 += sy

    def circle(self, cx, cy, r, c):
        cx, cy, r = int(cx), int(cy), max(1, int(r))
        for y in range(cy - r, cy + r + 1):
            for x in range(cx - r, cx + r + 1):
                if (x - cx) ** 2 + (y - cy) ** 2 <= r * r:
                    self.set(x, y, c)

    def text(self, x, y, text, c, scale=1):
        cx = int(x)
        for ch in str(text).upper():
            glyph = _FONT.get(ch, _FONT[" "])
            for ry, row in enumerate(glyph):
                for rx, bit in enumerate(row):
                    if bit == "1":
                        self.rect(cx + rx * scale, y + ry * scale,
                                  cx + (rx + 1) * scale - 1,
                                  y + (ry + 1) * scale - 1, c)
            cx += 6 * scale


def _lzw_encode(indices: bytes, min_code_size: int) -> bytes:
    clear = 1 << min_code_size
    eoi = clear + 1
    code_size = min_code_size + 1
    next_code = eoi + 1
    table = {bytes([i]): i for i in range(clear)}
    out = bytearray()
    bitbuf = 0
    bitcount = 0

    def emit(code):
        nonlocal bitbuf, bitcount
        bitbuf |= code << bitcount
        bitcount += code_size
        while bitcount >= 8:
            out.append(bitbuf & 0xFF)
            bitbuf >>= 8
            bitcount -= 8

    emit(clear)
    w = b""
    for b in indices:
        k = bytes([b])
        wk = w + k
        if wk in table:
            w = wk
            continue
        emit(table[w])
        table[wk] = next_code
        next_code += 1
        # Keep the code size fixed and emit a clear code before the table can
        # outgrow it; simpler and immune to off-by-one growth timing.
        if next_code >= (1 << code_size) - 2:
            emit(clear)
            table = {bytes([i]): i for i in range(clear)}
            next_code = eoi + 1
        w = k
    if w:
        emit(table[w])
    emit(eoi)
    if bitcount > 0:
        out.append(bitbuf & 0xFF)
    # pack into sub-blocks of <=255 bytes
    blocks = bytearray()
    for i in range(0, len(out), 255):
        chunk = out[i:i + 255]
        blocks.append(len(chunk))
        blocks.extend(chunk)
    blocks.append(0)
    return bytes(blocks)


def encode_gif(frames: list[bytes], width: int, height: int,
               delay_cs: int = 40) -> bytes:
    """Encode indexed frames with the fixed 16-colour palette as GIF89a."""
    if not frames:
        return b""
    palette = _GIF_COLORS
    gct = bytearray()
    for i in range(16):
        r, g, b = palette[i] if i < len(palette) else (0, 0, 0)
        gct.extend((r, g, b))
    out = bytearray(b"GIF89a")
    out.extend(width.to_bytes(2, "little"))
    out.extend(height.to_bytes(2, "little"))
    out.append(0x80 | 0x20 | 0x03)   # GCT, 8-bit color res, 16 entries
    out.append(0)                    # background color index
    out.append(0)                    # pixel aspect ratio
    out.extend(gct)
    # NETSCAPE2.0 loop forever
    out.extend(b"\x21\xff\x0bNETSCAPE2.0\x03\x01\x00\x00\x00")
    for frame in frames:
        out.extend(b"\x21\xf9\x04\x04")
        out.extend(int(delay_cs).to_bytes(2, "little"))
        out.extend(b"\x00\x00")
        out.extend(b"\x2c")
        out.extend((0).to_bytes(2, "little"))
        out.extend((0).to_bytes(2, "little"))
        out.extend(width.to_bytes(2, "little"))
        out.extend(height.to_bytes(2, "little"))
        out.append(0)
        out.append(4)                       # LZW min code size for 16 colors
        out.extend(_lzw_encode(frame, 4))
    out.append(0x3B)
    return bytes(out)


def _gif_plot_frames(series, width=560, height=190, frames_n=8):
    """Rasterize a playhead watt animation; frame 0 shows the full plot."""
    pad_l, pad_r, pad_b = 50, 12, 34
    pad_t = min(92, max(28, 14 + len(series) * 9))
    xs = [p[0] for _, pts in series for p in pts]
    ys = [p[1] for _, pts in series for p in pts]
    x0, x1 = min(xs), max(xs)
    if x0 == x1:
        x0, x1 = x0 - 1, x1 + 1
    y0, y1 = min(ys), max(ys)
    ypad = (y1 - y0) * 0.12 or abs(y1) * 0.12 or 1.0
    y0 = max(0.0, y0 - ypad)
    y1 = y1 + ypad
    yvals, ylabs = _axis_tick_values(y0, y1, 5)

    def sx(v):
        return pad_l + (width - pad_l - pad_r) * (v - x0) / (x1 - x0)

    def sy(v):
        return height - pad_b - (height - pad_t - pad_b) * (
            (v - y0) / ((y1 - y0) or 1.0))

    fracs = [1.0] + [i / float(frames_n - 1) for i in range(1, frames_n)]
    frames = []
    for frac in fracs:
        c = _Canvas(width, height)
        c.rect(0, 0, width - 1, height - 1, 0)
        c.text(4, 4, "LEISTUNG W", 3, 1)
        for yv, ylab in zip(yvals, ylabs):
            yy = int(sy(yv))
            for x in range(pad_l, width - pad_r):
                if x % 3:
                    c.set(x, yy, 1)
            c.text(4, yy - 3, ylab.replace(",", ""), 11, 1)
        c.line(pad_l, pad_t, pad_l, height - pad_b, 2)
        c.line(pad_l, height - pad_b, width - pad_r, height - pad_b, 2)
        # time axis ticks + title
        for f in (0.0, 0.5, 1.0):
            tv = x0 + (x1 - x0) * f
            lab = f"{tv:.0f}S"
            tx = int(sx(tv) - 3 * len(lab))
            c.text(max(pad_l, min(width - pad_r - 6 * len(lab), tx)),
                   height - pad_b + 4, lab, 11, 1)
        c.text(width - pad_r - 36, height - 10, "ZEIT S", 3, 1)
        t_now = x0 + (x1 - x0) * frac
        for idx, (name, pts) in enumerate(series):
            color = _GIF_SERIES[idx % len(_GIF_SERIES)]
            for (ax, ay), (bx, by) in zip(pts, pts[1:]):
                c.line(sx(ax), sy(ay), sx(bx), sy(by), 14, 1)
            active = [p for p in pts if p[0] <= t_now] or [pts[0]]
            for (ax, ay), (bx, by) in zip(active, active[1:]):
                c.line(sx(ax), sy(ay), sx(bx), sy(by), color, 2)
            last = active[-1]
            c.circle(sx(last[0]), sy(last[1]), 4, color)
        px = int(sx(t_now))
        c.line(px, pad_t, px, height - pad_b, 3)
        # live labels right-aligned, separate from the left y-axis title
        for idx, (name, pts) in enumerate(series):
            color = _GIF_SERIES[idx % len(_GIF_SERIES)]
            active = [p for p in pts if p[0] <= t_now] or [pts[0]]
            text = f"{name[:10]} {active[-1][1]:.0f}W"
            c.text(max(pad_l + 2, width - 6 - 6 * len(text)),
                   4 + idx * 9, text, color, 1)
        frames.append(bytes(c.px))
    return frames, width, height


def animated_watt_gif_parts(records: list[dict], *, frames_n: int = 8
                           ) -> tuple[bytes, bytes, float] | None:
    """Return (animated GIF, static first frame, duration in seconds)."""
    t_gif = _gif_timer_start()
    series = []
    for rec in records:
        label = str(rec.get("label") or "Lauf")
        power = rec.get("power") if isinstance(rec.get("power"), dict) else \
            (rec.get("model") or {}).get("power") or {}
        if not power.get("available"):
            continue
        for key, gpu in (power.get("gpus") or {}).items():
            samples = gpu.get("samples") or []
            if not samples:
                continue
            name = f"{label}:{gpu.get('gpu_uuid') or key}".replace("GPU-", "G-")
            pts = [(float(s["t_rel_s"]), float(s["power_w"])) for s in samples]
            series.append((name, pts))
    if not series:
        _gif_timer_record(t_gif, rendered=False,
                          reason="watt_gif: keine Leistungsreihe")
        return None
    frames, w, h = _gif_plot_frames(series, frames_n=frames_n)
    gif = encode_gif(frames, w, h, delay_cs=40)
    static = encode_gif([frames[0]], w, h, delay_cs=40)
    _gif_timer_record(t_gif, rendered=True)
    return gif, static, len(frames) * 40 / 100.0


def animated_watt_gif(records: list[dict], *, frames_n: int = 8) -> bytes | None:
    parts = animated_watt_gif_parts(records, frames_n=frames_n)
    return parts[0] if parts else None


def _gif_figure_html(gif_id: str, title: str, alt: str, parts: tuple,
                     note: str) -> str:
    """Offline GIF card; loop-forever GIFs always get a pause/play control."""
    gif, static, _duration_s = parts
    animated = base64.b64encode(gif).decode("ascii")
    static_uri = base64.b64encode(static).decode("ascii")
    # Static first frame is default for no-JS/reduced-motion; JS swaps to
    # animated when motion is allowed.
    control = (f'<button class="gif-motion-control" type="button" '
               f'data-bb-gif-toggle="{_esc(gif_id)}" '
               f'aria-pressed="false" aria-label="Play animation" '
               f'style="min-width:24px;min-height:24px">Play</button>')
    return (f'<figure class="b4-chart-card"><figcaption><span class="t">'
            f'{_esc(title)}</span></figcaption>'
            f'<img id="{_esc(gif_id)}" class="b4-gif" '
            f'data-bb-gif-animated="data:image/gif;base64,{animated}" '
            f'data-bb-gif-static="data:image/gif;base64,{static_uri}" '
            f'src="data:image/gif;base64,{static_uri}" alt="{_esc(alt)}">'
            f'{control}'
            f'<p class="note b4-motion-note">Animation pausiert/statischer erster Frame; '
            f'dasselbe Diagramm und die Tabelle zeigen dieselben Werte. {note}</p></figure>')


def _pareto_gif_labels(usable: list[dict]) -> tuple[str, str]:
    """Axis labels derived from the actual x/y metric (never hard-coded)."""
    y_kind = next((str(p.get("y_kind")) for p in usable
                   if p.get("y_kind") not in (None, MISSING, "")), "Y")
    yl = y_kind.lower()
    if "j/tok" in yl or "energy" in yl:
        y_axis_label = "J/TOK"
    elif "power" in yl or "(w)" in yl or "watt" in yl:
        y_axis_label = "WATT"
    else:
        y_axis_label = y_kind.upper()[:8]
    speed_kind = str(usable[0].get("speed_kind") or "speed").lower()
    if "prefill" in speed_kind:
        x_axis_label = "PREFILL TOK/S"
    elif "decode" in speed_kind:
        x_axis_label = "DECODE TOK/S"
    else:
        x_axis_label = "SPEED TOK/S"
    return x_axis_label, y_axis_label


def animated_pareto_gif_parts(points: list[dict], *, frames_n: int = 6
                             ) -> tuple[bytes, bytes, float] | None:
    """Return (animated GIF, static first frame, duration in seconds)."""
    t_gif = _gif_timer_start()
    usable = [p for p in points
              if _num(p.get("x")) is not None and _num(p.get("y")) is not None]
    if len(usable) < 2:
        _gif_timer_record(t_gif, rendered=False,
                          reason="pareto_gif: weniger als 2 Punkte")
        return None
    width, height = 560, 190
    pad_l, pad_r, pad_t, pad_b = 52, 18, 36, 36
    xs = [float(p["x"]) for p in usable]
    ys = [float(p["y"]) for p in usable]
    x0, x1 = _range(xs)
    y0, y1 = _range(ys)
    yvals, ylabs = _axis_tick_values(y0, y1, 5)
    xvals, xlabs = _axis_tick_values(x0, x1, 3)

    def sx(v):
        return pad_l + (width - pad_l - pad_r) * (v - x0) / ((x1 - x0) or 1.0)

    def sy(v):
        return height - pad_b - (height - pad_t - pad_b) * (
            (v - y0) / ((y1 - y0) or 1.0))

    x_axis_label, y_axis_label = _pareto_gif_labels(usable)
    n = len(usable)
    subsets = sorted(set([n] + [max(1, int(round(1 + i * (n - 1) / max(1, frames_n - 1))))
                                for i in range(frames_n)]))
    # First frame shows all points (alt text promise); later frames reveal growth.
    steps = [n] + [k for k in subsets if k != n]
    legend = usable[:6]
    frames = []
    for shown in steps:
        c = _Canvas(width, height)
        c.rect(0, 0, width - 1, height - 1, 0)
        c.text(4, 4, f"PARETO {shown}/{n}", 3, 1)
        lx = 110
        for idx, p in enumerate(legend):
            color = _GIF_SERIES[idx % len(_GIF_SERIES)]
            c.rect(lx, 4, lx + 4, 8, color)
            label = str(p.get("label") or "")[:4]
            c.text(lx + 7, 4, label, 11, 1)
            lx += 12 + 6 * len(label)
        for yv, ylab in zip(yvals, ylabs):
            yy = int(sy(yv))
            for x in range(pad_l, width - pad_r):
                if x % 3:
                    c.set(x, yy, 1)
            txt = ylab.replace(",", "")
            c.text(4, yy - 3, txt, 11, 1)
        for xv, xlab in zip(xvals, xlabs):
            xx = int(sx(xv))
            c.line(xx, height - pad_b, xx, height - pad_b + 3, 2)
            txt = xlab.replace(",", "")
            c.text(max(pad_l, min(width - pad_r - 6 * len(txt), xx - 3 * len(txt))),
                   height - pad_b + 5, txt, 11, 1)
        c.line(pad_l, pad_t, pad_l, height - pad_b, 2)
        c.line(pad_l, height - pad_b, width - pad_r, height - pad_b, 2)
        c.text(4, height - 10, y_axis_label, 3, 1)
        c.text(width - pad_r - 6 * len(x_axis_label), height - 10,
               x_axis_label, 3, 1)
        indexed = list(enumerate(usable))[:shown]
        for idx, p in indexed:
            color = _GIF_SERIES[idx % len(_GIF_SERIES)]
            cx, cy = sx(float(p["x"])), sy(float(p["y"]))
            c.circle(cx, cy, 5 if p.get("on_front") else 4, color)
        frames.append(bytes(c.px))
    gif = encode_gif(frames, width, height, delay_cs=55)
    static = encode_gif([frames[0]], width, height, delay_cs=55)
    _gif_timer_record(t_gif, rendered=True)
    return gif, static, len(frames) * 55 / 100.0


def animated_pareto_gif(points: list[dict], *, frames_n: int = 6) -> bytes | None:
    parts = animated_pareto_gif_parts(points, frames_n=frames_n)
    return parts[0] if parts else None


# --------------------------------------------------------------------------- #
# Multi-run Markdown / HTML (same model)
# --------------------------------------------------------------------------- #
def _fmt_opt(value: Any, digits: int = 2, unit: str = "") -> str:
    v = _num(value)
    return MISSING if v is None else f"{v:,.{digits}f}{unit}"


def _comparison_overview(model: dict) -> dict:
    runs = model["runs"]
    limitations = []
    if len(runs) < 2:
        limitations.append("nur ein Lauf/Variante vorhanden — kein Vergleich möglich")
    if not any(r.get("power", {}).get("available") for r in runs):
        limitations.append("keine Leistungsreihe (Wattkurve/Energie ehrlich offen)")
    if not any(r.get("energy_by_stage") for r in runs):
        limitations.append("keine Energie/Token-Werte je Stufe in den Rohdaten")
    if not (model.get("abba") or {}).get("rows"):
        limitations.append("keine ABBA-/Varianten-Diff-Zeilen berechenbar")
    synth_labels = [r["label"] for r in runs
                    if ((r.get("model") or {}).get("overview") or {}).get("synthetic")]
    if synth_labels:
        limitations.insert(0, "Datenstatus: synthetisch / kein Hardwarelauf ("
                           + ", ".join(synth_labels) + ")")
    if any(any(f.get("key") == "ssd_read" and f.get("missing")
               for f in ((r.get("model") or {}).get("owner_fields") or []))
           for r in runs):
        limitations.append("SSD-Leserate nicht geliefert (not supplied)")
    fast = [r for r in runs if r.get("prefill_tps") is not None]
    fast = max(fast, key=lambda r: r["prefill_tps"]) if fast else None
    lean = [r for r in runs if r.get("energy_per_token_j") is not None]
    lean = min(lean, key=lambda r: r["energy_per_token_j"]) if lean else None
    bits = []
    if fast:
        bits.append(f"schnellste Variante nach Prefill: {fast['label']} "
                    f"({fast['prefill_tps']:,.1f} tok/s Headline)")
    if lean:
        bits.append(f"sparsamste Variante: {lean['label']} "
                    f"({lean['energy_per_token_j']:.4f} J/tok)")
    verdict = " · ".join(bits) if bits else "Kein belastbares Vergleichsurteil in den Rohdaten."
    if limitations:
        verdict += " — Einschränkung: " + limitations[0]
    pareto = model.get("pareto") or []
    front = [p for p in pareto
             if p.get("on_front") and _num(p.get("x")) is not None
             and _num(p.get("y")) is not None]
    winner = max(front, key=lambda p: float(p["x"])) if front else None
    drift_bits = []
    drift_by_pair: dict[tuple[str, str], list[str]] = {}
    for row in model.get("drift") or []:
        pct = row.get("delta_pct")
        if pct is None:
            continue
        key = (str(row.get("baseline")), str(row.get("candidate")))
        metric = str(row.get("metric") or "")
        short = ("Prefill" if metric == "prefill_tps" else
                 "Decode" if metric == "decode_tps" else
                 "Energie/Tok" if "energy" in metric else metric)
        drift_by_pair.setdefault(key, []).append(f"{short} {pct:+.1f}%")
    for (a, b), parts in drift_by_pair.items():
        drift_bits.append(f"{a}→{b}: " + ", ".join(parts))
    drift_summary = " · ".join(drift_bits) if drift_bits else MISSING
    pareto_winner = MISSING
    if winner:
        y_kind = str(winner.get("y_kind") or model.get("pareto_y_kind") or "")
        unit = "tok/s" if "tok/s" in str(winner.get("speed_kind")) else ""
        if model.get("pareto_metric") == "energy_per_token":
            y_txt = f"{winner['y']:.4f} J/tok"
        elif model.get("pareto_metric") == "mean_power":
            y_txt = f"{winner['y']:.1f} W"
        else:
            y_txt = f"{winner['y']:.4f} {y_kind}"
        pareto_winner = f"{winner['label']} ({winner['x']:,.1f} {unit}, {y_txt})"
    conclusion = (f"Pareto-Gewinner (schnellste Front): {pareto_winner} · "
                  f"ABBA-Drift: {drift_summary}")
    first_ov = (((runs[0].get("model") or {}).get("overview")) or {}) if runs else {}
    claim = first_ov.get("claim_type") or MISSING
    budget = first_ov.get("budget_limits") or MISSING
    return {"verdict": verdict, "limitations": limitations,
            "claim_type": claim,
            "claim_type_reason": first_ov.get("claim_type_reason")
            or "reason not recorded",
            "budget_limits": budget,
            "budget_limits_reason": first_ov.get("budget_limits_reason"),
            "fastest": fast["label"] if fast else None,
            "leanest": lean["label"] if lean else None,
            "synthetic": bool(synth_labels),
            "synthetic_labels": synth_labels,
            "data_status": ("synthetisch / kein Hardwarelauf" if synth_labels
                            else "gespeicherte Rohdaten"),
            "pareto_winner": pareto_winner,
            "drift_summary": drift_summary,
            "conclusion": conclusion}


def _power_series_rows(model: dict) -> list[tuple]:
    rows = []
    for r in model.get("runs") or []:
        pm = r.get("power") or {}
        if not pm.get("available"):
            continue
        for key, g in (pm.get("gpus") or {}).items():
            for sample in g.get("samples") or []:
                t = _num(sample.get("t_rel_s"))
                w = _num(sample.get("power_w"))
                if t is not None and w is not None:
                    rows.append((r["label"], key, t, w))
    return rows


def render_comparison_markdown(model: dict) -> str:
    ov = _comparison_overview(model)
    runs_md = model.get("runs") or []
    first_ov = (((runs_md[0].get("model") or {}).get("overview")) or {}) if runs_md else {}
    out = ["# BetterBench Vergleichsbericht", "",
           "Erzeugt aus gespeicherten Rohdaten (JSON + Geschwister-Provenienz + "
           "Roh-CSV). Das HTML nutzt dasselbe Modell; fehlende Werte bleiben "
           f"`{MISSING}`.", "",
           f"**Datenstatus:** {ov.get('data_status', 'gespeicherte Rohdaten')}", "",
           "## Überblick: was wurde gemessen", "",
           f"**Urteil / Kurzfassung:** {ov['verdict']}", "",
           (f"**Modell:** {first_ov.get('model', MISSING)} · "
            f"**GPU:** {first_ov.get('gpu', MISSING)} · "
            f"**Engine/Patch:** {first_ov.get('engine', MISSING)}; "
            f"{first_ov.get('patches', MISSING)} · "
            f"**Methode:** {first_ov.get('method', MISSING)}"), "",
           f"**Claim-Typ:** {ov.get('claim_type', MISSING)} "
           f"({ov.get('claim_type_reason', 'reason not recorded')})", "",
           f"**Budget / Grenzen:** {ov.get('budget_limits', MISSING)}"
           + (f" ({ov['budget_limits_reason']})"
              if ov.get("budget_limits_reason") else ""), "",
           f"**Fazit:** {ov.get('conclusion', MISSING)}", ""]

    out += ["### C1..CX gesamt (Aggregat tok/s)", ""]
    levels = model.get("levels") or []
    if not levels:
        out.append(f"Keine Concurrency-Reihe ({MISSING}).\n")
    else:
        out += ["| Variante | " + " | ".join(f"C{lv}" for lv in levels) + " |",
                "|---|" + "---:|" * len(levels)]
        for r in model["runs"]:
            vals = [f"{_fmt_opt(r.get('concurrency', {}).get(lv), 1)}"
                    for lv in levels]
            out.append(f"| {r['label']} | " + " | ".join(vals) + " |")
        out.append("")

    out += ["", "**Wichtigste Einschränkungen / Urteil:**", ""]
    out += [f"- {x}" for x in ov["limitations"]] if ov["limitations"] else \
        ["- Keine bekannte Einschränkung aus den Rohdaten."]
    out.append("")

    out += ["## Was wurde gemessen (Varianten-Tabelle)", "",
            "| Variante | Arm | Modell | GPU | Checkpoint | Engine / SHA | Patch | "
            "Methode | Prefill tok/s (Headline) | Decode tok/s | Energie/Token (J/tok) |",
            "|---|---|---|---|---|---|---|---|---:|---:|---:|"]
    for r in model["runs"]:
        meta = r.get("meta") or {}
        out.append(
            f"| {r['label']} | {r.get('arm') or MISSING} | "
            f"{meta.get('model', MISSING)} | {meta.get('gpu', MISSING)} | "
            f"{r.get('server', {}).get('pack_path', MISSING)} | "
            f"{meta.get('engine', MISSING)} / "
            f"{r.get('server', {}).get('binary_sha256', MISSING)} | "
            f"{meta.get('patch', MISSING)} | "
            f"{r.get('prefill_source', MISSING)} / {r.get('decode_source', MISSING)} | "
            f"{_fmt_opt(r.get('prefill_tps'), 1)} | "
            f"{_fmt_opt(r.get('decode_tps'), 1)} | "
            f"{_fmt_opt(r.get('energy_per_token_j'), 4)} |")
    out += ["", "*Hinweis: Tabellenkopf scrollt vertikal mit (Sticky-thead im "
            "horizontalen Scrollcontainer nicht unterstützt); erste Spalte "
            "bleibt beim horizontalen Scrollen fixiert.*", ""]

    out += ["## ABBA / Varianten-Diff (B − A)", ""]
    abba = model.get("abba") or {}
    if not abba.get("rows"):
        out.append(f"Keine vergleichbaren ABBA-/Varianten-Metriken ({MISSING}).\n")
    else:
        out += ["| Baseline | Kandidat | Metrik | n A/B | komplette Zyklen | Mittel A | Mittel B | "
                "Δ abs | Δ % | 95% CI Δ % | Noise-Floor % | Urteil | Richtung |",
                "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|"]
        for row in abba["rows"]:
            direction = "höher besser" if row["higher_is_better"] else "niedriger besser"
            pct = (f"{row['delta_pct']:+.2f}%" if row.get("delta_pct") is not None
                   else MISSING)
            ci = (f"[{row['ci_low_pct']:+.2f}%, {row['ci_high_pct']:+.2f}%]"
                  if row.get("ci_low_pct") is not None
                  and row.get("ci_high_pct") is not None else MISSING)
            noise = (_fmt_opt(row.get("noise_floor_pct"), 2, "%")
                     if row.get("noise_floor_pct") is not None else MISSING)
            verdict = str(row.get("paired_verdict") or MISSING)
            if row.get("stats_reason"):
                verdict += f" ({row['stats_reason']})"
            out.append(
                f"| {row['baseline']} | {row['candidate']} | {row['label']} | "
                f"{row['n_a']}/{row['n_b']} | {row.get('n_complete_cycles', 0)} | "
                f"{_fmt_opt(row.get('mean_a'), 2)} | "
                f"{_fmt_opt(row.get('mean_b'), 2)} | "
                f"{_fmt_opt(row.get('delta_abs'), 3)} | {pct} | {ci} | {noise} | "
                f"{verdict} | {direction} |")
        out.append("")

    out += ["### Drift innerhalb Arm (späterer − früherer Lauf: A2 − A1 / B2 − B1)", ""]
    drift = model.get("drift") or []
    if not drift:
        out.append(f"Keine Drift-Zeilen ({MISSING}).\n")
    else:
        out += ["| Früher | Später | Metrik | Mittel früher | Mittel später | Δ abs | Δ % |",
                "|---|---|---|---:|---:|---:|---:|"]
        for row in drift:
            pct = (f"{row['delta_pct']:+.2f}%" if row.get("delta_pct") is not None
                   else MISSING)
            out.append(f"| {row['baseline']} | {row['candidate']} | {row['label']} | "
                       f"{_fmt_opt(row.get('mean_a'), 2)} | "
                       f"{_fmt_opt(row.get('mean_b'), 2)} | "
                       f"{_fmt_opt(row.get('delta_abs'), 3)} | {pct} |")
        out.append("")

    x_kind = model.get("pareto_x_kind", MISSING)
    y_kind = model.get("pareto_y_kind", MISSING)
    out += [f"## Pareto-Front ({x_kind} × {y_kind})", ""]
    out += [f"| Variante | {x_kind} | {y_kind} | Auf Front | Dominiert von |",
            "|---|---:|---:|---|---|"]
    for p in model.get("pareto") or []:
        out.append(f"| {p['label']} | {_fmt_opt(p.get('x'), 1)} | "
                   f"{_fmt_opt(p.get('y'), 4)} | "
                   f"{'ja' if p.get('on_front') else 'nein'} | "
                   f"{p.get('dominated_by') or '—'} |")
    if model.get("pareto_missing"):
        out += ["", f"**Nicht im Pareto-Plot (fehlende X-Metrik {x_kind}):** "
                + ", ".join(model["pareto_missing"])]
    out += ["", f"*{model.get('pareto_caveat', MISSING)}*", ""]

    out += ["## Wattkurven je GPU (statische Entsprechung zur Animation)", ""]
    out += ["| Variante | GPU | Proben | Letzte W | Peak W | Mittel W |",
            "|---|---|---:|---:|---:|---:|"]
    for r in model["runs"]:
        pm = r.get("power") or {}
        if not pm.get("available"):
            out.append(f"| {r['label']} | {MISSING} | — | — | — | — |")
            continue
        for key, g in (pm.get("gpus") or {}).items():
            out.append(f"| {r['label']} | {key} | {g['n']} | "
                       f"{g['last_w']:.1f} | {g['peak_w']:.1f} | "
                       f"{g['mean_w']:.1f} |")
    out.append("")
    series_rows = _power_series_rows(model)
    out += ["### Watt-Zeitreihe (1-Hz, t_rel_s / W)", ""]
    if series_rows:
        out += ["| Variante | GPU | t_rel_s | Leistung W |",
                "|---|---|---:|---:|"]
        for label, gpu, t, w in series_rows:
            out.append(f"| {label} | {gpu} | {t:.1f} | {w:.1f} |")
    else:
        out.append(f"Keine Watt-Zeitreihe ({MISSING}).")
    out.append("")

    stages = model.get("stages") or []
    out += ["## Energie/Token je Stufe (J/tok)", ""]
    if not stages:
        out.append(f"Keine Stufen-Energiedaten ({MISSING}).\n")
    else:
        out += ["| Variante | " + " | ".join(stages) + " |",
                "|---|" + "---:|" * len(stages)]
        for r in model["runs"]:
            vals = [f"{_fmt_opt(r.get('energy_by_stage', {}).get(s), 4)}"
                    for s in stages]
            out.append(f"| {r['label']} | " + " | ".join(vals) + " |")
        out.append("")

    out += ["## Pflichtfelder und Rohdaten je Variante", ""]
    for r in model["runs"]:
        out += [f"### Variante {r['label']}", ""]
        out += owner_fields_md(r["model"]).splitlines()
        out.append("")
    return "\n".join(out)


def _short_gpu_label(gpu: Any) -> str:
    text = str(gpu or "").strip()
    if not text or text == MISSING:
        return MISSING
    parts = [p.strip() for p in text.split("·") if p.strip()]
    short = []
    for part in parts:
        part = re.sub(r"^NVIDIA\s+", "", part)
        short.append(" ".join(part.split()[:3]))
    return " · ".join(short) or MISSING


def _short_path_label(path: Any) -> str:
    text = str(path or "").strip()
    if not text or text == MISSING:
        return MISSING
    bits = [b for b in text.rstrip("/").split("/") if b]
    return "/".join(bits[-2:]) if len(bits) >= 2 else text


def _short_patch_label(patch: Any) -> str:
    text = str(patch or "").strip()
    if not text or text == MISSING:
        return MISSING
    prs = list(dict.fromkeys(re.findall(r"PR-\d+", text)))
    if prs:
        return ", ".join(prs)
    return text if len(text) <= 28 else text[:27].rstrip() + "…"


def render_comparison_html(model: dict) -> str:
    ov = _comparison_overview(model)
    runs = model["runs"]
    # Overview table: everything a decision needs in the first viewport.
    ov_rows = []
    for r in runs:
        meta = r.get("meta") or {}
        engine = str(meta.get("engine", MISSING))
        patch = _short_patch_label(meta.get("patch", MISSING))
        ov_rows.append(
            f"<tr><td><strong>{_esc(r['label'])}</strong><br>"
            f"<small>Arm {_esc(r.get('arm') or MISSING)}</small></td>"
            f"<td>{_esc(meta.get('model', MISSING))}</td>"
            f"<td><span class=\"nowrap\">{_esc(_short_gpu_label(meta.get('gpu', MISSING)))}</span></td>"
            f"<td>{_esc(_short_path_label(r.get('server', {}).get('pack_path', MISSING)))}"
            f"<br><small>{_esc(engine)} · <span class=\"nowrap\">{_esc(patch)}</span></small></td>"
            f"<td>{_esc(r.get('prefill_source', MISSING))}<br>"
            f"<small>{_esc(r.get('decode_source', MISSING))}</small></td>"
            f"<td class=\"num\">{_esc(_fmt_opt(r.get('prefill_tps'), 1))}</td>"
            f"<td class=\"num\">{_esc(_fmt_opt(r.get('decode_tps'), 1))}</td>"
            f"<td class=\"num\">{_esc(_fmt_opt(r.get('energy_per_token_j'), 4))}</td></tr>")
    ov_table = (
        '<div class="table-caption">Was wurde gemessen '
        '(Variante, Modell, GPU, Checkpoint/Engine/Patch, Quelle, Headline; '
        'Kurzform – vollständig im Pflichtfeldblock)</div>'
        '<div class="tscroll"><table>'
        '<thead><tr><th>Variante</th><th>Modell</th><th>GPU</th>'
        '<th>Checkpoint / Engine / Patch</th>'
        '<th>Methode (Quelle)</th><th>Prefill tok/s (Headline)</th>'
        '<th>Decode tok/s</th><th>Energie/Token (J/tok)</th></tr></thead>'
        '<tbody>' + "".join(ov_rows) + "</tbody></table></div>"
        '<p class="note">Kurzform fuer den Tabellenscan; volle GPU-/Pfad-/SHA-/'
        'Patch-Bezeichnungen stehen im Pflichtfeldblock je Variante.</p>'
        '<p class="note b4-table-sticky-note">Hinweis: Tabellenkopf scrollt '
        'vertikal mit (Sticky-thead im horizontalen Scrollcontainer nicht '
        'unterstützt); erste Spalte bleibt beim horizontalen Scrollen '
        'fixiert.</p>')
    cards = "".join(
        f'<div class="b4-kpi"><span class="k">{_esc(k)}</span>'
        f'<strong>{_esc(v)}</strong></div>'
        for k, v in (
            ("Varianten", str(len(runs))),
            ("Schnellste (Prefill)", str(ov["fastest"] or MISSING)),
            ("Sparsamste (Energie)", str(ov["leanest"] or MISSING)),
            ("ABBA/Diff-Zeilen", str(len((model.get("abba") or {}).get("rows") or []))),
        ))
    limits = ov["limitations"]
    lim_html = ("<ul>" + "".join(f"<li>{_esc(x)}</li>" for x in limits) +
                "</ul>") if limits else \
        '<p class="note">Keine bekannte Einschränkung aus den Rohdaten.</p>'

    abba = model.get("abba") or {}
    if abba.get("rows"):
        abba_rows = []
        for row in abba["rows"]:
            direction = "höher besser" if row["higher_is_better"] else "niedriger besser"
            pct = (f"{row['delta_pct']:+.2f}%" if row.get("delta_pct") is not None
                   else MISSING)
            ci = (f"[{row['ci_low_pct']:+.2f}%, {row['ci_high_pct']:+.2f}%]"
                  if row.get("ci_low_pct") is not None
                  and row.get("ci_high_pct") is not None else MISSING)
            noise = (_fmt_opt(row.get("noise_floor_pct"), 2, "%")
                     if row.get("noise_floor_pct") is not None else MISSING)
            verdict = str(row.get("paired_verdict") or MISSING)
            if row.get("stats_reason"):
                verdict += f" ({row['stats_reason']})"
            abba_rows.append(
                f"<tr><td>{_esc(row['baseline'])}</td>"
                f"<td>{_esc(row['candidate'])}</td>"
                f"<td>{_esc(row['label'])}</td>"
                f"<td class=\"num\">{row['n_a']}/{row['n_b']}</td>"
                f"<td class=\"num\">{row.get('n_complete_cycles', 0)}</td>"
                f"<td class=\"num\">{_esc(_fmt_opt(row.get('mean_a'), 2))}</td>"
                f"<td class=\"num\">{_esc(_fmt_opt(row.get('mean_b'), 2))}</td>"
                f"<td class=\"num\">{_esc(_fmt_opt(row.get('delta_abs'), 3))}</td>"
                f"<td class=\"num\">{_esc(pct)}</td>"
                f"<td class=\"num\">{_esc(ci)}</td>"
                f"<td class=\"num\">{_esc(noise)}</td>"
                f"<td>{_esc(verdict)}</td><td>{direction}</td></tr>")
        abba_html = ('<div class="tscroll"><table><caption>ABBA / Varianten-Diff '
                     '(B − A; gepaarte komplette Zyklen, 95%-CI)</caption><thead><tr>'
                     '<th>Baseline</th><th>Kandidat</th><th>Metrik</th>'
                     '<th>n A/B</th><th>Komplette Zyklen</th><th>Mittel A</th>'
                     '<th>Mittel B</th><th>Δ abs</th><th>Δ %</th>'
                     '<th>95% CI Δ %</th><th>Noise-Floor %</th><th>Urteil</th>'
                     '<th>Richtung</th></tr></thead>'
                     '<tbody>' + "".join(abba_rows) + "</tbody></table></div>")
    else:
        abba_html = f'<p class="note">ABBA-/Varianten-Diff: {MISSING}.</p>'
    drift = model.get("drift") or []
    if drift:
        d_rows = []
        for row in drift:
            pct = (f"{row['delta_pct']:+.2f}%"
                   if row.get("delta_pct") is not None else MISSING)
            d_rows.append(
                f"<tr><td>{_esc(row['baseline'])}</td>"
                f"<td>{_esc(row['candidate'])}</td>"
                f"<td>{_esc(row['label'])}</td>"
                f"<td class=\"num\">{_esc(_fmt_opt(row.get('mean_a'), 2))}</td>"
                f"<td class=\"num\">{_esc(_fmt_opt(row.get('mean_b'), 2))}</td>"
                f"<td class=\"num\">{_esc(_fmt_opt(row.get('delta_abs'), 3))}</td>"
                f"<td class=\"num\">{_esc(pct)}</td></tr>")
        drift_html = ('<div class="tscroll"><table><caption>Drift innerhalb Arm '
                      '(späterer − früherer Lauf: A2 − A1 / B2 − B1)</caption>'
                      '<thead><tr><th>Früher</th><th>Später</th><th>Metrik</th>'
                      '<th>Mittel früher</th><th>Mittel später</th>'
                      '<th>Δ abs</th><th>Δ %</th></tr></thead><tbody>'
                      + "".join(d_rows) + "</tbody></table></div>")
    else:
        drift_html = (f'<p class="note">Drift innerhalb Arm (A2 − A1 / B2 − B1): '
                      f'{MISSING}.</p>')

    levels = model.get("levels") or []
    if levels:
        head = "".join(f"<th>C{_esc(lv)}</th>" for lv in levels)
        rows = []
        for r in runs:
            cells = "".join(
                f"<td class=\"num\">{_esc(_fmt_opt(r.get('concurrency', {}).get(lv), 1))}</td>"
                for lv in levels)
            rows.append(f"<tr><td>{_esc(r['label'])}</td>{cells}</tr>")
        conc_html = ('<div class="tscroll"><table><caption>C1..CX gesamt '
                     '(Aggregat tok/s je Variante)</caption><thead><tr>'
                     '<th>Variante</th>' + head + "</tr></thead><tbody>"
                     + "".join(rows) + "</tbody></table></div>")
    else:
        conc_html = (f'<p class="note">C1..CX: {MISSING} (keine '
                     'Concurrency-Reihe in den Rohdaten).</p>')

    stages = model.get("stages") or []
    if stages:
        head = "".join(f"<th>{_esc(s)}</th>" for s in stages)
        rows = []
        for r in runs:
            cells = "".join(
                f"<td class=\"num\">{_esc(_fmt_opt(r.get('energy_by_stage', {}).get(s), 4))}</td>"
                for s in stages)
            rows.append(f"<tr><td>{_esc(r['label'])}</td>{cells}</tr>")
        energy_html = ('<div class="tscroll"><table><caption>Energie/Token je '
                       'Stufe (J/tok)</caption><thead><tr><th>Variante</th>'
                       + head + "</tr></thead><tbody>" + "".join(rows)
                       + "</tbody></table></div>")
    else:
        energy_html = (f'<p class="note">Energie/Token je Stufe: {MISSING} '
                       '(keine Stufen-Energiedaten in den Rohdaten).</p>')

    power_rows = []
    for r in runs:
        pm = r.get("power") or {}
        if pm.get("available"):
            for key, g in pm.get("gpus", {}).items():
                power_rows.append(
                    f"<tr><td>{_esc(r['label'])}</td><td>{_esc(key)}</td>"
                    f"<td class=\"num\">{g['n']}</td><td class=\"num\">{g['last_w']:.1f}</td>"
                    f"<td class=\"num\">{g['peak_w']:.1f}</td><td class=\"num\">{g['mean_w']:.1f}</td></tr>")
        else:
            power_rows.append(
                f"<tr><td>{_esc(r['label'])}</td><td>{MISSING}</td>"
                f"<td>—</td><td>—</td><td>—</td><td>—</td></tr>")
    power_table = ('<div class="tscroll"><table><caption>Wattkurve je GPU '
                   '(statische Tabelle, gleiche Daten wie die Animation)</caption>'
                   '<thead><tr><th>Variante</th><th>GPU</th><th>Proben</th>'
                   '<th>Letzte W</th><th>Peak W</th><th>Mittel W</th></tr></thead>'
                   '<tbody>' + "".join(power_rows) + "</tbody></table></div>")

    x_kind = model.get("pareto_x_kind", MISSING)
    y_kind = model.get("pareto_y_kind", MISSING)
    pareto_rows = []
    for p in model.get("pareto") or []:
        pareto_rows.append(
            f"<tr><td>{_esc(p['label'])}</td>"
            f"<td class=\"num\">{_esc(_fmt_opt(p.get('x'), 1))}</td>"
            f"<td class=\"num\">{_esc(_fmt_opt(p.get('y'), 4))}</td>"
            f"<td>{'ja' if p.get('on_front') else 'nein'}</td>"
            f"<td>{_esc(p.get('dominated_by') or '—')}</td></tr>")
    pareto_missing_html = ""
    if model.get("pareto_missing"):
        pareto_missing_html = (
            f'<p class="note b4-pareto-missing"><strong>Nicht im Pareto-Plot '
            f'(fehlende X-Metrik {_esc(x_kind)}):</strong> '
            + _esc(", ".join(model["pareto_missing"])) + "</p>")
    pareto_table = ('<div class="tscroll"><table><caption>Pareto-Front '
                    f'({_esc(x_kind)} × {_esc(y_kind)})</caption><thead><tr>'
                    f'<th>Variante</th><th>{_esc(x_kind)}</th>'
                    f'<th>{_esc(y_kind)}</th>'
                    '<th>Auf Front</th><th>Dominiert von</th></tr></thead><tbody>'
                    + "".join(pareto_rows) + "</tbody></table></div>"
                    + pareto_missing_html)

    series_rows = _power_series_rows(model)
    if series_rows:
        ts_rows = "".join(
            f"<tr><td>{_esc(lbl)}</td><td>{_esc(gpu)}</td>"
            f"<td class=\"num\">{t:.1f}</td>"
            f"<td class=\"num\">{w:.1f}</td></tr>"
            for lbl, gpu, t, w in series_rows)
        power_series_html = (
            '<div class="tscroll"><table><caption>Watt-Zeitreihe '
            '(1-Hz, t_rel_s / W)</caption><thead><tr><th>Variante</th>'
            '<th>GPU</th><th>t_rel_s</th><th>Leistung W</th></tr></thead>'
            '<tbody>' + ts_rows + "</tbody></table></div>")
    else:
        power_series_html = (f'<p class="note">Watt-Zeitreihe: {MISSING}.</p>')

    watt_gif_parts = animated_watt_gif_parts(runs)
    gif_html = ""
    if watt_gif_parts:
        gif_html = _gif_figure_html(
            "bb-gif-watt-comparison",
            "Animierte Wattkurve (Playhead über die Zeit)",
            "Animierte Wattkurve je GPU mit Playhead; erster Frame zeigt alle "
            "Kurven und Endwerte, die Tabelle nennt alle Zahlen",
            watt_gif_parts,
            "Die statische SVG-Kurve und die Tabelle zeigen dieselben Werte.")
    else:
        gif_html = (f'<p class="note">Animierte Wattkurve: {MISSING} '
                    '(keine Leistungsreihe).</p>')
    pareto_gif_parts = animated_pareto_gif_parts(model.get("pareto") or [])
    pareto_gif_html = ""
    if pareto_gif_parts:
        pareto_gif_html = _gif_figure_html(
            "bb-gif-pareto",
            "Animierte Pareto-Front (Varianten erscheinen nacheinander)",
            "Animierte Pareto-Punkte je Variante; erster Frame zeigt alle "
            "Punkte, die Tabelle nennt alle Werte",
            pareto_gif_parts,
            "Das statische SVG und die Tabelle zeigen dieselben Punkte.")

    run_details = []
    for r in runs:
        run_details.append(
            f'<details class="b4-run" open><summary>Pflichtfelder — '
            f'{_esc(r["label"])}</summary>'
            + owner_fields_html(r["model"]) + "</details>")

    css = (
        ":root{--s1:#d73250;--s2:#087da9;--dot:#545869;--surface:#fff;"
        "--ink:#16171c;--ink2:#454957;--muted:#626775;--border:#dadde4;"
        "--grid:#ebecf0;--axis:#c6c9d2}"
        "*{box-sizing:border-box}code{overflow-wrap:anywhere}"
        "body{background:#f6f7f9;color:var(--ink);font:15px/1.5 system-ui,"
        "-apple-system,'Segoe UI',sans-serif;margin:0;padding:20px 3vw 56px}"
        ".wrap{max-width:1320px;margin:auto;display:flex;flex-direction:column;"
        "gap:14px}.wrap>*{min-width:0}"
        "header,section{background:var(--surface);border:1px solid var(--border);"
        "border-radius:12px;padding:16px 18px;min-width:0}"
        "h1{font-size:clamp(25px,3vw,34px);line-height:1.15;margin:0 0 8px;"
        "letter-spacing:-.02em}h2{font:600 19px/1.3 system-ui,sans-serif;"
        "margin:0 0 8px}h3{font:600 15px/1.3 system-ui,sans-serif;margin:14px 0 6px}"
        ".note,.src,small{font-size:12px;color:var(--muted)}"
        ".finding{font-size:15px;line-height:1.5;color:var(--ink2);margin:6px 0 12px}"
        ".decision-context{font-size:12px;line-height:1.4;color:var(--ink2);margin:2px 0 6px}"
        ".axis-caption{font-size:11.5px;line-height:1.35;color:var(--muted);"
        "margin:4px 0 0}"
        ".b4-chart .tick{font-size:11px}.b4-chart .lab{font-size:12px}"
        ".b4-conclusion{font-size:13px;line-height:1.4;margin:4px 0 8px}"
        ".b4-caveat{border-left:3px solid var(--axis);padding-left:8px}"
        ".b4-kpis{display:flex;flex-wrap:wrap;gap:10px;margin:10px 0 14px}"
        ".b4-kpi{flex:1 1 190px;min-width:0;border:1px solid var(--border);"
        "border-radius:10px;padding:11px 13px;background:#fafbfc}"
        ".b4-kpi .k{display:block;font-size:12px;color:var(--muted)}"
        ".b4-kpi strong{display:block;font-size:20px;line-height:1.25;"
        "overflow-wrap:anywhere}"
        ".b4-limits ul{margin:6px 0 0 20px;padding:0}"
        ".tscroll{overflow-x:auto;max-width:100%;width:100%;padding-bottom:8px;"
        "scrollbar-width:auto;scrollbar-color:var(--axis) var(--grid)}"
        "table{border-collapse:collapse;width:100%;font:13px/1.45 ui-monospace,"
        "monospace;margin-bottom:12px}"
        ".b4-overview-table table{min-width:820px}"
        ".b4-overview-table th,.b4-overview-table td{overflow-wrap:normal;"
        "word-break:normal}"
        ".b4-overview-table thead th{white-space:normal;letter-spacing:0}"
        ".b4-overview-table td small{font-weight:400;color:var(--muted)}"
        ".b4-overview-table .nowrap{white-space:nowrap}"
        "caption,.table-caption{text-align:left;font:600 13px/1.4 system-ui,"
        "sans-serif;padding:4px 0 8px;white-space:normal;overflow-wrap:anywhere}"
        ".table-caption{display:block}"
        "th,td{padding:8px 12px 8px 0;text-align:right;vertical-align:top;"
        "white-space:normal;overflow-wrap:anywhere}"
        "td.num,th.num{white-space:nowrap;overflow-wrap:normal}"
        "thead th{white-space:nowrap}"
        "th:first-child,td:first-child{text-align:left;position:sticky;left:0;"
        "z-index:1;background:var(--surface)}"
        "thead th{position:sticky;top:0;z-index:2;background:var(--surface);"
        "color:var(--muted);font:600 11px/1.3 ui-monospace,monospace;"
        "letter-spacing:.05em;text-transform:uppercase;"
        "border-bottom:1px solid var(--axis)}"
        "tbody tr+tr td{border-top:1px solid var(--grid)}"
        ".missing{color:#a3263f}"
        ".data-status{font-size:12px;color:var(--muted);margin:2px 0 6px}"
        ".data-status.synth{color:#a3263f;font-weight:600}"
        ".file-size{white-space:nowrap}"
        ".b4-chart-card{background:var(--surface);border:1px solid var(--border);"
        "border-radius:10px;padding:14px 16px;margin:0 0 12px;min-width:0}"
        "figcaption .t{font:600 15px/1.3 system-ui,sans-serif}"
        ".legend{display:flex;gap:6px 18px;flex-wrap:wrap;margin:6px 0;font-size:12px}"
        ".swatch{display:inline-block;width:9px;height:9px;border-radius:2px;"
        "margin-right:6px}"
        ".b4-chart{display:block;max-width:100%;height:auto}"
        ".chart-data{background:transparent;border:0;border-radius:0;box-shadow:none;"
        "padding:0;margin:8px 0 0}.chart-data>summary{cursor:pointer;font-weight:600;"
        "padding:8px 0}.chart-text{font-size:12px;color:var(--ink2);margin:6px 0 0}"
        ".b4-chart text,.b4-gif{font-family:ui-monospace,monospace}"
        ".tick{font-size:11px;fill:var(--muted)}"
        ".axtitle{font-size:11px;fill:var(--muted);letter-spacing:.04em}"
        ".lab{font-size:12px;fill:var(--ink2)}"
        ".gridline{stroke:var(--grid);stroke-width:1}"
        ".b4-gif{display:block;max-width:100%;height:auto;border-radius:6px}"
        ".gif-motion-control{display:inline-flex;align-items:center;justify-content:center;"
        "min-width:32px;min-height:32px;margin:4px 0;padding:4px 10px;border:1px solid var(--border);"
        "border-radius:8px;background:var(--surface);color:var(--ink);font:600 12px/1 system-ui;"
        "cursor:pointer}.gif-motion-control:focus-visible{outline:2px solid var(--s2);outline-offset:2px}"
        ".b4-motion-note{display:none}"
        "@media (prefers-reduced-motion: reduce){.b4-motion-note{display:block}}"
        "details.b4-owner>summary{cursor:pointer;font-weight:600;padding:6px 0}"
        "details.b4-run{border-top:1px solid var(--grid);padding:6px 0}"
        "@media (max-width:1100px){.tscroll::before{content:'↔ Tabelle "
        "horizontal scrollbar';display:block;font-size:11px;color:var(--muted);"
        "padding:2px 0 4px;position:sticky;left:0}}"
        "@media (max-width:760px){body{padding:10px 10px 32px}"
        "header,section{padding:10px}h1{font-size:23px;margin:0 0 4px}"
        "header .note{font-size:11px;margin:2px 0 4px}"
        ".finding{font-size:13px;line-height:1.35;margin:4px 0 6px}"
        ".decision-context{font-size:10px;line-height:1.3;margin:2px 0 4px}"
        ".b4-conclusion{font-size:11.5px;line-height:1.3;margin:3px 0 5px}"
        ".b4-kpis{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));"
        "gap:5px;margin:6px 0 8px}.b4-kpi{padding:6px 7px}"
        ".b4-kpi .k{font-size:10px}.b4-kpi strong{font-size:15px}"
        ".b4-chart-card{padding:8px 8px;margin-bottom:8px}"
        ".b4-chart .tick{font-size:27px}"
        ".b4-chart .lab{font-size:24px}"
        ".axis-caption{font-size:11px}.tscroll{overflow-x:auto}"
        ".b4-overview-table th,.b4-overview-table td{padding-left:8px;"
        "padding-right:4px}"
        "td:first-child,th:first-child{position:sticky;left:0;z-index:1;"
        "background:var(--surface)}.b4-limits ul{margin:4px 0 0 18px}}"
    )
    first_ov = (((runs[0].get("model") or {}).get("overview")) or {}) if runs else {}
    compare_context = (
        f'<p class="decision-context"><strong>Modell:</strong> '
        f'{_esc(first_ov.get("model", MISSING))} · <strong>GPU:</strong> '
        f'{_esc(first_ov.get("gpu", MISSING))} · <strong>Engine/Patch:</strong> '
        f'{_esc(first_ov.get("engine", MISSING))}; '
        f'{_esc(first_ov.get("patches", MISSING))} · <strong>Methode:</strong> '
        f'{_esc(first_ov.get("method", MISSING))}</p>')
    body = (
        "<!doctype html><html lang=\"de\"><head><meta charset=\"utf-8\">"
        "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">"
        "<title>BetterBench Vergleichsbericht</title><style>" + css +
        "</style></head><body><div class=\"wrap\">"
        "<header><h1>BetterBench — Vergleichsbericht</h1>"
        "<p class=\"note\">Ein-Datei-HTML (CSS inline, GIFs als data:-URI, "
        "keine externen Referenzen). Erzeugt aus gespeicherten Rohdaten; "
        "dieselben Aussagen stehen im Markdown-Bericht. "
        "<span class=\"file-size\">Dateigröße: __FILESIZE__</span></p>"
        f"<p class=\"data-status{' synth' if ov.get('synthetic') else ''}\">"
        f"<strong>Datenstatus:</strong> {_esc(ov.get('data_status', MISSING))}</p>"
        "<h2>Überblick: was wurde gemessen</h2>"
        "<div class=\"b4-overview\">"
        f"<p class=\"finding b4-verdict\">{_esc(ov['verdict'])}</p>"
        + compare_context +
        f"<p class=\"finding b4-conclusion\"><strong>Fazit:</strong> "
        f"{_esc(ov.get('conclusion', MISSING))}</p>"
        f"<div class=\"b4-kpis\">{cards}</div></div>"
        + render_concurrency_svg(runs) + conc_html
        + "<section class=\"b4-limits\"><h3>Wichtigste Einschränkungen / Urteil</h3>"
        + lim_html + "</section></header>"
        "<section class=\"b4-overview-table\"><h2>Was wurde gemessen "
        "(Varianten-Tabelle)</h2>"
        + ov_table + "</section>"
        "<section><h2>Details: ABBA / Varianten-Diff</h2>"
        + abba_html + drift_html + "</section>"
        f"<section><h2>Details: Pareto ({_esc(x_kind)} × {_esc(y_kind)})</h2>"
        + f"<p class=\"note b4-caveat\">{_esc(model.get('pareto_caveat', MISSING))}</p>"
        + render_pareto_svg(model["pareto"]) + pareto_gif_html
        + pareto_table + "</section>"
        "<section><h2>Details: Wattkurven je GPU</h2>"
        + render_watt_svg(runs) + gif_html + power_table
        + power_series_html + "</section>"
        "<section><h2>Details: Energie/Token je Stufe</h2>"
        + energy_html + "</section>"
        "<section><h2>Details: Pflichtfelder und Rohdaten</h2>"
        + "".join(run_details) + "</section>"
        "</div><script>'use strict';"
        "const gifImages=Array.from(document.querySelectorAll('.b4-gif[data-bb-gif-static]'));"
        "const gifButtons=Array.from(document.querySelectorAll('[data-bb-gif-toggle]'));"
        "const reducedMotion=window.matchMedia('(prefers-reduced-motion: reduce)');"
        "function setGifPaused(img,paused){img.src=paused?img.dataset.bbGifStatic:img.dataset.bbGifAnimated;"
        "const button=gifButtons.find(b=>b.dataset.bbGifToggle===img.id);"
        "if(button){button.textContent=paused?'Play':'Pause';"
        "button.setAttribute('aria-label',paused?'Play animation':'Pause animation');"
        "button.setAttribute('aria-pressed',paused?'false':'true');}}"
        "gifButtons.forEach(button=>button.addEventListener('click',()=>{"
        "const img=document.getElementById(button.dataset.bbGifToggle);"
        "if(img)setGifPaused(img,button.getAttribute('aria-pressed')==='true');}));"
        "if(reducedMotion.matches)gifImages.forEach(img=>setGifPaused(img,true));"
        "if(reducedMotion.addEventListener)reducedMotion.addEventListener('change',e=>{"
        "if(e.matches)gifImages.forEach(img=>setGifPaused(img,true));});"
        "</script></body></html>")
    return finalize_file_size(body)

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
def load_provenance(source_path: str | None) -> dict | None:
    """Load sibling ``provenance.json`` for a report path, if it exists."""
    if not source_path:
        return None
    path = Path(source_path)
    if path.is_dir():
        path = path / "provenance.json"
    elif path.name != "provenance.json":
        path = path.parent / "provenance.json"
    if not path.is_file():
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


def build_run_b4(results: dict, provenance: dict | None = None) -> dict:
    """Model shared by HTML and Markdown for the owner-required fields."""
    results = results if isinstance(results, dict) else {}
    prov = provenance if isinstance(provenance, dict) else None
    sv = server_values(results, prov)
    gpus = _gpu_list(sv)
    pm = power_model(results)
    erows = energy_rows(results)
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
         "value": f"{MISSING} (keine verifizierte Server-Telemetrie; ein "
                  "Stock-Sample ist keine Demand-Hit-Rate)"},
        {"key": "residency_volume", "label": "KV-/Expert-Residency-Volumen",
         "value": f"{MISSING} (keine Server-KV-/Expert-Volumina im "
                  "Rohergebnis; kein Client-History-/VRAM-Proxy)"},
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
    env = results.get("env") if isinstance(results.get("env"), dict) else {}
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
    overview = {
        "model": _clean(env.get("model")),
        "endpoint": _clean(env.get("endpoint")),
        "host": _clean(sv.get("host")),
        "timestamp": _clean(env.get("timestamp") or sv.get("timestamp")),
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
        "limitations": limits,
        "verdict": _run_verdict(pref, dec, ept, limits),
        "concurrency": _concurrency_series(results),
        "synthetic": synthetic,
        "data_status": ("synthetisch / kein Hardwarelauf" if synthetic
                        else "gespeicherte Rohdaten"),
    }
    peer = _peer_metrics(results)
    return {
        "source": source,
        "server_values": sv,
        "owner_fields": rows,
        "power": pm,
        "energy_rows": erows,
        "energy_total_per_token": (ept, ept_src),
        "overview": overview,
        "peer": peer,
        "peer_group_id": peer["peer_group_id"],
        "peer_group_agg_output_tps": peer["peer_group_agg_output_tps"],
        "peer_group_common_wall_ms": peer["peer_group_common_wall_ms"],
        "missing": peer["missing"],
        "fairness": _fairness_for(results),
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
         _fair_num(fair.get("useful_completions_per_s"), 4)),
        ("Productive output tokens/s",
         _fair_num(fair.get("productive_output_tokens_per_s"), 2)),
        ("Compaction summary tokens/s",
         _fair_num(fair.get("compaction_summary_tokens_per_s"), 2)),
        ("Energie pro nützlichem Task (J)",
         _fair_num(fair.get("energy_per_useful_task_j"), 4,
                   fair.get("energy_reason"))),
        ("Energie gesamt (J)", _fair_num(fair.get("energy_j"), 2)),
        ("Energie-Abdeckung", _fair_num(fair.get("energy_coverage_fraction"), 3)),
        ("min/max Rate", _fair_num(fair.get("min_max_ratio"), 4)),
        ("matched_strata", ", ".join(fair.get("matched_strata") or []) or MISSING),
    ]


def _fairness_html(fair: dict | None) -> str:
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
        f"<td class=\"num\">{_esc(_fair_num(entry.get('useful_rate_c'), 4))}</td>"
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
           + pa_rows + '</tbody></table></div>' if pa_rows else '')
        + ('<div class="tscroll"><table><caption>C1..CX Scaling</caption><thead><tr>'
           '<th>Level</th><th>useful_rate_c</th><th>dwell_s</th>'
           '<th>status/reason</th></tr></thead><tbody>'
           + sc_rows + '</tbody></table></div>' if sc_rows else '')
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


def _fairness_md(fair: dict | None) -> str:
    if not isinstance(fair, dict):
        return ""
    out = ["### Fairness, useful completions und Energie", "",
           "| Feld | Wert |", "|---|---|"]
    for label, value in _fairness_core_rows(fair):
        out.append(f"| {label} | {value} |")
    per_agent = fair.get("per_agent") or {}
    if per_agent:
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
    if scaling:
        out += ["", "| Level | useful_rate_c | dwell_s | status/reason |",
                "|---|---:|---:|---|"]
        for lv, entry in sorted(scaling.items(), key=lambda kv: int(kv[0])):
            if not isinstance(entry, dict):
                continue
            reason = (f" — {entry.get('reason')}" if entry.get("reason") else "")
            out.append(
                f"| C{entry.get('level', lv)} | "
                f"{_fair_num(entry.get('useful_rate_c'), 4)} | "
                f"{_fair_num(entry.get('dwell_s'), 3)} | "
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
        row("Host / Zeit", f"{ov.get('host', MISSING)} · "
                           f"{ov.get('timestamp', MISSING)}"),
    ]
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
    context = (
        f'<p class="decision-context"><strong>Modell:</strong> '
        f'{_esc(ov.get("model", MISSING))} · <strong>GPU:</strong> '
        f'{_esc(ov.get("gpu", MISSING))} · <strong>Engine/Patch:</strong> '
        f'{_esc(ov.get("engine", MISSING))}; '
        f'{_esc(ov.get("patches", MISSING))} · <strong>Methode:</strong> '
        f'{_esc(ov.get("method", MISSING))}</p>')
    return (
        '<section class="b4 b4-overview">'
        '<h2>Überblick: was wurde gemessen</h2>'
        f'<p class="data-status{status_cls}"><strong>Datenstatus:</strong> '
        f'{_esc(status)}</p>'
        f'<p class="finding b4-verdict">{_esc(ov.get("verdict", MISSING))}</p>'
        + context
        + f'<div class="b4-kpis">{cards}</div>'
        + chart + c1_html
        + '<div class="tscroll"><table class="kv"><caption>Messgegenstand</caption>'
        '<thead><tr><th>Feld</th><th>Wert</th></tr></thead><tbody>'
        + "".join(meta_rows) + "</tbody></table></div>"
        + '<div class="b4-limits"><h3>Wichtigste Einschränkungen / Urteil</h3>'
        + lim_html + "</div>"
        + _fairness_html(model.get("fairness"))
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
    out += ["", "| Messgegenstand | Wert |", "|---|---|",
            f"| Modell | {ov.get('model', MISSING)} |",
            f"| GPU | {ov.get('gpu', MISSING)} |",
            f"| Checkpoint | {ov.get('checkpoint', MISSING)} · SHA {ov.get('checkpoint_sha', MISSING)} |",
            f"| Engine | {ov.get('engine', MISSING)} · SHA {ov.get('engine_sha', MISSING)} |",
            f"| Getestete PR-Patches | {ov.get('patches', MISSING)} |",
            f"| Methode | {ov.get('method', MISSING)} |",
            f"| Host / Zeit | {ov.get('host', MISSING)} · {ov.get('timestamp', MISSING)} |"]
    limits = ov.get("limitations") or []
    out += ["", "**Wichtigste Einschränkungen / Urteil:**", ""]
    out += [f"- {x}" for x in limits] if limits else ["- Keine bekannte Einschränkung aus den Rohdaten."]
    out.append("")
    fair_md = _fairness_md(model.get("fairness"))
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


def render_run_b4_html(results: dict, provenance: dict | None = None) -> str:
    """Combined owner-fields + power/energy HTML section (details area)."""
    model = build_run_b4(results, provenance)
    pm = model["power"]
    single_label = str((model.get("overview") or {}).get("model") or "Lauf")
    parts = [owner_fields_html(model)]
    parts.append('<section class="b4 b4-power"><h2>Leistung, Wattkurve und Energie</h2>')
    if pm.get("available") and pm.get("gpus"):
        parts.append(render_watt_svg([{"label": single_label, "power": pm}]))
        gif = animated_watt_gif([{"label": single_label, "power": pm}])
        if gif:
            parts.append(
                '<figure class="b4-chart-card"><figcaption><span class="t">'
                'Animierte Wattkurve (Playhead über die Zeit)</span></figcaption>'
                f'<img class="b4-gif" src="data:image/gif;base64,{base64.b64encode(gif).decode()}" '
                'alt="Animierte Wattkurve je GPU mit Playhead; erste Frame zeigt alle Kurven">'
                '<p class="note b4-motion-note">Animation ausgeblendet '
                '(prefers-reduced-motion); statische SVG-Kurve und Tabelle zeigen '
                'dieselben Werte.</p></figure>')
    else:
        parts.append(f'<p class="note">Wattkurve: {MISSING} '
                     f'({_esc(pm.get("reason") or "kein Power-Log geliefert")}).</p>')
    parts.append(_power_series_table_html(
        _power_series_rows_from_power(pm, single_label)))
    parts.append(energy_table_html(model))
    parts.append("</section>")
    return "\n".join(parts)


def render_run_b4_markdown(results: dict, provenance: dict | None = None) -> str:
    model = build_run_b4(results, provenance)
    out = render_run_overview_md(model)
    out += "\n" + owner_fields_md(model)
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
    return out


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
    }


def build_abba_diff(records: list[dict]) -> dict:
    """ABBA/variant diff table B - A for prefill, decode and energy/token.

    Accepts either explicit ABBA arms (A1/A2 vs B1/B2) or arbitrary variant
    labels (first variant is the baseline, every other variant is compared
    against it).  Simple arm means are reported with raw per-block values.
    """
    if not records:
        return {"baseline": MISSING, "candidate": MISSING, "rows": [],
                "mode": "none", "groups": {}}
    arms: dict[str, list[dict]] = {"A": [], "B": []}
    for rec in records:
        arm = rec.get("arm") or _arm_of(str(rec.get("label", "")))
        if arm in arms:
            arms[arm].append(rec)
    if arms["A"] and arms["B"]:
        groups = [("A", arms["A"], "B", arms["B"])]
        mode = "abba"
    else:
        labels: list[str] = []
        by_label: dict[str, list[dict]] = {}
        for rec in records:
            lbl = str(rec.get("label") or MISSING)
            if lbl not in by_label:
                labels.append(lbl)
                by_label[lbl] = []
            by_label[lbl].append(rec)
        if len(labels) < 2:
            return {"baseline": labels[0] if labels else MISSING,
                    "candidate": MISSING, "rows": [], "mode": "single",
                    "groups": {l: by_label[l] for l in labels}}
        groups = [(labels[0], by_label[labels[0]], lbl, by_label[lbl])
                  for lbl in labels[1:]]
        mode = "variants"

    rows: list[dict] = []
    stage_names: list[str] = []
    for rec in records:
        for stage in (rec.get("energy_by_stage") or {}):
            if stage not in stage_names:
                stage_names.append(stage)
    for baseline, a_recs, candidate, b_recs in groups:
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


def _svg_axes(width: int, height: int, pad: dict, xr, yr, xlabel, ylabel,
              *, xtick_values=None, xtick_labels=None, ytick_count: int = 5):
    x0, x1 = xr
    y0, y1 = yr

    def sx(v):
        return pad["l"] + (width - pad["l"] - pad["r"]) * (
            (v - x0) / ((x1 - x0) or 1.0))

    def sy(v):
        return height - pad["b"] - (height - pad["t"] - pad["b"]) * (
            (v - y0) / ((y1 - y0) or 1.0))

    parts = [f'<svg class="b4-chart" viewBox="0 0 {width} {height}" '
             f'width="100%" height="{height}" role="img" '
             f'aria-label="{_esc(xlabel)} gegen {_esc(ylabel)}">']
    yvals, ylabs = _axis_tick_values(y0, y1, ytick_count)
    for yv, ylab in zip(yvals, ylabs):
        yy = sy(yv)
        parts.append(f'<line class="gridline" x1="{pad["l"]}" x2="{width - pad["r"]}" '
                     f'y1="{yy:.1f}" y2="{yy:.1f}"/>')
        parts.append(f'<text class="tick" x="{pad["l"] - 6}" y="{yy + 4:.1f}" '
                     f'text-anchor="end">{ylab}</text>')
    if xtick_values is not None:
        xvls = list(xtick_values)
        xlabs = list(xtick_labels or [f"{v:g}" for v in xvls])
        for xv, xlab in zip(xvls, xlabs):
            xx = sx(float(xv))
            parts.append(f'<text class="tick" x="{xx:.1f}" y="{height - pad["b"] + 17}" '
                         f'text-anchor="middle">{_esc(xlab)}</text>')
    else:
        xvals, xlabs = _axis_tick_values(x0, x1, 5)
        for xv, xlab in zip(xvals, xlabs):
            xx = sx(xv)
            parts.append(f'<text class="tick" x="{xx:.1f}" y="{height - pad["b"] + 17}" '
                         f'text-anchor="middle">{xlab}</text>')
    return parts, sx, sy


def _range(vals: list[float], pad_frac: float = 0.08):
    lo, hi = min(vals), max(vals)
    pad = (hi - lo) * pad_frac or abs(hi) * pad_frac or 1.0
    return lo - pad, hi + pad


def render_watt_svg(records: list[dict], *, width: int = 860, height: int = 250) -> str:
    """Watt curve: one polyline per (record/arm, GPU), never merged."""
    lines = []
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
            + "".join(parts) + "</figure>")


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
    all_x = []
    all_y = []
    for rec in records:
        pts = _concurrency_points(rec)
        if pts:
            series.append((str(rec.get("label") or "Lauf"), pts))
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
            + "".join(parts) + "</figure>")


def render_pareto_svg(points: list[dict], *,
                      width: int = 860, height: int = 280) -> str:
    usable = [p for p in points
              if _num(p.get("x")) is not None and _num(p.get("y")) is not None]
    if not usable:
        return (f'<p class="note">Pareto-Diagramm: {MISSING} '
                '(braucht Speed und Energie/Token oder Leistung).</p>')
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
            + "".join(parts) + "</figure>")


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


def animated_watt_gif(records: list[dict], *, frames_n: int = 8) -> bytes | None:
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
    _gif_timer_record(t_gif, rendered=True)
    return gif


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


def animated_pareto_gif(points: list[dict], *, frames_n: int = 6) -> bytes | None:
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
    _gif_timer_record(t_gif, rendered=True)
    return gif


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
    return {"verdict": verdict, "limitations": limitations,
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
        out += ["| Baseline | Kandidat | Metrik | n A/B | Mittel A | Mittel B | "
                "Δ abs | Δ % | Richtung |",
                "|---|---|---|---:|---:|---:|---:|---:|---|"]
        for row in abba["rows"]:
            direction = "höher besser" if row["higher_is_better"] else "niedriger besser"
            pct = (f"{row['delta_pct']:+.2f}%" if row.get("delta_pct") is not None
                   else MISSING)
            out.append(
                f"| {row['baseline']} | {row['candidate']} | {row['label']} | "
                f"{row['n_a']}/{row['n_b']} | {_fmt_opt(row.get('mean_a'), 2)} | "
                f"{_fmt_opt(row.get('mean_b'), 2)} | "
                f"{_fmt_opt(row.get('delta_abs'), 3)} | {pct} | {direction} |")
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
            abba_rows.append(
                f"<tr><td>{_esc(row['baseline'])}</td>"
                f"<td>{_esc(row['candidate'])}</td>"
                f"<td>{_esc(row['label'])}</td>"
                f"<td class=\"num\">{row['n_a']}/{row['n_b']}</td>"
                f"<td class=\"num\">{_esc(_fmt_opt(row.get('mean_a'), 2))}</td>"
                f"<td class=\"num\">{_esc(_fmt_opt(row.get('mean_b'), 2))}</td>"
                f"<td class=\"num\">{_esc(_fmt_opt(row.get('delta_abs'), 3))}</td>"
                f"<td class=\"num\">{_esc(pct)}</td><td>{direction}</td></tr>")
        abba_html = ('<div class="tscroll"><table><caption>ABBA / Varianten-Diff '
                     '(B − A; Mittel über Blöcke)</caption><thead><tr>'
                     '<th>Baseline</th><th>Kandidat</th><th>Metrik</th>'
                     '<th>n A/B</th><th>Mittel A</th><th>Mittel B</th>'
                     '<th>Δ abs</th><th>Δ %</th><th>Richtung</th></tr></thead>'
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

    watt_gif = animated_watt_gif(runs)
    gif_html = ""
    if watt_gif:
        gif_html = (
            '<figure class="b4-chart-card"><figcaption><span class="t">'
            'Animierte Wattkurve (Playhead über die Zeit, 8 Frames)</span>'
            '</figcaption>'
            f'<img class="b4-gif" src="data:image/gif;base64,'
            f'{base64.b64encode(watt_gif).decode()}" '
            'alt="Animierte Wattkurve je GPU mit Playhead; erste Frame zeigt '
            'alle Kurven und Endwerte, die Tabelle daneben nennt alle Zahlen">'
            '<p class="note b4-motion-note">Animation ausgeblendet '
            '(prefers-reduced-motion); statische SVG-Kurve und Tabelle zeigen '
            'dieselben Werte.</p></figure>')
    else:
        gif_html = (f'<p class="note">Animierte Wattkurve: {MISSING} '
                    '(keine Leistungsreihe).</p>')
    pareto_gif = animated_pareto_gif(model.get("pareto") or [])
    pareto_gif_html = ""
    if pareto_gif:
        pareto_gif_html = (
            '<figure class="b4-chart-card"><figcaption><span class="t">'
            'Animierte Pareto-Front (Varianten erscheinen nacheinander)</span>'
            '</figcaption>'
            f'<img class="b4-gif" src="data:image/gif;base64,'
            f'{base64.b64encode(pareto_gif).decode()}" '
            'alt="Animierte Pareto-Punkte je Variante; erste Frame zeigt alle '
            'Punkte, die Tabelle daneben nennt alle Werte">'
            '<p class="note b4-motion-note">Animation ausgeblendet '
            '(prefers-reduced-motion); statisches SVG und Tabelle zeigen '
            'dieselben Punkte.</p></figure>')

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
        ".b4-chart text,.b4-gif{font-family:ui-monospace,monospace}"
        ".tick{font-size:11px;fill:var(--muted)}"
        ".axtitle{font-size:11px;fill:var(--muted);letter-spacing:.04em}"
        ".lab{font-size:12px;fill:var(--ink2)}"
        ".gridline{stroke:var(--grid);stroke-width:1}"
        ".b4-gif{display:block;max-width:100%;height:auto;border-radius:6px}"
        ".b4-motion-note{display:none}"
        "@media (prefers-reduced-motion: reduce){.b4-gif{display:none}"
        ".b4-motion-note{display:block}}"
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
        "</div></body></html>")
    return finalize_file_size(body)

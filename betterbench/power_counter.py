"""Additive NVML cumulative-energy-counter path (separate from 1-Hz power CSV).

The 8-column 1-Hz ``nvidia-smi`` CSV / ``power.py`` trapezoid integration is
unchanged.  This module reads a separate ``power_counter.csv`` sampled from
``nvmlDeviceGetTotalEnergyConsumption`` (millijoule monotonic counter) and
computes counter-delta energy with an explicit reset/wrap guard.

Honesty rules:
* A reset/wrap (counter decreases) inside the requested window makes the
  window energy ``null`` with a reason; it is never silently summed across or
  guessed from a re-baselined counter.  Per-sequence resets are visible in the
  parsed series.
* A window outside the sample span is clipped and reports an honest
  ``coverage_fraction``; no zero-fill, no extrapolation.
* Duplicate ``(uuid, timestamp)`` rows keep the first value and are counted.
* Gap marker lines (``INVALID_COUNTER_GAP``) are skipped and counted; a
  window without usable counter coverage stays ``null`` with a reason.
* Energy is always labelled ``counter_delta`` and must not be mixed into the
  trapezoid energy field without provenance; the optional cross-check reports
  the relative difference and never overwrites either value.
"""
from __future__ import annotations

import math
import re
from datetime import datetime, timezone
from typing import Any

POWER_COUNTER_SCHEMA = "power-counter/1"
COUNTER_HEADER = "timestamp,uuid,energy_mJ_total"
NO_COUNTER_REASON = (
    "no power counter log supplied (--counter-log)")
UNPARSEABLE_COUNTER_REASON = (
    "no parseable timestamp/uuid/energy_mJ_total rows in counter log")
EMPTY_COUNTER_REASON = "power counter log is empty"
GAP_MARKER = "INVALID_COUNTER_GAP"


def _is_num(value: Any) -> bool:
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(float(value)))


def _parse_timestamp(text: Any) -> float | None:
    """Parse UTC-Z/ISO/numeric timestamps to epoch seconds (same as power.py)."""
    if not isinstance(text, str):
        return None
    raw = text.strip().strip('"').strip("'")
    if not raw:
        return None
    if re.fullmatch(r"[+-]?\d+(?:\.\d+)?", raw):
        try:
            value = float(raw)
        except ValueError:
            return None
        if value > 1e12:
            value /= 1000.0
        return value if math.isfinite(value) else None
    normalized = raw.replace("/", "-")
    if normalized.endswith("Z"):
        normalized = normalized[:-1] + "+00:00"
    dt: datetime | None = None
    try:
        dt = datetime.fromisoformat(normalized)
    except ValueError:
        for fmt in ("%Y-%m-%d %H:%M:%S.%f", "%Y-%m-%d %H:%M:%S",
                    "%Y-%m-%dT%H:%M:%S.%f", "%Y-%m-%dT%H:%M:%S"):
            try:
                dt = datetime.strptime(normalized, fmt)
                break
            except ValueError:
                continue
    if dt is None:
        return None
    if dt.tzinfo is None:
        dt = dt.astimezone()
    return dt.timestamp()


def _iso_from_epoch(epoch_s: float) -> str:
    return (datetime.fromtimestamp(epoch_s, timezone.utc)
            .isoformat(timespec="milliseconds").replace("+00:00", "Z"))


def _median_positive(values: list[float]) -> float | None:
    vals = sorted(v for v in values if _is_num(v) and float(v) > 0)
    if not vals:
        return None
    mid = len(vals) // 2
    return vals[mid] if len(vals) % 2 else 0.5 * (vals[mid - 1] + vals[mid])


def parse_counter_csv(text: str) -> dict:
    """Parse a ``power_counter.csv`` into per-GPU monotonic mJ series."""
    base: dict[str, Any] = {
        "schema": POWER_COUNTER_SCHEMA,
        "available": False,
        "reason": None,
        "unit": "mJ",
        "header": COUNTER_HEADER,
        "n": 0,
        "interval_s": None,
        "t0": None,
        "t0_epoch_s": None,
        "duration_s": None,
        "gpu_count": 0,
        "gpu_uuids": [],
        "gpus": {},
        "rows_skipped": 0,
        "duplicate_rows": 0,
        "invalid_counter_gap_count": 0,
        "counter_gaps": [],
        "reset_detected": False,
        "resets": [],
    }
    raw_lines = [(i, line.strip()) for i, line in enumerate(text.splitlines())
                 if line.strip() and not line.lstrip().startswith("#")]
    if not raw_lines:
        base["reason"] = EMPTY_COUNTER_REASON
        return base

    ts_idx, uuid_idx, energy_idx = 0, 1, 2
    jump = 0
    first = [p.strip().strip('"').strip("'") for p in
             raw_lines[0][1].split(",")]
    if _parse_timestamp(first[0]) is None:
        cols = [c.strip().lower() for c in first]
        ts_idx = next((i for i, c in enumerate(cols)
                       if "time" in c or c == "ts"), None)
        uuid_idx = next((i for i, c in enumerate(cols)
                         if "uuid" in c), None)
        energy_idx = next((i for i, c in enumerate(cols)
                           if "energy" in c and ("mj" in c or "m_j" in c)),
                          None)
        if ts_idx is None or uuid_idx is None or energy_idx is None:
            base["reason"] = ("counter log header must name timestamp, uuid "
                              "and energy_mJ_total columns")
            return base
        jump = 1

    per_gpu: dict[str, dict[float, float]] = {}
    duplicate_rows = 0
    skipped = 0
    gap_markers: list[dict] = []
    for _, line in raw_lines[jump:]:
        if GAP_MARKER in line:
            parts = [p.strip().strip('"') for p in line.split(",")]
            ts_gap = (_parse_timestamp(parts[1]) if len(parts) > 1 else None)
            gap_s = None
            for token in parts[1:]:
                if token.startswith("gap_s="):
                    try:
                        gap_s = float(token.split("=", 1)[1])
                    except ValueError:
                        gap_s = None
            if ts_gap is not None:
                gap_markers.append({
                    "t_epoch_s": round(ts_gap, 6),
                    "t": _iso_from_epoch(ts_gap),
                    "gap_s": (round(gap_s, 6)
                              if gap_s is not None and math.isfinite(gap_s)
                              else None),
                })
            else:
                skipped += 1
            continue
        parts = [p.strip().strip('"') for p in line.split(",")]
        if len(parts) <= max(ts_idx, uuid_idx, energy_idx):
            skipped += 1
            continue
        ts = _parse_timestamp(parts[ts_idx])
        uuid = parts[uuid_idx].strip()
        try:
            energy_mj = float(parts[energy_idx])
        except ValueError:
            skipped += 1
            continue
        if (ts is None or not uuid
                or not math.isfinite(energy_mj) or energy_mj < 0):
            skipped += 1
            continue
        row_map = per_gpu.setdefault(uuid, {})
        if ts in row_map:
            duplicate_rows += 1
            continue
        row_map[ts] = energy_mj

    if not per_gpu:
        base.update({
            "reason": UNPARSEABLE_COUNTER_REASON,
            "rows_skipped": skipped,
            "duplicate_rows": duplicate_rows,
            "invalid_counter_gap_count": len(gap_markers),
            "counter_gaps": gap_markers,
        })
        return base

    all_ts = sorted({ts for pts in per_gpu.values() for ts in pts})
    t0 = all_ts[0]
    t_last = all_ts[-1]
    union_n = len(all_ts)
    gpus: dict[str, dict] = {}
    resets: list[dict] = []
    ordered_keys = sorted(per_gpu, key=lambda k: (min(per_gpu[k]), k))
    for key in ordered_keys:
        points = sorted(per_gpu[key].items())
        gpu_resets = []
        for (t_a, e_a), (t_b, e_b) in zip(points, points[1:]):
            if t_b > t_a and e_b < e_a:
                gpu_resets.append({
                    "t_epoch_s": round(t_b, 6),
                    "t": _iso_from_epoch(t_b),
                    "previous_mj": e_a,
                    "current_mj": e_b,
                })
        resets.extend({"gpu_uuid": key, **r} for r in gpu_resets)
        dts = [b[0] - a[0] for a, b in zip(points, points[1:])]
        interval = _median_positive(dts)
        gpus[key] = {
            "gpu_uuid": key,
            "n": len(points),
            "interval_s": round(interval, 6) if interval is not None else None,
            "t0": _iso_from_epoch(points[0][0]),
            "t0_epoch_s": round(points[0][0], 6),
            "duration_s": round(points[-1][0] - points[0][0], 6),
            "first_energy_mj": points[0][1],
            "last_energy_mj": points[-1][1],
            "delta_mj": points[-1][1] - points[0][1],
            "reset_detected": bool(gpu_resets),
            "resets": gpu_resets,
            "missing_samples": union_n - len(points),
            "sample_coverage": round(len(points) / union_n, 6) if union_n else None,
            "samples": [{"t_rel_s": round(ts - t0, 6),
                         "energy_mj_total": value}
                        for ts, value in points],
        }
    base.update({
        "available": True,
        "reason": None,
        "n": union_n,
        "interval_s": (round(_median_positive(
            [b - a for a, b in zip(all_ts, all_ts[1:])]), 6)
            if _median_positive([b - a for a, b in zip(all_ts, all_ts[1:])])
            is not None else None),
        "t0": _iso_from_epoch(t0),
        "t0_epoch_s": round(t0, 6),
        "duration_s": round(t_last - t0, 6),
        "gpu_count": len(ordered_keys),
        "gpu_uuids": ordered_keys,
        "gpus": gpus,
        "rows_skipped": skipped,
        "duplicate_rows": duplicate_rows,
        "invalid_counter_gap_count": len(gap_markers),
        "counter_gaps": gap_markers,
        "reset_detected": bool(resets),
        "resets": resets,
    })
    return base


def _gpu_points(series: dict) -> dict[str, list[tuple[float, float]]]:
    """Extract absolute ``(epoch_s, mJ_total)`` points per GPU key."""
    per_gpu: dict[str, list[tuple[float, float]]] = {}
    if not isinstance(series, dict) or not series.get("available"):
        return per_gpu
    gpus = series.get("gpus")
    if not isinstance(gpus, dict):
        return per_gpu
    for key, entry in gpus.items():
        if not isinstance(entry, dict):
            continue
        t0 = entry.get("t0_epoch_s")
        if not _is_num(t0):
            continue
        samples: list[tuple[float, float]] = []
        for sample in entry.get("samples") or []:
            rel = sample.get("t_rel_s") if isinstance(sample, dict) else None
            energy = (sample.get("energy_mj_total")
                      if isinstance(sample, dict) else None)
            if _is_num(rel) and _is_num(energy):
                samples.append((float(t0) + float(rel), float(energy)))
        samples.sort()
        per_gpu[str(key)] = samples
    return per_gpu


def _counter_at(points: list[tuple[float, float]], t: float) -> float | None:
    """Linearly interpolate the monotonic counter at ``t``; None on reset/out."""
    if not points or t < points[0][0] or t > points[-1][0]:
        return None
    for (t0, e0), (t1, e1) in zip(points, points[1:]):
        if t1 <= t0:
            continue
        # Exact sample boundaries are known values even when the adjacent
        # segment is a reset/wrap (e.g. a window starting on the post-reset
        # sample).
        if t == t0:
            return e0
        if t == t1:
            return e1
        if t0 < t < t1:
            if e1 < e0:
                return None  # reset/wrap segment: never interpolate across
            return e0 + (e1 - e0) * (t - t0) / (t1 - t0)
    if t == points[-1][0]:
        return points[-1][1]
    return None


def _window_has_reset(points: list[tuple[float, float]],
                      start: float, end: float) -> bool:
    for (t0, e0), (t1, e1) in zip(points, points[1:]):
        if t1 <= t0 or e1 >= e0:
            continue
        # Only a reset segment strictly overlapping the window poisons it:
        # a reset ending exactly at start (window starts on post-reset sample)
        # or starting exactly at end (reset strictly after the window) does
        # not.  A segment crossing the window still rejects it.
        if t1 > start and t0 < end:
            return True
    return False


def energy_windows(series: dict, windows: dict[str, dict]) -> dict[str, dict]:
    """Counter-delta energy per GPU/window (mJ -> J), reset/wrap guarded."""
    out: dict[str, dict] = {}
    available = bool(isinstance(series, dict) and series.get("available"))
    per_gpu_points = _gpu_points(series)
    for name, spec in (windows or {}).items():
        spec = spec if isinstance(spec, dict) else {}
        start = spec.get("start")
        end = spec.get("end")
        tokens_raw = spec.get("tokens")
        tokens = (float(tokens_raw)
                  if _is_num(tokens_raw) and float(tokens_raw) > 0 else None)
        if tokens is not None and tokens.is_integer():
            tokens = int(tokens)
        duration = (float(end) - float(start)
                    if _is_num(start) and _is_num(end) else None)
        per_gpu: dict[str, dict] = {}
        missing_gpus: list[str] = []
        energy = None
        reason = None
        coverage: float | None = None
        reset_in_window = False
        if not available:
            reason = (series.get("reason") if isinstance(series, dict)
                      else NO_COUNTER_REASON) or NO_COUNTER_REASON
        elif not _is_num(start) or not _is_num(end) or float(end) <= float(start):
            reason = "window needs numeric start < end"
        elif not per_gpu_points or not any(per_gpu_points.values()):
            reason = "power counter series has no samples"
        else:
            gpu_energies: list[float] = []
            covered_seconds: list[float] = []
            any_covered = False
            for key, points in per_gpu_points.items():
                if len(points) < 2:
                    per_gpu[key] = {
                        "energy_j": None, "covered_s": 0.0,
                        "coverage_fraction": 0.0, "reset_detected": False,
                        "reason": "fewer than 2 counter samples",
                    }
                    missing_gpus.append(key)
                    covered_seconds.append(0.0)
                    continue
                lo = max(float(start), points[0][0])
                hi = min(float(end), points[-1][0])
                gpu_reason = None
                gpu_reset = _window_has_reset(points, float(start), float(end))
                reset_in_window = reset_in_window or gpu_reset
                if hi <= lo:
                    gpu_reason = "no power counter samples overlap window"
                    per_gpu[key] = {
                        "energy_j": None, "covered_s": 0.0,
                        "coverage_fraction": 0.0, "reset_detected": gpu_reset,
                        "reason": gpu_reason,
                    }
                    missing_gpus.append(key)
                    covered_seconds.append(0.0)
                    continue
                if gpu_reset:
                    gpu_reason = "counter reset/wrap in window"
                    per_gpu[key] = {
                        "energy_j": None, "covered_s": 0.0,
                        "coverage_fraction": 0.0, "reset_detected": True,
                        "reason": gpu_reason,
                    }
                    missing_gpus.append(key)
                    covered_seconds.append(0.0)
                    continue
                e_lo = _counter_at(points, lo)
                e_hi = _counter_at(points, hi)
                if e_lo is None or e_hi is None or e_hi < e_lo:
                    gpu_reason = "counter value unavailable or negative delta"
                    per_gpu[key] = {
                        "energy_j": None, "covered_s": 0.0,
                        "coverage_fraction": 0.0, "reset_detected": gpu_reset,
                        "reason": gpu_reason,
                    }
                    missing_gpus.append(key)
                    covered_seconds.append(0.0)
                    continue
                delta_mj = e_hi - e_lo
                gpu_energy_j = delta_mj / 1000.0
                covered = hi - lo
                any_covered = True
                gpu_energies.append(gpu_energy_j)
                covered_seconds.append(covered)
                per_gpu[key] = {
                    "energy_j": gpu_energy_j,
                    "delta_mj": delta_mj,
                    "covered_s": covered,
                    "coverage_fraction": (covered / duration
                                          if duration and duration > 0 else None),
                    "n_samples": len(points),
                    "reset_detected": False,
                    "reason": None,
                }
            if gpu_energies and not missing_gpus:
                energy = sum(gpu_energies)
                coverage = min(covered_seconds) if covered_seconds else 0.0
            elif gpu_energies:
                # Combined energy only when every GPU has complete coverage;
                # partial/missing GPU is never hidden.
                energy = None
                coverage = min(covered_seconds) if covered_seconds else 0.0
                reason = "gpus_missing: " + ", ".join(missing_gpus)
            else:
                coverage = min(covered_seconds) if covered_seconds else None
                if reset_in_window:
                    reason = "counter reset/wrap in window"
                elif missing_gpus and duration is not None:
                    reason = "no complete counter coverage for window"
                else:
                    reason = "no power counter samples overlap window"
        if not per_gpu and available and reason:
            for key in per_gpu_points:
                per_gpu[key] = {
                    "energy_j": None, "covered_s": None,
                    "coverage_fraction": None, "reset_detected": False,
                    "reason": reason,
                }
                missing_gpus.append(key)
        out[name] = {
            "start": start,
            "end": end,
            "duration_s": duration,
            "covered_s": coverage,
            "coverage_fraction": (coverage / duration
                                  if coverage is not None and duration
                                  and duration > 0 else None),
            "energy_j": energy,
            "energy_per_token_j": (energy / tokens
                                   if energy is not None and tokens else None),
            "tokens": tokens,
            "token_basis": spec.get("token_basis"),
            "method": "counter_delta",
            "basis": ("NVML total energy counter delta (mJ -> J) with linear "
                      "boundary interpolation; reset/wrap guarded"),
            "boundary": "gpu_board",
            "per_gpu": per_gpu,
            "gpus_missing": missing_gpus,
            "reset_detected": reset_in_window,
            "all_gpus_covered": (not missing_gpus) if per_gpu_points else None,
            "reason": reason,
            "counter_gap_count": (series.get("invalid_counter_gap_count", 0)
                                  if isinstance(series, dict) else 0),
        }
    return out


def crosscheck_trapezoid(counter_window: dict | None,
                         power_window: dict | None) -> dict:
    """Compare counter-delta vs 1-Hz trapezoid energy; never rewrites either.

    Only full-coverage windows of equal duration are comparable: a clipped or
    partially covered window would otherwise produce a spurious difference.
    """
    cw = counter_window if isinstance(counter_window, dict) else {}
    pw = power_window if isinstance(power_window, dict) else {}
    c = cw.get("energy_j")
    p = pw.get("energy_j")
    base = {
        "comparable": False,
        "counter_energy_j": c if _is_num(c) else None,
        "trapezoid_energy_j": p if _is_num(p) else None,
        "counter_coverage_fraction": (cw.get("coverage_fraction")
                                      if _is_num(cw.get("coverage_fraction"))
                                      else None),
        "trapezoid_coverage_fraction": (pw.get("coverage_fraction")
                                        if _is_num(pw.get("coverage_fraction"))
                                        else None),
        "counter_duration_s": (cw.get("duration_s")
                               if _is_num(cw.get("duration_s")) else None),
        "trapezoid_duration_s": (pw.get("duration_s")
                                 if _is_num(pw.get("duration_s")) else None),
        "absolute_diff_j": None,
        "relative_diff_pct": None,
        "reason": None,
    }
    if not _is_num(c) or not _is_num(p):
        base["reason"] = "counter or trapezoid energy unavailable"
        return base
    if float(c) < 0 or float(p) < 0:
        base["reason"] = "negative energy is not comparable"
        return base
    if float(p) == 0.0:
        base["reason"] = "trapezoid energy is zero"
        return base
    c_cov = base["counter_coverage_fraction"]
    p_cov = base["trapezoid_coverage_fraction"]
    if c_cov is None or p_cov is None:
        base["reason"] = "coverage_fraction unavailable; not comparable"
        return base
    if float(c_cov) < 0.999999 or float(p_cov) < 0.999999:
        base["reason"] = (
            f"incomplete coverage not comparable "
            f"(counter={float(c_cov):.6f}, trapezoid={float(p_cov):.6f})")
        return base
    c_dur = base["counter_duration_s"]
    p_dur = base["trapezoid_duration_s"]
    if c_dur is None or p_dur is None:
        base["reason"] = "window duration unavailable; not comparable"
        return base
    if abs(float(c_dur) - float(p_dur)) > max(
            1e-6, 1e-9 * max(abs(float(c_dur)), abs(float(p_dur)))):
        base["reason"] = (
            f"window durations differ "
            f"(counter={float(c_dur)}, trapezoid={float(p_dur)})")
        return base
    diff = float(c) - float(p)
    base.update({
        "comparable": True,
        "absolute_diff_j": diff,
        "relative_diff_pct": 100.0 * diff / float(p),
        "reason": None,
    })
    return base

"""Power-log parsing and energy integration (B1).

The G2 window writes a 1-Hz ``nvidia-smi`` CSV (timestamp, index, uuid,
utilization, sm clock, power.draw, temperature, memory.used).  This module
turns that raw file into a relative-time watt series and integrates energy
with the trapezoid rule over arbitrary wall-clock windows (phase/stage).

Only facts present in the CSV are used: missing or unparseable rows are
skipped; a file with no usable rows yields ``available: false`` with a reason,
never a fabricated curve.  Energy is ``∫ P dt`` with linear interpolation
between consecutive samples and is clipped to the sample span; windows with
no overlap return ``null`` plus a reason.
"""
from __future__ import annotations

import math
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

POWER_SERIES_SCHEMA = "power-series/1"
NO_POWER_REASON = (
    "no power log supplied (--power-log or --note power_log=/path)")
UNPARSEABLE_REASON = (
    "no parseable timestamp/power.draw rows in power log")
EMPTY_REASON = "power log is empty"


class PowerLogError(RuntimeError):
    """A supplied power log cannot be read/copied (fail-closed)."""


def read_power_log(source: str | Path) -> bytes:
    """Read a supplied power log; fail closed on any I/O error."""
    path = Path(source)
    try:
        return path.read_bytes()
    except OSError as exc:
        raise PowerLogError(f"power log unreadable: {path}: {exc}") from exc


def _is_num(value: Any) -> bool:
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(float(value)))


def _parse_timestamp(text: Any) -> float | None:
    """Parse nvidia-smi/ISO/numeric timestamps to epoch seconds.

    Naive timestamps are interpreted in the local timezone (same host
    convention as nvidia-smi on the guest).  Offset/Z timestamps keep their
    explicit timezone.
    """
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
        if value > 1e12:          # milliseconds since epoch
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
    try:
        value = dt.timestamp()
    except (OverflowError, OSError, ValueError):
        return None
    return value if math.isfinite(value) else None


def _parse_watts(text: Any) -> float | None:
    if not isinstance(text, str):
        return None
    t = text.strip().strip('"').strip("'")
    t = re.sub(r"(?i)\s*w(?:atts?)?$", "", t).strip()
    if not t or "n/a" in t.lower() or "unknown" in t.lower():
        return None
    try:
        value = float(t)
    except ValueError:
        return None
    # Negative power draw is physically invalid; skip it honestly rather than
    # integrating a negative watt reading.
    return value if math.isfinite(value) and value >= 0 else None


def _iso_from_epoch(epoch: float | None) -> str | None:
    if not _is_num(epoch):
        return None
    try:
        return datetime.fromtimestamp(float(epoch), timezone.utc).isoformat()
    except (OverflowError, OSError, ValueError):
        return None


def _median_positive(values: list[float]) -> float | None:
    xs = sorted(v for v in values if v > 0)
    if not xs:
        return None
    mid = len(xs) // 2
    return xs[mid] if len(xs) % 2 else (xs[mid - 1] + xs[mid]) / 2.0


def _series_stats(points: list[tuple[float, float]], t0: float) -> dict:
    """Build one relative-time watt series for a single GPU."""
    watts_values = [w for _, w in points]
    dts = [b[0] - a[0] for a, b in zip(points, points[1:])]
    interval = _median_positive(dts)
    return {
        "n": len(points),
        "interval_s": round(interval, 6) if interval is not None else None,
        "t0": _iso_from_epoch(t0),
        "t0_epoch_s": round(t0, 6),
        "duration_s": round(points[-1][0] - points[0][0], 6) if points else None,
        "mean_w": round(sum(watts_values) / len(watts_values), 6),
        "min_w": round(min(watts_values), 6),
        "max_w": round(max(watts_values), 6),
        "samples": [{"t_rel_s": round(ts - t0, 6),
                     "power_w": round(watts, 6)} for ts, watts in points],
    }


def parse_power_csv(text: str) -> dict:
    """Parse a 1-Hz power CSV into one relative-time series per GPU-UUID.

    Supports nvidia-smi's no-header CSV (timestamp,index,uuid,...,power.draw)
    and a header row naming timestamp/index/uuid/power.draw (or power_w).
    Each row is one GPU at one timestamp; readings are keyed by GPU-UUID (or
    index as fallback), never overwritten across different GPUs.  Rows without
    a parseable timestamp or finite watt reading are skipped.  Duplicate
    (uuid, timestamp) rows are counted, not silently hidden.  A file with no
    usable rows returns ``available: false`` + reason.
    """
    base: dict[str, Any] = {
        "schema": POWER_SERIES_SCHEMA,
        "available": False,
        "reason": None,
        "unit": "W",
        "time_unit": "s",
        "n": 0,
        "interval_s": None,
        "t0": None,
        "t0_epoch_s": None,
        "duration_s": None,
        "mean_w": None,
        "min_w": None,
        "max_w": None,
        "gpu_index": None,
        "gpu_uuid": None,
        "gpu_count": 0,
        "gpu_uuids": [],
        "gpus": {},
        "samples": [],
        "rows_skipped": 0,
        "duplicate_rows": 0,
        "invalid_power_gap_count": 0,
        "power_gaps": [],
    }
    raw_lines = [(i, line.strip()) for i, line in enumerate(text.splitlines())
                 if line.strip() and not line.lstrip().startswith("#")]
    if not raw_lines:
        base["reason"] = EMPTY_REASON
        return base

    ts_idx, idx_idx, uuid_idx, power_idx = 0, 1, 2, 5
    jump = 0
    first_fields = [p.strip().strip('"') for p in raw_lines[0][1].split(",")]
    if (_parse_timestamp(first_fields[0]) is None
            and any(("power" in c.lower() or "time" in c.lower() or c.lower() == "ts")
                    for c in first_fields)):
        cols = [c.strip().lower() for c in first_fields]
        ts_idx = next((i for i, c in enumerate(cols)
                       if "time" in c or c == "ts"), 0)
        nz = [i for i, c in enumerate(cols)
              if "power" in c and "limit" not in c]
        if nz:
            power_idx = nz[0]
        elif len(cols) >= 6:
            power_idx = 5
        else:
            base["reason"] = "power log header has no power.draw/power_w column"
            return base
        uuid_idx = next((i for i, c in enumerate(cols)
                         if "uuid" in c), None)
        idx_idx = next((i for i, c in enumerate(cols)
                        if c in ("index", "gpu", "gpu_index")), None)
        jump = 1

    per_gpu: dict[str, dict[float, float]] = {}
    gpu_indices: dict[str, Any] = {}
    duplicate_rows = 0
    skipped = 0
    gap_markers: list[dict] = []
    for _, line in raw_lines[jump:]:
        if "INVALID_POWER_GAP" in line:
            parts = [p.strip().strip('"') for p in line.split(",")]
            ts_gap = (_parse_timestamp(parts[1]) if len(parts) > 1 else None)
            gap_s = None
            for token in parts[1:]:
                if token.startswith("gap_s="):
                    try:
                        candidate = float(token.split("=", 1)[1])
                    except ValueError:
                        candidate = None
                    gap_s = (candidate if candidate is not None
                             and math.isfinite(candidate) and candidate > 0
                             else None)
            gap_markers.append({"t_epoch_s": ts_gap, "gap_s": gap_s})
            skipped += 1
            continue
        parts = [p.strip().strip('"') for p in line.split(",")]
        if max(ts_idx, power_idx) >= len(parts):
            skipped += 1
            continue
        ts = _parse_timestamp(parts[ts_idx])
        watts = _parse_watts(parts[power_idx])
        if ts is None or watts is None:
            skipped += 1
            continue
        uuid = (parts[uuid_idx]
                if uuid_idx is not None and uuid_idx < len(parts)
                and parts[uuid_idx] else None)
        idx = (parts[idx_idx]
               if idx_idx is not None and idx_idx < len(parts) else None)
        if uuid is None:
            key = f"index:{idx}" if idx not in (None, "") else "unknown"
        else:
            key = uuid
        points = per_gpu.setdefault(key, {})
        if ts in points:
            duplicate_rows += 1       # counted, not silently overwritten
        points[ts] = watts
        if key not in gpu_indices:
            parsed_idx: Any = None
            if idx not in (None, ""):
                try:
                    parsed_idx = int(idx)
                except ValueError:
                    parsed_idx = idx
            gpu_indices[key] = parsed_idx
    if not per_gpu:
        base["reason"] = UNPARSEABLE_REASON
        base["rows_skipped"] = skipped
        base["duplicate_rows"] = duplicate_rows
        base["invalid_power_gap_count"] = len(gap_markers)
        base["power_gaps"] = gap_markers
        return base

    all_ts = sorted({ts for points in per_gpu.values() for ts in points})
    t0 = all_ts[0]
    t_last = all_ts[-1]
    union_n = len(all_ts)
    gpus: dict[str, dict] = {}
    ordered_keys = sorted(per_gpu, key=lambda k: (
        min(per_gpu[k]), k))
    for key in ordered_keys:
        points = sorted(per_gpu[key].items())
        stats = _series_stats(points, t0)
        missing = union_n - len(points)
        gpus[key] = {
            "gpu_uuid": key if not key.startswith(("index:", "unknown")) else None,
            "gpu_index": gpu_indices.get(key),
            "n": stats["n"],
            "interval_s": stats["interval_s"],
            "t0": stats["t0"],
            "t0_epoch_s": stats["t0_epoch_s"],
            "duration_s": stats["duration_s"],
            "mean_w": stats["mean_w"],
            "min_w": stats["min_w"],
            "max_w": stats["max_w"],
            "missing_samples": missing,
            "sample_coverage": round(len(points) / union_n, 6) if union_n else None,
            "samples": stats["samples"],
        }

    # Per-timestamp aggregate: sum of present GPUs, missing GPUs made explicit.
    timestamps: dict[float, dict[str, float]] = {}
    for key in ordered_keys:
        for ts, watts in per_gpu[key].items():
            timestamps.setdefault(ts, {})[key] = watts
    all_keys = set(ordered_keys)
    total_samples = []
    total_watts = []
    for ts in all_ts:
        present = timestamps[ts]
        missing = sorted(all_keys - set(present))
        total = sum(present.values())
        total_watts.append(total)
        total_samples.append({
            "t_rel_s": round(ts - t0, 6),
            "power_w": round(total, 6),
            "gpus_present": sorted(present),
            "missing_gpus": missing,
        })
    dts = [b - a for a, b in zip(all_ts, all_ts[1:])]
    interval = _median_positive(dts)
    single = ordered_keys[0] if len(ordered_keys) == 1 else None
    base.update({
        "available": True,
        "reason": None,
        "n": union_n,
        "interval_s": round(interval, 6) if interval is not None else None,
        "t0": _iso_from_epoch(t0),
        "t0_epoch_s": round(t0, 6),
        "duration_s": round(t_last - t0, 6),
        "mean_w": round(sum(total_watts) / len(total_watts), 6),
        "min_w": round(min(total_watts), 6),
        "max_w": round(max(total_watts), 6),
        "gpu_index": gpus[single]["gpu_index"] if single else None,
        "gpu_uuid": (gpus[single]["gpu_uuid"]
                     or single) if single else None,
        "gpu_count": len(ordered_keys),
        "gpu_uuids": ordered_keys,
        "gpus": gpus,
        "samples": total_samples,
        "rows_skipped": skipped,
        "duplicate_rows": duplicate_rows,
        "invalid_power_gap_count": len(gap_markers),
        "power_gaps": gap_markers,
    })
    return base


def integrate_energy_j(samples: list[tuple[float, float]],
                       start_s: float, end_s: float) -> float | None:
    """Trapezoid integral ``∫ P dt`` over ``[start_s, end_s]``.

    ``samples`` are absolute ``(epoch_s, watts)`` pairs.  Integration is
    clipped to the sample span; no overlap returns ``None`` (honest, never
    zero-filled).  A rectangular curve integrates exactly as W * seconds.
    """
    if not _is_num(start_s) or not _is_num(end_s):
        return None
    start = float(start_s)
    end = float(end_s)
    if end <= start:
        return None
    cleaned = sorted((float(t), float(w)) for t, w in samples
                     if _is_num(t) and _is_num(w))
    if len(cleaned) < 2:
        return None
    deduped: list[tuple[float, float]] = []
    for t, w in cleaned:
        if deduped and deduped[-1][0] == t:
            deduped[-1] = (t, w)
        else:
            deduped.append((t, w))
    if len(deduped) < 2:
        return None
    lo = max(start, deduped[0][0])
    hi = min(end, deduped[-1][0])
    if hi <= lo:
        return None
    total = 0.0
    for (t0, w0), (t1, w1) in zip(deduped, deduped[1:]):
        if t1 <= t0:
            continue
        a = max(t0, lo)
        b = min(t1, hi)
        if b <= a:
            continue
        span = t1 - t0
        wa = w0 + (w1 - w0) * (a - t0) / span
        wb = w0 + (w1 - w0) * (b - t0) / span
        total += 0.5 * (wa + wb) * (b - a)
    return total


def _series_gpu_samples(series: dict) -> dict[str, list[tuple[float, float]]]:
    """Extract absolute ``(epoch_s, watts)`` samples per GPU key."""
    per_gpu: dict[str, list[tuple[float, float]]] = {}
    if not isinstance(series, dict) or not series.get("available"):
        return per_gpu
    gpus = series.get("gpus")
    if isinstance(gpus, dict) and gpus:
        for key, entry in gpus.items():
            if not isinstance(entry, dict):
                continue
            t0 = entry.get("t0_epoch_s", series.get("t0_epoch_s"))
            if not _is_num(t0):
                continue
            samples: list[tuple[float, float]] = []
            for sample in entry.get("samples") or []:
                rel = sample.get("t_rel_s") if isinstance(sample, dict) else None
                watts = sample.get("power_w") if isinstance(sample, dict) else None
                if _is_num(rel) and _is_num(watts):
                    samples.append((float(t0) + float(rel), float(watts)))
            per_gpu[str(key)] = samples
        return per_gpu
    # Legacy single-GPU series without ``gpus`` map.
    t0 = series.get("t0_epoch_s")
    if not _is_num(t0):
        return per_gpu
    samples = []
    for sample in series.get("samples") or []:
        rel = sample.get("t_rel_s") if isinstance(sample, dict) else None
        watts = sample.get("power_w") if isinstance(sample, dict) else None
        if _is_num(rel) and _is_num(watts):
            samples.append((float(t0) + float(rel), float(watts)))
    key = series.get("gpu_uuid") or "gpu0"
    per_gpu[str(key)] = samples
    return per_gpu


def _merged_intervals(intervals: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Merge touching/overlapping/nested intervals so overlap is never double-counted."""
    cleaned = sorted((float(a), float(b)) for a, b in intervals
                     if math.isfinite(float(a)) and math.isfinite(float(b))
                     and float(b) > float(a))
    merged: list[tuple[float, float]] = []
    for a, b in cleaned:
        if merged and a <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], b))
        else:
            merged.append((a, b))
    return merged


def _interval_overlap(a: float, b: float,
                      intervals: list[tuple[float, float]]) -> float:
    """Total length of the union of ``intervals`` overlapping ``[a, b]``."""
    return sum(max(0.0, min(b, ge) - max(a, gs))
               for gs, ge in intervals if ge > a and gs < b)


def _gap_intervals(series: dict) -> list[tuple[float, float]]:
    """Return sorted, merged (gap_start_epoch_s, gap_end_epoch_s) intervals > 0s."""
    intervals: list[tuple[float, float]] = []
    for gap in series.get("power_gaps") or []:
        if not isinstance(gap, dict):
            continue
        gt = gap.get("t_epoch_s")
        gs = gap.get("gap_s")
        if _is_num(gt) and _is_num(gs) and float(gs) > 0:
            start = float(gt) - float(gs)
            end = float(gt)
            if math.isfinite(start) and end > start:
                intervals.append((start, end))
    return _merged_intervals(intervals)


def _covered_segments(start: float, end: float,
                      gaps: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Split [start, end] around gap intervals (never integrate across a gap)."""
    segments = [(start, end)]
    for gs, ge in gaps:
        next_segments: list[tuple[float, float]] = []
        for a, b in segments:
            if ge <= a or gs >= b:
                next_segments.append((a, b))
                continue
            if gs > a:
                next_segments.append((a, gs))
            if ge < b:
                next_segments.append((ge, b))
        segments = next_segments
    return [(a, b) for a, b in segments if b > a]


def _integrate_segments(samples: list[tuple[float, float]],
                        segments: list[tuple[float, float]]) -> float | None:
    """Sum trapezoid integrals over measured segments; None if no overlap."""
    total = 0.0
    found = False
    for a, b in segments:
        part = integrate_energy_j(samples, a, b)
        if part is not None:
            total += part
            found = True
    return total if found else None


def energy_windows(series: dict, windows: dict[str, dict]) -> dict[str, dict]:
    """Integrate energy per GPU and per named window; sum for total J/token."""
    out: dict[str, dict] = {}
    available = bool(isinstance(series, dict) and series.get("available"))
    per_gpu_samples = _series_gpu_samples(series)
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
        # Overlap of INVALID_POWER_GAP markers with this window; zero when
        # no gaps can apply (series unavailable, invalid window, no samples).
        gap_overlap_s = 0.0
        if not available:
            reason = series.get("reason") if isinstance(series, dict) else NO_POWER_REASON
            reason = reason or NO_POWER_REASON
        elif not _is_num(start) or not _is_num(end) or float(end) <= float(start):
            reason = "window needs numeric start < end"
        elif not per_gpu_samples or not any(per_gpu_samples.values()):
            reason = "power series has no samples"
        else:
            gpu_energies: list[float] = []
            coverage_fractions: list[float] = []
            covered_seconds: list[float] = []
            window_touches_samples = False
            gaps = _gap_intervals(series)
            gap_overlap_s = _interval_overlap(
                float(start), float(end), gaps)
            segments = _covered_segments(float(start), float(end), gaps)
            for key, samples in per_gpu_samples.items():
                # Never stack/integrate across INVALID_POWER_GAP: only sum
                # trapezoids over measured sub-intervals outside gaps.
                gpu_energy = _integrate_segments(samples, segments)
                gpu_covered: float | None = None
                raw_covered = None
                gpu_reason = None
                gpu_gap_s = gap_overlap_s
                if samples:
                    lo = max(float(start), samples[0][0])
                    hi = min(float(end), samples[-1][0])
                    if hi > lo:
                        window_touches_samples = True
                    raw_covered = max(0.0, hi - lo)
                    # Per-GPU gap overlap is local to that GPU's measured
                    # span, so a gap outside it never reduces its coverage.
                    gpu_gap_s = _interval_overlap(lo, hi, gaps) if hi > lo else 0.0
                if gpu_energy is not None and samples:
                    gpu_covered = max(0.0, raw_covered - min(
                        raw_covered, gpu_gap_s))
                elif gpu_energy is None and raw_covered and raw_covered > 0:
                    # Samples exist in the window, but gaps removed every
                    # measured sub-interval -> honest zero coverage, no energy.
                    if gpu_gap_s > 0:
                        gpu_covered = 0.0
                        gpu_reason = "power window covered only by INVALID_POWER_GAP"
                    else:
                        gpu_reason = "no power samples overlap window"
                fraction = (gpu_covered / duration
                            if gpu_covered is not None and duration and duration > 0
                            else None)
                per_gpu[key] = {
                    "energy_j": gpu_energy,
                    "covered_s": gpu_covered,
                    "raw_covered_s": raw_covered,
                    "gap_s": gpu_gap_s,
                    "gap_detected": gpu_gap_s > 0,
                    "coverage_fraction": fraction,
                    "energy_per_token_j": (gpu_energy / tokens
                                           if gpu_energy is not None and tokens
                                           else None),
                    "reason": gpu_reason or (None if gpu_energy is not None
                                             else "no power samples overlap window"),
                }
                if gpu_energy is None:
                    missing_gpus.append(key)
                    if fraction is not None:
                        coverage_fractions.append(fraction)
                    if gpu_covered is not None:
                        covered_seconds.append(gpu_covered)
                else:
                    gpu_energies.append(gpu_energy)
                    if gpu_covered is not None:
                        covered_seconds.append(gpu_covered)
                    if fraction is not None:
                        coverage_fractions.append(fraction)
            if gpu_energies:
                energy = sum(gpu_energies)
                # Combined GPU coverage is the WORST GPU, never the best:
                # one GPU with partial/no coverage cannot be hidden by another.
                coverage = (min(covered_seconds) if covered_seconds else 0.0)
                if coverage_fractions and len(coverage_fractions) < len(
                        per_gpu_samples):
                    coverage = 0.0
            else:
                if window_touches_samples:
                    coverage = (min(covered_seconds) if covered_seconds else 0.0)
                reason = (
                    "power window covered only by INVALID_POWER_GAP"
                    if gap_overlap_s > 0 and window_touches_samples
                    else "no power samples overlap window")
        if not per_gpu and available and reason:
            # Honest per-GPU visibility even when the window is invalid.
            for key in per_gpu_samples:
                per_gpu[key] = {
                    "energy_j": None, "covered_s": None,
                    "coverage_fraction": None,
                    "energy_per_token_j": None, "reason": reason,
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
            "per_gpu": per_gpu,
            "gpus_missing": missing_gpus,
            "gap_s": gap_overlap_s if per_gpu_samples else 0.0,
            "gap_detected": (gap_overlap_s > 0) if per_gpu_samples else False,
            "gap_coverage_note": (("INVALID_POWER_GAP in window; coverage "
                                   "reduced by gap_s") if gap_overlap_s > 0
                                  else None),
            "all_gpus_covered": (not missing_gpus) if per_gpu_samples else None,
            "reason": reason,
        }
    return out


def tokens_for_result_phase(phase: str, payload: Any) -> tuple[Any, str | None]:
    """Extract an honest token count for a standard run phase (or None)."""
    def _int_tokens(value: Any) -> int | None:
        if isinstance(value, int) and not isinstance(value, bool) and value > 0:
            return value
        return None

    if phase == "single_stream" and isinstance(payload, dict):
        total = 0
        found = False
        for recs in payload.values():
            for rec in recs or []:
                if isinstance(rec, dict) and rec.get("ok"):
                    ct = _int_tokens(rec.get("completion_tokens"))
                    if ct is not None:
                        total += ct
                        found = True
        return (total if found else None), ("completion_tokens" if found else None)
    if phase == "prefill" and isinstance(payload, list):
        total = 0.0
        found = False
        for row in payload:
            if not isinstance(row, dict):
                continue
            for pt in row.get("prompt_tokens") or []:
                if _is_num(pt) and float(pt) > 0:
                    total += float(pt)
                    found = True
        return (total if found else None), ("prompt_tokens" if found else None)
    if phase == "concurrency" and isinstance(payload, list):
        total = 0.0
        found = False
        for row in payload:
            if isinstance(row, dict) and _is_num(row.get("decode_tokens")):
                val = float(row["decode_tokens"])
                if val > 0:
                    total += val
                    found = True
        return (total if found else None), ("decode_tokens" if found else None)
    if phase == "cache" and isinstance(payload, list):
        total = 0
        found = False
        for row in payload:
            if isinstance(row, dict):
                ct = _int_tokens(row.get("completion_tokens"))
                if ct is not None:
                    total += ct
                    found = True
        return (total if found else None), ("completion_tokens" if found else None)
    return None, None

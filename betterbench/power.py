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
    return value if math.isfinite(value) else None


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


def parse_power_csv(text: str) -> dict:
    """Parse a 1-Hz power CSV into a relative-time watt series.

    Supports nvidia-smi's no-header CSV (timestamp,index,uuid,...,power.draw)
    and a header row naming ``timestamp`` and ``power.draw``/``power_w``.
    Rows without a parseable timestamp or finite watt reading are skipped.
    A file with no usable rows returns ``available: false`` + reason.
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
        "samples": [],
        "rows_skipped": 0,
    }
    raw_lines = [(i, line.strip()) for i, line in enumerate(text.splitlines())
                 if line.strip() and not line.lstrip().startswith("#")]
    if not raw_lines:
        base["reason"] = EMPTY_REASON
        return base

    ts_idx, power_idx = 0, 5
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
        jump = 1

    by_ts: dict[float, float] = {}
    gpu_index: Any = None
    gpu_uuid: Any = None
    skipped = 0
    for _, line in raw_lines[jump:]:
        parts = [p.strip().strip('"') for p in line.split(",")]
        if max(ts_idx, power_idx) >= len(parts):
            skipped += 1
            continue
        ts = _parse_timestamp(parts[ts_idx])
        watts = _parse_watts(parts[power_idx])
        if ts is None or watts is None:
            skipped += 1
            continue
        by_ts[ts] = watts          # duplicate timestamp: keep last reading
        if len(parts) >= 3:
            if gpu_index is None:
                try:
                    gpu_index = int(parts[1])
                except ValueError:
                    gpu_index = parts[1] if parts[1] else None
            if gpu_uuid is None and parts[2]:
                gpu_uuid = parts[2]
    if not by_ts:
        base["reason"] = UNPARSEABLE_REASON
        base["rows_skipped"] = skipped
        return base

    points = sorted(by_ts.items())
    t0 = points[0][0]
    t_last = points[-1][0]
    samples = [{"t_rel_s": round(ts - t0, 6),
                "power_w": round(watts, 6)} for ts, watts in points]
    watts_values = [w for _, w in points]
    dts = [b[0] - a[0] for a, b in zip(points, points[1:])]
    interval = _median_positive(dts)
    base.update({
        "available": True,
        "reason": None,
        "n": len(samples),
        "interval_s": round(interval, 6) if interval is not None else None,
        "t0": _iso_from_epoch(t0),
        "t0_epoch_s": round(t0, 6),
        "duration_s": round(t_last - t0, 6),
        "mean_w": round(sum(watts_values) / len(watts_values), 6),
        "min_w": round(min(watts_values), 6),
        "max_w": round(max(watts_values), 6),
        "gpu_index": gpu_index,
        "gpu_uuid": gpu_uuid,
        "samples": samples,
        "rows_skipped": skipped,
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


def energy_windows(series: dict, windows: dict[str, dict]) -> dict[str, dict]:
    """Integrate energy per named window and derive J per token."""
    out: dict[str, dict] = {}
    available = bool(isinstance(series, dict) and series.get("available"))
    t0 = series.get("t0_epoch_s") if available else None
    samples: list[tuple[float, float]] = []
    if available and _is_num(t0):
        for sample in series.get("samples") or []:
            rel = sample.get("t_rel_s") if isinstance(sample, dict) else None
            watts = sample.get("power_w") if isinstance(sample, dict) else None
            if _is_num(rel) and _is_num(watts):
                samples.append((float(t0) + float(rel), float(watts)))
    for name, spec in (windows or {}).items():
        spec = spec if isinstance(spec, dict) else {}
        start = spec.get("start")
        end = spec.get("end")
        tokens_raw = spec.get("tokens")
        tokens = (float(tokens_raw)
                  if _is_num(tokens_raw) and float(tokens_raw) > 0 else None)
        if tokens is not None and tokens.is_integer():
            tokens = int(tokens)
        energy = None
        reason = None
        coverage = 0.0
        if not available:
            reason = series.get("reason") if isinstance(series, dict) else NO_POWER_REASON
            reason = reason or NO_POWER_REASON
        elif not _is_num(start) or not _is_num(end) or float(end) <= float(start):
            reason = "window needs numeric start < end"
        elif not samples:
            reason = "power series has no samples"
        else:
            energy = integrate_energy_j(samples, float(start), float(end))
            if energy is None:
                reason = "no power samples overlap window"
            else:
                lo = max(float(start), samples[0][0])
                hi = min(float(end), samples[-1][0])
                coverage = max(0.0, hi - lo)
        duration = (float(end) - float(start)
                    if _is_num(start) and _is_num(end) else None)
        out[name] = {
            "start": start,
            "end": end,
            "duration_s": duration,
            "covered_s": coverage if energy is not None else None,
            "energy_j": energy,
            "energy_per_token_j": (energy / tokens
                                   if energy is not None and tokens else None),
            "tokens": tokens,
            "token_basis": spec.get("token_basis"),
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

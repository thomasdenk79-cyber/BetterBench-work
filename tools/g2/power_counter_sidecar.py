"""Standalone NVML cumulative-energy counter sidecar (separate artifact).

Writes the additive ``power_counter.csv`` consumed by
``betterbench power-attach --counter-log``::

    timestamp,uuid,energy_mJ_total

Header is written once; rows are UTC-Z timestamps plus the raw millijoule
monotonic counter from ``nvmlDeviceGetTotalEnergyConsumption`` per GPU UUID.
The counter is written raw (never rescaled or smoothed); reset/wrap handling
happens in ``betterbench/power_counter.py``.  A failed query tick writes an
honest ``INVALID_COUNTER_GAP`` marker line instead of zero-filling.

Guest deployment (standalone, stdlib + libnvidia-ml via ctypes only)::

    python3 power_counter_sidecar.py --uuids GPU-... \
        --out "$DEST_DIR/power_counter.csv" --interval 1.0 \
        --until-file "$DEST_DIR/stop"

Exit codes: 0 success, 2 hard error (no output file, existing output is never
overwritten).
"""
from __future__ import annotations

import argparse
import ctypes
import math
import os
import secrets
import signal
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

SCHEMA = "power-counter-sidecar/1"
HEADER = "timestamp,uuid,energy_mJ_total"
GAP_MARKER = "INVALID_COUNTER_GAP"
DEFAULT_INTERVAL_S = 1.0


class SidecarError(RuntimeError):
    """Hard failure; no half CSV is left behind."""


class CounterQueryError(SidecarError):
    """A single NVML counter read failed (recorded as an honest gap)."""


def _wall_iso(epoch_s: float) -> str:
    dt = datetime.fromtimestamp(epoch_s, timezone.utc)
    return dt.isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _normalize_uuids(values) -> list[str]:
    out: list[str] = []
    for raw in values or []:
        for part in str(raw).split(","):
            uuid = part.strip()
            if not uuid:
                continue
            if uuid in out:
                raise SidecarError(f"duplicate UUID in --uuids: {uuid}")
            out.append(uuid)
    if not out:
        raise SidecarError("no GPU UUIDs supplied (--uuids is required)")
    return out


class NvmlCounter:
    """Minimal ctypes binding for ``nvmlDeviceGetTotalEnergyConsumption``."""

    def __init__(self, uuids: list[str], library: str = "libnvidia-ml.so.1"):
        try:
            self.lib = ctypes.CDLL(library)
        except OSError as exc:
            raise SidecarError(f"cannot load {library}: {exc}") from exc
        self.lib.nvmlInit_v2.restype = ctypes.c_int
        self.lib.nvmlShutdown.restype = ctypes.c_int
        self.lib.nvmlDeviceGetHandleByUUID.argtypes = [
            ctypes.c_char_p, ctypes.POINTER(ctypes.c_void_p)]
        self.lib.nvmlDeviceGetHandleByUUID.restype = ctypes.c_int
        self.lib.nvmlDeviceGetTotalEnergyConsumption.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_ulonglong)]
        self.lib.nvmlDeviceGetTotalEnergyConsumption.restype = ctypes.c_int
        rc = self.lib.nvmlInit_v2()
        if rc != 0:
            raise SidecarError(f"nvmlInit_v2 failed rc={rc}")
        self.uuids = list(uuids)
        self.handle = ctypes.c_void_p()
        self.handles: dict[str, ctypes.c_void_p] = {}
        try:
            for uuid in self.uuids:
                handle = ctypes.c_void_p()
                rc = self.lib.nvmlDeviceGetHandleByUUID(
                    uuid.encode("utf-8"), ctypes.byref(handle))
                if rc != 0:
                    raise SidecarError(
                        f"nvmlDeviceGetHandleByUUID failed rc={rc} for {uuid}")
                self.handles[uuid] = handle
        except Exception:
            self.close()
            raise

    def read(self) -> dict[str, float]:
        values: dict[str, float] = {}
        for uuid in self.uuids:
            value = ctypes.c_ulonglong()
            rc = self.lib.nvmlDeviceGetTotalEnergyConsumption(
                self.handles[uuid], ctypes.byref(value))
            if rc != 0:
                raise CounterQueryError(
                    f"nvmlDeviceGetTotalEnergyConsumption failed rc={rc} "
                    f"for {uuid}")
            number = float(value.value)
            if not math.isfinite(number) or number < 0:
                raise CounterQueryError(
                    f"NVML returned invalid counter for {uuid}: {value.value}")
            values[uuid] = number
        return values

    def close(self) -> None:
        try:
            self.lib.nvmlShutdown()
        except Exception:
            pass


class _SignalStop:
    def __init__(self) -> None:
        self._flag = False

    def set(self) -> None:
        self._flag = True

    def is_set(self) -> bool:
        return self._flag

    def wait(self, timeout: float) -> bool:
        deadline = time.monotonic() + max(0.0, float(timeout))
        while not self._flag:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return False
            time.sleep(min(0.02, remaining))
        return True


def run_counter_sidecar(*, uuids=None, out, interval: float = 1.0,
                        duration: float | None = None,
                        until_file: str | None = None,
                        stop_event=None, counter_reader=None,
                        nvml_library: str = "libnvidia-ml.so.1",
                        wall_clock=None) -> dict:
    wanted = _normalize_uuids(uuids)
    try:
        interval_s = float(interval)
    except (TypeError, ValueError) as exc:
        raise SidecarError(f"invalid --interval: {interval!r}") from exc
    if not math.isfinite(interval_s) or interval_s <= 0:
        raise SidecarError(
            f"--interval must be a positive finite number: {interval!r}")
    duration_s = None
    if duration is not None:
        try:
            duration_s = float(duration)
        except (TypeError, ValueError) as exc:
            raise SidecarError(f"invalid --duration: {duration!r}") from exc
        if not math.isfinite(duration_s) or duration_s <= 0:
            raise SidecarError(f"--duration must be positive: {duration!r}")
    if duration_s is not None and until_file:
        raise SidecarError("--duration and --until-file are mutually exclusive")
    out_path = Path(out)
    if os.path.lexists(str(out_path)):
        raise SidecarError(f"output already exists (immutable): {out_path}")
    stop = stop_event if stop_event is not None else _SignalStop()
    wall_now = wall_clock if wall_clock is not None else time.time
    reader = counter_reader if counter_reader is not None else NvmlCounter(
        wanted, nvml_library)
    own_reader = counter_reader is None
    start_mono = time.monotonic()
    try:
        first = reader.read()  # fail closed before opening any output file
    except Exception as exc:
        if own_reader:
            reader.close()
        if isinstance(exc, SidecarError):
            raise
        raise SidecarError(f"initial counter read failed: {exc}") from exc
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(
        f".{out_path.name}.{os.getpid()}.{secrets.token_hex(8)}.tmp")
    handle = None
    samples = 0
    failed_queries = 0
    gaps = 0
    stop_reason = "duration"
    last_emit_mono: float | None = None
    gap_threshold = max(interval_s * 1.5, interval_s + 0.5)

    def emit(values: dict[str, float], mono_s: float) -> None:
        nonlocal samples, gaps, last_emit_mono
        wall_epoch = float(wall_now())
        wall_iso = _wall_iso(wall_epoch)
        if last_emit_mono is not None:
            delta = mono_s - last_emit_mono
            if delta > gap_threshold:
                gaps += 1
                handle.write(
                    f"{GAP_MARKER}, {wall_iso}, gap_s={delta:.3f}\n")
        last_emit_mono = mono_s
        for uuid in wanted:
            handle.write(f"{wall_iso},{uuid},{int(values[uuid])}\n")
        handle.flush()
        os.fsync(handle.fileno())
        samples += 1

    try:
        handle = tmp_path.open("x", encoding="utf-8")
        handle.write(HEADER + "\n")
        handle.flush()
        emit(first, time.monotonic())
        next_tick = start_mono + interval_s
        while True:
            if stop.is_set():
                stop_reason = "signal"
                break
            if duration_s is not None and (
                    time.monotonic() - start_mono) >= duration_s:
                stop_reason = "duration"
                break
            if until_file and Path(until_file).exists():
                stop_reason = "until-file"
                break
            wait = min(0.1, max(0.0, next_tick - time.monotonic()))
            if stop.wait(wait):
                stop_reason = "signal"
                break
            if until_file and Path(until_file).exists():
                stop_reason = "until-file"
                break
            if time.monotonic() >= next_tick:
                mono_s = time.monotonic()
                try:
                    values = reader.read()
                except CounterQueryError:
                    failed_queries += 1
                    gap_s = (mono_s - last_emit_mono
                             if last_emit_mono is not None else 0.0)
                    wall_iso = _wall_iso(float(wall_now()))
                    handle.write(
                        f"{GAP_MARKER}, {wall_iso}, gap_s={gap_s:.3f}\n")
                    handle.flush()
                    os.fsync(handle.fileno())
                    gaps += 1
                except Exception as exc:
                    raise SidecarError(
                        f"counter read failed: {exc}") from exc
                else:
                    emit(values, mono_s)
                while next_tick <= time.monotonic():
                    next_tick += interval_s
        # Graceful final sample; an honest gap marker if it fails.
        try:
            values = reader.read()
        except CounterQueryError:
            failed_queries += 1
            mono_s = time.monotonic()
            gap_s = (mono_s - last_emit_mono
                     if last_emit_mono is not None else 0.0)
            gaps += 1
            handle.write(
                f"{GAP_MARKER}, {_wall_iso(float(wall_now()))}, "
                f"gap_s={gap_s:.3f}\n")
        else:
            emit(values, time.monotonic())
        handle.flush()
        os.fsync(handle.fileno())
        handle.close()
        handle = None
        try:
            os.link(tmp_path, out_path)
        except FileExistsError as exc:
            raise SidecarError(
                f"output already exists (immutable): {out_path}") from exc
        except OSError as exc:
            raise SidecarError(
                f"cannot publish output {out_path}: {exc}") from exc
        tmp_path.unlink()
    except Exception:
        if handle is not None:
            try:
                handle.close()
            except OSError:
                pass
        try:
            tmp_path.unlink()
        except OSError:
            pass
        raise
    finally:
        if own_reader:
            reader.close()
    return {
        "schema": SCHEMA,
        "out": str(out_path),
        "uuids": wanted,
        "samples": samples,
        "rows": samples * len(wanted),
        "gaps": gaps,
        "failed_queries": failed_queries,
        "interval_s": interval_s,
        "duration_s": round(time.monotonic() - start_mono, 6),
        "stop_reason": stop_reason,
        "format": "header-timestamp-uuid-energy_mJ_total",
    }


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="betterbench-power-counter-sidecar",
        description="NVML cumulative energy counter CSV sampler keyed by UUID")
    p.add_argument("--uuids", nargs="+", required=True,
                   help="required GPU UUIDs (space- or comma-separated)")
    p.add_argument("--out", required=True,
                   help="output CSV path (fail if it already exists)")
    p.add_argument("--interval", type=float, default=DEFAULT_INTERVAL_S,
                   help="sampling interval in seconds (default 1.0)")
    p.add_argument("--duration", type=float, default=None,
                   help="stop cleanly after this many seconds")
    p.add_argument("--until-file", default=None,
                   help="stop cleanly when this file exists")
    p.add_argument("--nvml-library", default="libnvidia-ml.so.1",
                   help="NVML shared library name/path")
    return p


def main(argv=None) -> int:
    args = _build_parser().parse_args(argv)
    stop = _SignalStop()

    def _handle(signum, _frame):
        stop.set()

    old_term = signal.signal(signal.SIGTERM, _handle)
    old_int = signal.signal(signal.SIGINT, _handle)
    try:
        summary = run_counter_sidecar(
            uuids=args.uuids, out=args.out, interval=args.interval,
            duration=args.duration, until_file=args.until_file,
            stop_event=stop, nvml_library=args.nvml_library)
    except SidecarError as exc:
        print(f"power-counter-sidecar: {exc}", file=sys.stderr)
        return 2
    finally:
        signal.signal(signal.SIGTERM, old_term)
        signal.signal(signal.SIGINT, old_int)
    print(f"power-counter-sidecar: wrote {summary['out']} "
          f"({summary['samples']} samples, {len(summary['uuids'])} UUIDs, "
          f"gaps={summary['gaps']}, failed_queries={summary['failed_queries']}, "
          f"stop={summary['stop_reason']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

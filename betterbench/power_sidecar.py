"""1-Hz GPU power sidecar keyed by UUID (external --power-log producer).

The sidecar is a thin producer for ``betterbench --power-log``: it samples
``nvidia-smi`` once per interval and writes the exact headerless 8-column
B1/G2 power-log CSV that :func:`betterbench.power.parse_power_csv` reads:

    timestamp, index, uuid, utilization.gpu, clocks.sm, power.draw,
    temperature.gpu, memory.used

Parser contract (``betterbench/power.py``): column 0 is the wall timestamp
(UTC ISO-8601 with explicit ``Z``; never a naive local timestamp), column 1
is the display index only (never identity), column 2 is the GPU UUID
(identity), column 5 is ``power.draw`` in watts.  No extra columns or header
are invented.  The sampler runs on the guest (where ``nvidia-smi`` sees the
window GPUs), normally via ``--uuids`` with both live guest UUIDs; indices are
never used for identity.

Honesty rules:
* UUIDs are mandatory (``--uuids`` or derived from ``--targets``).  A missing
  requested UUID, an unexpected/unknown UUID, a duplicate UUID, a nonzero
  ``nvidia-smi`` exit, an empty/unparseable response or a malformed field is a
  hard error (nonzero exit, no success CSV) and is NEVER retried.
* Transient ``nvidia-smi`` timeouts are retried a bounded number of times
  (``--query-timeout`` default 6 s per call; ``--max-retries`` default 2).
  Identity/format/rc errors fail immediately; only timeouts enter the retry
  loop.  A first-sample timeout after retries still fails closed before the
  output file is opened.
* A scheduling gap longer than the 1-Hz threshold writes an explicit
  ``INVALID_POWER_GAP`` marker line (skipped by the parser and visible in
  ``rows_skipped``); there is no zero-fill and no interpolation by this tool.
  An exhausted poll timeout and an exhausted final-sample timeout also write
  such an honest marker and keep the CSV instead of destroying the window.
* Output is written to a temp file and renamed only after a clean finish; a
  hard error leaves no half CSV behind.
* SIGTERM/SIGINT trigger a graceful stop with one final sample attempt.  On
  shutdown the final sample uses a single attempt with a short timeout (at
  most 2 s, no retries) so stopping never burns ``max_retries x
  query_timeout`` seconds; if it still times out, an honest
  ``INVALID_POWER_GAP`` marker is written and the CSV closes cleanly.

Guest deployment (standalone, stdlib only): this file is self-contained and
imports no ``betterbench`` package module, so it can be copied as one file
into the guest ``$DEST_DIR`` and run with the guest Python::

    $DEST_DIR/.venv/bin/python $DEST_DIR/power_sidecar.py \
        --uuids GPU-780d3589-... GPU-0b9d76fe-... \
        --interval 1.0 --out "$DEST_DIR/power.csv" \
        --until-file "$DEST_DIR/stop"

The host harness passes ``$DEST_DIR/power.csv`` to ``betterbench peer-run
--power-log`` after the transfer.  The 8-column CSV/UTC-Z/``INVALID_POWER_GAP``
and strict UUID error contract is identical for the module and standalone
entry points.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import secrets
import shutil
import signal
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

SCHEMA = "power-sidecar/1"
# Headerless 8-column parser contract: col0 timestamp (we write UTC Z),
# col1 index (display only), col2 uuid, col3 util, col4 sm clock, col5
# power.draw, col6 temperature, col7 memory.used.
QUERY_FIELDS = (
    "index", "uuid", "utilization.gpu", "clocks.sm", "power.draw",
    "temperature.gpu", "memory.used",
)
CSV_COLUMNS = 8
REQUIRED_NUMERIC = (
    "index", "utilization.gpu", "clocks.sm", "power.draw",
    "temperature.gpu", "memory.used",
)
GAP_MARKER = "INVALID_POWER_GAP"
DEFAULT_QUERY_TIMEOUT_S = 6.0
DEFAULT_MAX_RETRIES = 2
MAX_QUERY_TIMEOUT_S = 60.0
MAX_RETRIES_LIMIT = 10


class SidecarError(RuntimeError):
    """A hard sidecar failure (no silent zeros, no half success CSV)."""


class SidecarTimeout(SidecarError):
    """A transient nvidia-smi timeout (retried; identity errors are not)."""


class _SignalStop:
    """Lock-free stop flag safe to set from a Python signal handler.

    ``threading.Event.set()`` acquires a non-reentrant condition lock; if a
    signal arrives while the main thread holds that lock (in ``wait`` or
    ``is_set``), the handler deadlocks.  This flag only assigns a boolean in
    the handler and polls in ``wait``.
    """

    def __init__(self) -> None:
        self._flag = False

    def set(self) -> None:
        self._flag = True

    def is_set(self) -> bool:
        return self._flag

    def wait(self, timeout: float | None = None) -> bool:
        if self._flag:
            return True
        if timeout is None:
            while not self._flag:
                time.sleep(0.01)
            return True
        deadline = time.monotonic() + max(0.0, float(timeout))
        while not self._flag:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return False
            time.sleep(min(0.01, remaining))
        return True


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
        raise SidecarError("no GPU UUIDs supplied (--uuids or --targets)")
    return out


def _uuids_from_targets(path: str | Path) -> list[str]:
    try:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SidecarError(f"cannot read targets file {path}: {exc}") from exc
    targets = raw.get("targets") if isinstance(raw, dict) else raw
    if not isinstance(targets, list) or not targets:
        raise SidecarError("targets file has no target list")
    uuids: list[str] = []
    for i, target in enumerate(targets):
        if not isinstance(target, dict):
            raise SidecarError(f"targets[{i}] is not an object")
        gpu_uuids = target.get("gpu_uuids")
        if not isinstance(gpu_uuids, list):
            raise SidecarError(f"targets[{i}].gpu_uuids missing")
        for value in gpu_uuids:
            if isinstance(value, str) and value.strip() and value.strip() not in uuids:
                uuids.append(value.strip())
    if not uuids:
        raise SidecarError("targets file has no gpu_uuids")
    return _normalize_uuids(uuids)


def _wall_iso(epoch_s: float) -> str:
    dt = datetime.fromtimestamp(epoch_s, timezone.utc)
    return dt.isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _parse_number(field: str, value: str, uuid: str) -> float:
    text = value.strip().strip('"').strip("'")
    if not text or text.lower() in ("n/a", "[n/a]", "unknown", "nan"):
        raise SidecarError(
            f"nvidia-smi returned missing value for {field} on {uuid}: {value!r}")
    try:
        number = float(text)
    except ValueError as exc:
        raise SidecarError(
            f"nvidia-smi returned non-numeric {field} on {uuid}: {value!r}") from exc
    if not math.isfinite(number):
        raise SidecarError(
            f"nvidia-smi returned non-finite {field} on {uuid}: {value!r}")
    if number < 0:
        raise SidecarError(
            f"nvidia-smi returned negative {field} on {uuid}: {value!r}")
    if field == "index" and not number.is_integer():
        raise SidecarError(
            f"nvidia-smi returned non-integer {field} on {uuid}: {value!r}")
    return number


def _query_rows(nvidia_smi: str, uuids: list[str], timeout_s: float) -> dict[str, dict]:
    """Run nvidia-smi once and return the requested UUID rows."""
    query = ",".join(QUERY_FIELDS)
    cmd = [nvidia_smi, f"--query-gpu={query}", "--format=csv,noheader,nounits"]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True,
                              timeout=timeout_s)
    except FileNotFoundError as exc:
        raise SidecarError(f"nvidia-smi not found: {nvidia_smi}") from exc
    except subprocess.TimeoutExpired as exc:
        raise SidecarTimeout(
            f"nvidia-smi timed out after {timeout_s:.1f}s") from exc
    except OSError as exc:
        raise SidecarError(f"cannot run nvidia-smi: {exc}") from exc
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip()
        raise SidecarError(
            f"nvidia-smi failed rc={proc.returncode}: {detail or 'no output'}")
    lines = [line.strip() for line in (proc.stdout or "").splitlines()
             if line.strip()]
    if not lines:
        raise SidecarError("nvidia-smi returned no GPU rows")
    seen: dict[str, dict] = {}
    for line_index, line in enumerate(lines):
        parts = [p.strip() for p in line.split(",")]
        if len(parts) != len(QUERY_FIELDS):
            raise SidecarError(
                f"nvidia-smi row {line_index} has {len(parts)} fields, "
                f"expected {len(QUERY_FIELDS)}: {line!r}")
        row = dict(zip(QUERY_FIELDS, parts))
        uuid = row.get("uuid", "").strip()
        if not uuid:
            raise SidecarError(f"nvidia-smi row {line_index} has empty UUID")
        if uuid in seen:
            raise SidecarError(f"nvidia-smi returned duplicate UUID: {uuid}")
        for field in REQUIRED_NUMERIC:
            parsed = _parse_number(field, row.get(field, ""), uuid)
            row[field] = parsed
        seen[uuid] = row
    unknown = [u for u in seen if u not in uuids]
    if unknown:
        raise SidecarError(
            "nvidia-smi returned UUID(s) not in --uuids: " + ", ".join(unknown))
    missing = [u for u in uuids if u not in seen]
    if missing:
        raise SidecarError(
            "nvidia-smi missing requested UUID(s): " + ", ".join(missing)
            + " (saw: " + ", ".join(sorted(seen)) + ")")
    return {u: seen[u] for u in uuids}


def _fmt_num(value: float) -> str:
    return f"{value:.3f}".rstrip("0").rstrip(".")


def _sample_row_text(uuid: str, row: dict, wall_iso: str) -> str:
    """One 8-column parser-contract CSV line."""
    return ", ".join([
        wall_iso,
        str(int(row["index"])),
        uuid,
        _fmt_num(row["utilization.gpu"]),
        _fmt_num(row["clocks.sm"]),
        _fmt_num(row["power.draw"]),
        _fmt_num(row["temperature.gpu"]),
        _fmt_num(row["memory.used"]),
    ])


def _query_with_retry(nvidia_smi: str, uuids: list[str], timeout_s: float,
                      max_retries: int, *, stop=None,
                      retry_backoff_s: float = 0.05):
    """Run nvidia-smi with bounded retries for transient timeouts only.

    Identity/format/rc errors (``SidecarError`` but not ``SidecarTimeout``)
    fail closed immediately without retry.  Timeouts are retried
    ``max_retries`` times; if every attempt times out, ``SidecarTimeout`` is
    raised so the caller can record an honest gap marker.
    """
    attempts = int(max_retries) + 1
    for attempt in range(attempts):
        try:
            return _query_rows(nvidia_smi, uuids, timeout_s)
        except SidecarTimeout:
            if attempt >= attempts - 1:
                raise
            if stop is not None and stop.is_set():
                raise
            backoff = min(0.5, retry_backoff_s * (2 ** attempt))
            if stop is not None:
                stop.wait(backoff)
            else:
                time.sleep(backoff)
    raise SidecarTimeout(f"nvidia-smi timed out after {timeout_s:.1f}s")


def run_sidecar(*, uuids=None, targets=None, out, interval: float = 1.0,
                duration: float | None = None, until_file: str | None = None,
                nvidia_smi: str | None = None, stop_event=None,
                timeout_s: float | None = None, query_timeout: float | None = None,
                max_retries: int = DEFAULT_MAX_RETRIES,
                wall_clock=None) -> dict:
    """Sample GPU power at 1 Hz into the headerless 8-column power CSV.

    Returns a small summary dict; raises :class:`SidecarError` on any hard
    failure (identity/format/rc errors and first-sample timeout).  A transient
    timeout while polling is retried and, if still failing, recorded as an
    explicit ``INVALID_POWER_GAP`` marker (never zero-filled or interpolated)
    instead of destroying the whole window.  The output is atomically renamed
    only after a clean finish.
    """
    if uuids:
        wanted = _normalize_uuids(uuids)
    elif targets:
        wanted = _uuids_from_targets(targets)
    else:
        raise SidecarError("--uuids or --targets is required")
    try:
        interval_s = float(interval)
    except (TypeError, ValueError) as exc:
        raise SidecarError(f"invalid --interval: {interval!r}") from exc
    if not (interval_s > 0) or interval_s != interval_s or interval_s in (
            float("inf"), float("-inf")):
        raise SidecarError(f"--interval must be a positive finite number: {interval!r}")
    duration_s = None
    if duration is not None:
        try:
            duration_s = float(duration)
        except (TypeError, ValueError) as exc:
            raise SidecarError(f"invalid --duration: {duration!r}") from exc
        if not (duration_s > 0) or duration_s == float("inf"):
            raise SidecarError(f"--duration must be positive: {duration!r}")
    if duration_s is not None and until_file:
        raise SidecarError("--duration and --until-file are mutually exclusive")
    out_path = Path(out)
    if os.path.lexists(str(out_path)):
        raise SidecarError(f"output already exists (immutable): {out_path}")
    exe = nvidia_smi or shutil.which("nvidia-smi")
    if not exe:
        raise SidecarError("nvidia-smi not found in PATH")
    chosen_timeout = (query_timeout if query_timeout is not None
                      else timeout_s if timeout_s is not None
                      else DEFAULT_QUERY_TIMEOUT_S)
    try:
        timeout = float(chosen_timeout)
    except (TypeError, ValueError) as exc:
        raise SidecarError(
            f"invalid --query-timeout: {chosen_timeout!r}") from exc
    if not math.isfinite(timeout) or not (0 < timeout <= MAX_QUERY_TIMEOUT_S):
        raise SidecarError(
            f"--query-timeout must be in (0, {MAX_QUERY_TIMEOUT_S:g}] seconds: "
            f"{chosen_timeout!r}")
    if (isinstance(max_retries, bool) or not isinstance(max_retries, int)
            or not (0 <= max_retries <= MAX_RETRIES_LIMIT)):
        raise SidecarError(
            f"--max-retries must be an integer in [0, {MAX_RETRIES_LIMIT}]: "
            f"{max_retries!r}")
    stop = stop_event if stop_event is not None else threading.Event()
    wall_now = wall_clock if wall_clock is not None else time.time

    # First sample and UUID validation happen before creating any output file.
    start_mono = time.monotonic()
    # First-sample timeouts are retried too; if nvidia-smi still cannot answer,
    # fail closed before any CSV exists (identity cannot be verified).
    rows = _query_with_retry(exe, wanted, timeout, max_retries, stop=stop)
    last_wall_epoch: float | None = None
    last_emit_mono: float | None = None
    gap_threshold = max(interval_s * 1.5, interval_s + 0.5)
    samples = 0
    gaps = 0
    failed_queries = 0
    stop_reason = "duration"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # Unique staging name: never clobber another sidecar's temp file.
    tmp_path = out_path.with_name(
        f".{out_path.name}.{os.getpid()}.{secrets.token_hex(8)}.tmp")
    handle = None
    pending_gap_start_mono: float | None = None
    try:
        handle = tmp_path.open("x", encoding="utf-8")

        def _next_wall_epoch() -> float:
            nonlocal last_wall_epoch
            wall_epoch = float(wall_now())
            if last_wall_epoch is not None and wall_epoch <= last_wall_epoch:
                wall_epoch = last_wall_epoch + 0.001
            last_wall_epoch = wall_epoch
            return wall_epoch

        def write_gap(gap_s: float) -> float:
            """Explicit gap marker covering elapsed sampling time (no rows)."""
            nonlocal gaps
            gaps += 1
            wall_epoch = _next_wall_epoch()
            handle.write(
                f"{GAP_MARKER}, {_wall_iso(wall_epoch)}, "
                f"gap_s={max(0.0, float(gap_s)):.3f}\n")
            handle.flush()
            os.fsync(handle.fileno())
            return wall_epoch

        def emit(rows_now: dict[str, dict]) -> None:
            nonlocal last_emit_mono, samples, gaps, pending_gap_start_mono
            mono_s = time.monotonic()
            wall_epoch = _next_wall_epoch()
            # One single gap marker per outage, in the monotonic domain: from
            # the last successful sample (or failure start) to this sample.
            # Never write overlapping gap markers or mix wall/monotonic deltas.
            if pending_gap_start_mono is not None:
                gap_s = mono_s - pending_gap_start_mono
                if gap_s > 0:
                    gaps += 1
                    handle.write(
                        f"{GAP_MARKER}, {_wall_iso(wall_epoch)}, "
                        f"gap_s={gap_s:.3f}\n")
                    handle.flush()
                    os.fsync(handle.fileno())
                pending_gap_start_mono = None
            elif last_emit_mono is not None:
                delta = mono_s - last_emit_mono
                if delta > gap_threshold:
                    write_gap(delta)
            last_emit_mono = mono_s
            wall_iso = _wall_iso(wall_epoch)
            for uuid in wanted:
                handle.write(_sample_row_text(
                    uuid, rows_now[uuid], wall_iso) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
            samples += 1

        def mark_query_gap() -> None:
            """Record a failed query tick as an honest gap without aborting."""
            nonlocal pending_gap_start_mono
            mono_s = time.monotonic()
            if pending_gap_start_mono is None:
                pending_gap_start_mono = (
                    last_emit_mono if last_emit_mono is not None else mono_s)
            # Do not advance last_emit_mono: the next successful emit closes
            # the whole outage once from the last good sample.

        def close_pending_gap() -> None:
            nonlocal pending_gap_start_mono
            if pending_gap_start_mono is None:
                return
            mono_s = time.monotonic()
            gap_s = mono_s - pending_gap_start_mono
            if gap_s > 0:
                write_gap(gap_s)
            pending_gap_start_mono = None

        emit(rows)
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
                try:
                    rows = _query_with_retry(
                        exe, wanted, timeout, max_retries, stop=stop)
                except SidecarTimeout:
                    # Transient timeout after bounded retries: honest gap
                    # marker, keep sampling; never lose the whole CSV.
                    mark_query_gap()
                    failed_queries += 1
                else:
                    emit(rows)
                while next_tick <= time.monotonic():
                    next_tick += interval_s
        # Graceful stop: one final sample line with a single short attempt
        # (<=2 s, no retries) so stopping never burns max_retries x
        # query_timeout; a final timeout is recorded as an honest gap marker
        # and the CSV still closes cleanly.
        final_timeout = min(timeout, 2.0)
        final_retries = 0
        try:
            rows = _query_with_retry(
                exe, wanted, final_timeout, final_retries, stop=stop)
        except SidecarTimeout:
            mark_query_gap()
            close_pending_gap()
            failed_queries += 1
        else:
            emit(rows)
        handle.flush()
        os.fsync(handle.fileno())
        handle.close()
        handle = None
        # Atomic exclusive publish: os.link fails with FileExistsError if
        # another writer won the race, so the output stays immutable.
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
    return {
        "schema": SCHEMA,
        "out": str(out_path),
        "uuids": wanted,
        "samples": samples,
        "rows": samples * len(wanted),
        "gaps": gaps,
        "failed_queries": failed_queries,
        "query_timeout_s": timeout,
        "max_retries": max_retries,
        "interval_s": interval_s,
        "duration_s": round(time.monotonic() - start_mono, 6),
        "stop_reason": stop_reason,
        "format": "headerless-8-column-nvidia-smi",
    }


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="betterbench-power-sidecar",
        description="1-Hz nvidia-smi power CSV sampler keyed by GPU UUID")
    p.add_argument("--uuids", nargs="+", default=None,
                   help="required GPU UUIDs (space- or comma-separated); "
                        "alternative to --targets")
    p.add_argument("--targets", default=None,
                   help="peer-run targets JSON; derives the gpu_uuids list")
    p.add_argument("--interval", type=float, default=1.0,
                   help="sampling interval in seconds (default 1.0)")
    p.add_argument("--out", required=True,
                   help="output CSV path (fail if it already exists)")
    p.add_argument("--duration", type=float, default=None,
                   help="stop cleanly after this many seconds")
    p.add_argument("--until-file", default=None,
                   help="stop cleanly when this file exists")
    p.add_argument("--nvidia-smi", default=None,
                   help="override nvidia-smi executable (default: PATH)")
    p.add_argument("--query-timeout", type=float, default=None,
                   metavar="SEC",
                   help="per-call nvidia-smi timeout in seconds "
                        f"(default {DEFAULT_QUERY_TIMEOUT_S:g})")
    p.add_argument("--max-retries", type=int, default=DEFAULT_MAX_RETRIES,
                   metavar="N",
                   help="retry a transient nvidia-smi timeout N times before "
                        f"recording an INVALID_POWER_GAP (default "
                        f"{DEFAULT_MAX_RETRIES})")
    return p


def main(argv=None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    stop = _SignalStop()

    def _handle(signum, _frame):
        stop.set()

    old_term = signal.signal(signal.SIGTERM, _handle)
    old_int = signal.signal(signal.SIGINT, _handle)
    try:
        summary = run_sidecar(
            uuids=args.uuids, targets=args.targets, out=args.out,
            interval=args.interval, duration=args.duration,
            until_file=args.until_file, nvidia_smi=args.nvidia_smi,
            stop_event=stop, query_timeout=args.query_timeout,
            max_retries=args.max_retries)
    except SidecarError as exc:
        print(f"power-sidecar: {exc}", file=sys.stderr)
        return 2
    finally:
        signal.signal(signal.SIGTERM, old_term)
        signal.signal(signal.SIGINT, old_int)
    print(f"power-sidecar: wrote {summary['out']} "
          f"({summary['samples']} samples, {len(summary['uuids'])} UUIDs, "
          f"gaps={summary['gaps']}, failed_queries={summary.get('failed_queries', 0)}, "
          f"stop={summary['stop_reason']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

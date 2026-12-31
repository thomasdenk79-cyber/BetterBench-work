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
  requested UUID, an unexpected/unknown UUID, a duplicate UUID, a failing or
  empty ``nvidia-smi`` call, or an unparseable field is a hard error (nonzero
  exit, no success CSV).
* A scheduling gap longer than the 1-Hz threshold writes an explicit
  ``INVALID_POWER_GAP`` marker line (skipped by the parser and visible in
  ``rows_skipped``); there is no zero-fill and no interpolation by this tool.
* Output is written to a temp file and renamed only after a clean finish; an
  error leaves no half CSV behind.
* SIGTERM/SIGINT trigger a graceful stop with one final sample line.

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
import os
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


class SidecarError(RuntimeError):
    """A hard sidecar failure (no silent zeros, no half success CSV)."""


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
    if number != number or number in (float("inf"), float("-inf")):
        raise SidecarError(
            f"nvidia-smi returned non-finite {field} on {uuid}: {value!r}")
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
        raise SidecarError(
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


def run_sidecar(*, uuids=None, targets=None, out, interval: float = 1.0,
                duration: float | None = None, until_file: str | None = None,
                nvidia_smi: str | None = None, stop_event=None,
                timeout_s: float | None = None, wall_clock=None) -> dict:
    """Sample GPU power at 1 Hz into the headerless 8-column power CSV.

    Returns a small summary dict; raises :class:`SidecarError` on any hard
    failure. The output is atomically renamed only after a clean finish.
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
    if out_path.exists():
        raise SidecarError(f"output already exists (immutable): {out_path}")
    exe = nvidia_smi or shutil.which("nvidia-smi")
    if not exe:
        raise SidecarError("nvidia-smi not found in PATH")
    timeout = (timeout_s if timeout_s is not None
               else max(2.0, min(10.0, interval_s * 2.0)))
    stop = stop_event if stop_event is not None else threading.Event()
    wall_now = wall_clock if wall_clock is not None else time.time

    # First sample and UUID validation happen before creating any output file.
    start_wall = time.time()
    start_mono = time.monotonic()
    rows = _query_rows(exe, wanted, timeout)
    last_wall_epoch: float | None = None
    last_emit_mono: float | None = None
    gap_threshold = max(interval_s * 1.5, interval_s + 0.5)
    samples = 0
    gaps = 0
    stop_reason = "duration"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(out_path.name + ".tmp")
    if tmp_path.exists():
        tmp_path.unlink()
    handle = None
    try:
        handle = tmp_path.open("x", encoding="utf-8")

        def emit(rows_now: dict[str, dict]) -> None:
            nonlocal last_wall_epoch, last_emit_mono, samples, gaps
            wall_epoch = float(wall_now())
            if last_wall_epoch is not None and wall_epoch <= last_wall_epoch:
                wall_epoch = last_wall_epoch + 0.001
            last_wall_epoch = wall_epoch
            mono_s = time.monotonic()
            if last_emit_mono is not None:
                delta = mono_s - last_emit_mono
                if delta > gap_threshold:
                    gaps += 1
                    handle.write(
                        f"{GAP_MARKER}, {_wall_iso(wall_epoch)}, "
                        f"gap_s={delta:.3f}\n")
            last_emit_mono = mono_s
            wall_iso = _wall_iso(wall_epoch)
            for uuid in wanted:
                handle.write(_sample_row_text(
                    uuid, rows_now[uuid], wall_iso) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
            samples += 1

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
                rows = _query_rows(exe, wanted, timeout)
                emit(rows)
                while next_tick <= time.monotonic():
                    next_tick += interval_s
        # Graceful stop: always write one final line (unique wall timestamp).
        rows = _query_rows(exe, wanted, timeout)
        emit(rows)
        handle.flush()
        os.fsync(handle.fileno())
        handle.close()
        handle = None
        os.replace(tmp_path, out_path)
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
        "interval_s": interval_s,
        "duration_s": round(time.time() - start_wall, 6),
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
    return p


def main(argv=None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    stop = threading.Event()

    def _handle(signum, _frame):
        stop.set()

    old_term = signal.signal(signal.SIGTERM, _handle)
    old_int = signal.signal(signal.SIGINT, _handle)
    try:
        summary = run_sidecar(
            uuids=args.uuids, targets=args.targets, out=args.out,
            interval=args.interval, duration=args.duration,
            until_file=args.until_file, nvidia_smi=args.nvidia_smi,
            stop_event=stop)
    except SidecarError as exc:
        print(f"power-sidecar: {exc}", file=sys.stderr)
        return 2
    finally:
        signal.signal(signal.SIGTERM, old_term)
        signal.signal(signal.SIGINT, old_int)
    print(f"power-sidecar: wrote {summary['out']} "
          f"({summary['samples']} samples, {len(summary['uuids'])} UUIDs, "
          f"gaps={summary['gaps']}, stop={summary['stop_reason']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

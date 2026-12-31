"""Immutable run storage: results/<run-id>/ + append-only index.jsonl.

Storage contract v2 (design ``betterbench-speichervertrag-ds.md``):

* Run-ID = Berlin timestamp (``YYYYMMDD-HHMMSS+HHMM``) + slug + 12-hex hash
  over the seed (time, model, endpoint, argv, comment, nonce).
* One immutable directory per run under ``$BETTERBENCH_HOME/results/<run-id>/``
  with ``report.json``, ``report.md``, ``provenance.json``,
  ``power-log-ref.json`` (the power log itself is copied to ``raw/``) and an
  optional ``report.html``.  An existing run directory is a hard error.
* All artifacts are created with :func:`atomic_create` (``link`` /
  ``renameat2(RENAME_NOREPLACE)`` create-new semantics, temp file in the
  target directory, fsync of file and directory).
* ``index.jsonl`` is append-only, guarded by a file lock across processes.
  Unfinished ``started`` entries and stale ``.tmp`` files are recovered as
  orphans on the next run instead of being silently deleted.
* Retention: nothing here ever deletes old runs, artifacts or index lines.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import secrets
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator
from zoneinfo import ZoneInfo

try:  # POSIX file lock for the append-only index
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX fallback (no lock)
    fcntl = None  # type: ignore[assignment]

from . import __version__
from .atomic_io import atomic_create, fsync_dir
from .client import MEASUREMENT_SCHEMA_VERSION
from .env import redact_command
from .machine import _local_gpus, server_block
from .power import read_power_log
from .runs import betterbench_home, slug

RESULTS_SUBDIR = "results"
INDEX_FILENAME = "index.jsonl"
INDEX_LOCK_FILENAME = "index.jsonl.lock"
ORPHAN_TMP_AGE_S = 60.0
COMMENT_MISSING_TEXT = "kein Kommentar angegeben"
BERLIN = ZoneInfo("Europe/Berlin")


# --------------------------------------------------------------------------- #
# Time, Run-ID and directory allocation
# --------------------------------------------------------------------------- #
def _now_dt() -> datetime:
    return datetime.now(timezone.utc)


def _as_berlin(now: datetime | None) -> datetime:
    dt = now if now is not None else _now_dt()
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(BERLIN)


def berlin_stamp(now: datetime | None = None) -> str:
    """Run-ID timestamp in Europe/Berlin, including the DST offset."""
    return _as_berlin(now).strftime("%Y%m%d-%H%M%S%z")


def berlin_iso(now: datetime | None = None) -> str:
    """ISO-8601 timestamp in Europe/Berlin with offset (e.g. +01:00)."""
    return _as_berlin(now).isoformat(timespec="seconds")


def results_root(root: str | Path | None = None) -> Path:
    return (Path(root) if root is not None
            else betterbench_home() / RESULTS_SUBDIR)


def make_run_id(model: str, name: str | None = None, *,
                endpoint: str = "", argv: list[str] | tuple[str, ...] | None = None,
                comment: str | None = None, now: datetime | None = None,
                nonce: str | None = None) -> str:
    """Build ``<berlin-stamp>-<slug>-<hash12>`` (hash includes the nonce)."""
    stamp = berlin_stamp(now)
    s = slug(name if name is not None else model)
    nonce = nonce if nonce is not None else secrets.token_hex(16)
    seed = {
        "stamp": stamp,
        "model": model,
        "endpoint": endpoint,
        "argv": list(argv or ()),
        "comment": comment,
        "nonce": nonce,
    }
    digest = hashlib.sha256(
        json.dumps(seed, sort_keys=True, separators=(",", ":"),
                   ensure_ascii=False).encode("utf-8")).hexdigest()[:12]
    return "-".join([stamp] + ([s] if s else []) + [digest])


def create_run_dir(run_id: str, root: str | Path | None = None) -> Path:
    """Create ``results/<run-id>/`` exclusively; an existing run is an error."""
    base = results_root(root)
    base.mkdir(parents=True, exist_ok=True)
    d = base / run_id
    os.mkdir(d)                     # exist_ok=False: existing run is an error
    fsync_dir(base)
    return d


def allocate_results_run(model: str, name: str | None = None, *,
                         endpoint: str = "", argv: list[str] | tuple[str, ...] | None = None,
                         comment: str | None = None, now: datetime | None = None,
                         nonce: str | None = None,
                         root: str | Path | None = None) -> tuple[Path, str]:
    """Allocate a fresh immutable run directory (Berlin+hash Run-ID)."""
    run_id = make_run_id(model, name, endpoint=endpoint, argv=argv,
                         comment=comment, now=now, nonce=nonce)
    return create_run_dir(run_id, root), run_id


# --------------------------------------------------------------------------- #
# Append-only index.jsonl with a cross-process file lock
# --------------------------------------------------------------------------- #
@contextlib.contextmanager
def _index_lock(root: Path) -> Iterator[None]:
    root.mkdir(parents=True, exist_ok=True)
    lock_path = root / INDEX_LOCK_FILENAME
    fd = os.open(lock_path, os.O_RDWR | os.O_CREAT, 0o600)
    try:
        if fcntl is not None:
            fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        if fcntl is not None:
            try:
                fcntl.flock(fd, fcntl.LOCK_UN)
            except OSError:
                pass
        os.close(fd)


def _read_index_unlocked(root: Path) -> tuple[list[dict], list[str]]:
    path = root / INDEX_FILENAME
    if not path.exists():
        return [], []
    raw = path.read_bytes()
    if not raw:
        return [], []
    warnings: list[str] = []
    parts = raw.split(b"\n")
    trailing_newline = raw.endswith(b"\n")
    if trailing_newline:
        parts = parts[:-1]
    events: list[dict] = []
    for idx, chunk in enumerate(parts, start=1):
        is_last = idx == len(parts)
        if is_last and not trailing_newline:
            warnings.append(
                f"index {path}: incomplete last line ({len(chunk)} bytes) ignored")
            continue
        if not chunk.strip():
            continue
        try:
            rec = json.loads(chunk.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as e:
            warnings.append(f"index {path}: invalid line {idx} ignored ({e})")
            continue
        if not isinstance(rec, dict):
            warnings.append(f"index {path}: line {idx} is not an object; ignored")
            continue
        events.append(rec)
    return events, warnings


def _append_index_unlocked(root: Path, record: dict) -> None:
    line = (json.dumps(record, ensure_ascii=False, sort_keys=True,
                       separators=(",", ":")) + "\n").encode("utf-8")
    path = root / INDEX_FILENAME
    fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
    try:
        view = memoryview(line)
        while view:
            written = os.write(fd, view)
            view = view[written:]
        os.fsync(fd)
    finally:
        os.close(fd)
    fsync_dir(root)


def append_index(record: dict, root: str | Path | None = None) -> None:
    """Append one JSON line to ``results/index.jsonl`` under a file lock."""
    base = results_root(root)
    with _index_lock(base):
        _append_index_unlocked(base, record)


def read_index(root: str | Path | None = None) -> tuple[list[dict], list[str]]:
    base = results_root(root)
    if not base.exists():
        return [], []
    with _index_lock(base):
        return _read_index_unlocked(base)


# --------------------------------------------------------------------------- #
# Orphan recovery (crash residue is marked, never silently deleted)
# --------------------------------------------------------------------------- #
def mark_orphan_temps(root: str | Path | None = None, *,
                      age_s: float = ORPHAN_TMP_AGE_S,
                      now: datetime | None = None) -> list[dict]:
    """Rename stale ``*.tmp`` residue to ``*.tmp.orphan`` and report it.

    Bytes are kept; nothing is removed.  Files newer than ``age_s`` are left
    alone because they may belong to a concurrent writer.
    """
    base = results_root(root)
    if not base.exists():
        return []
    now_ts = (now or _now_dt()).timestamp()
    marked: list[dict] = []
    for path in sorted(base.rglob("*.tmp")):
        try:
            st = path.stat()
        except OSError:
            continue
        if age_s is not None and (now_ts - st.st_mtime) < age_s:
            continue
        target = path.with_name(path.name + ".orphan")
        if target.exists():
            target = path.with_name(f"{path.name}.{secrets.token_hex(4)}.orphan")
        try:
            os.rename(path, target)
        except OSError:
            continue
        marked.append({"from": str(path.relative_to(base)),
                       "to": str(target.relative_to(base))})
    return marked


def recover_orphans(root: str | Path | None = None, *,
                    stale_after_s: float = 3600.0,
                    now: datetime | None = None) -> dict:
    """Recover crashed runs: mark partial/failed and rename stale temp files."""
    base = results_root(root)
    recovered: list[dict] = []
    orphan_files: list[dict] = []
    warnings: list[str] = []
    with _index_lock(base):
        events, warnings = _read_index_unlocked(base)
        terminal = {e.get("run_id") for e in events
                    if e.get("event") in ("finished", "recovered")}
        started = {}
        for ev in events:
            if (ev.get("event") == "started" and ev.get("run_id")
                    and ev.get("run_id") not in terminal):
                started[ev["run_id"]] = ev
        now_dt = now if now is not None else _now_dt()
        now_ts = now_dt.timestamp()
        for run_id, ev in started.items():
            when = ev.get("time")
            try:
                age = now_ts - datetime.fromisoformat(when).timestamp()
            except (TypeError, ValueError):
                age = float("inf")
            if age < stale_after_s:
                continue
            run_dir = base / run_id
            status = "failed"
            if run_dir.is_dir():
                if (run_dir / "report.json").exists() or (run_dir / "report.md").exists():
                    status = "partial"
                marker = run_dir / "recovery.json"
                if not marker.exists():
                    atomic_create(marker, json.dumps({
                        "run_id": run_id,
                        "status": status,
                        "reason": "orphan recovery: started index entry without finished",
                        "recovered_at": berlin_iso(now_dt),
                    }, indent=2))
            rec = {"run_id": run_id, "status": status,
                   "reason": "orphan recovery: started index entry without finished"}
            _append_index_unlocked(base, {
                "schema_version": MEASUREMENT_SCHEMA_VERSION,
                "event": "recovered",
                "time": berlin_iso(now_dt),
                **rec,
            })
            recovered.append(rec)
        orphan_files = mark_orphan_temps(base, age_s=stale_after_s, now=now_dt)
        for item in orphan_files:
            _append_index_unlocked(base, {
                "schema_version": MEASUREMENT_SCHEMA_VERSION,
                "event": "orphan-file",
                "time": berlin_iso(now_dt),
                **item,
            })
    return {"recovered": recovered, "orphan_files": orphan_files,
            "warnings": warnings}


# --------------------------------------------------------------------------- #
# Comment handling (verbatim primary, parsed keys as side fields)
# --------------------------------------------------------------------------- #
_COMMENT_KEY_RE = re.compile(
    r"(?:^|\s)(url|repo|branch|commit|patch):(\S+)")


def parse_comment_keys(comment: str | None) -> dict[str, str]:
    """Extract documented ``url:``/``repo:``/``branch:``/``commit:``/``patch:``
    prefix values as side fields.  The comment itself is never rewritten and
    unknown text is ignored (no validation gate)."""
    if not isinstance(comment, str) or not comment.strip():
        return {}
    keys: dict[str, str] = {}
    for m in _COMMENT_KEY_RE.finditer(comment):
        keys[m.group(1)] = m.group(2)
    return keys


def comment_missing(comment: str | None) -> bool:
    return comment is None or not str(comment).strip()


# --------------------------------------------------------------------------- #
# GPU snapshot (nvidia-smi util/clocks/power/temp/mem; null + reason if absent)
# --------------------------------------------------------------------------- #
_GPU_SNAPSHOT_QUERY = (
    "index,utilization.gpu,clocks.sm,power.draw,temperature.gpu,memory.used")


def _snap_num(text: str, *, integer: bool = False):
    t = text.strip()
    if not t or "N/A" in t or t.lower() in ("unknown", "none"):
        return None
    try:
        return int(float(t)) if integer else float(t)
    except ValueError:
        return None


def _normalise_gpu_indices(gpu_indices) -> list[int] | None:
    if gpu_indices is None:
        return None
    if isinstance(gpu_indices, int) and not isinstance(gpu_indices, bool):
        return [gpu_indices]
    out: list[int] = []
    for value in gpu_indices:
        if isinstance(value, bool):
            continue
        try:
            out.append(int(value))
        except (TypeError, ValueError):
            continue
    return sorted(set(out)) or None


def _client_snapshot_label(indices: list[int] | None) -> str:
    if indices:
        return "gepinnte Client-GPU(s): " + ",".join(str(i) for i in indices)
    return "alle GPUs des Clients, ungepinnt"


def capture_client_gpu_snapshot(now: datetime | None = None, *,
                                gpu_indices=None) -> dict:
    """One START/END client-local nvidia-smi snapshot; unavailable = null+reason.

    The snapshot is explicitly client-local and labelled: pinned to
    ``gpu_indices`` when the run config/CLI knows a pin, otherwise all client
    GPUs with the honest label ``alle GPUs des Clients, ungepinnt``.
    """
    indices = _normalise_gpu_indices(gpu_indices)
    label = _client_snapshot_label(indices)
    meta = {"scope": "client_local", "label": label,
            "pinned": bool(indices), "gpu_indices": indices}
    stamp = berlin_iso(now)
    cmd = ["nvidia-smi", f"--query-gpu={_GPU_SNAPSHOT_QUERY}",
           "--format=csv,noheader,nounits"]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=2.0)
    except (OSError, subprocess.SubprocessError) as e:
        return {**meta, "available": False, "source": "nvidia-smi",
                "captured_at": stamp,
                "reason": f"nvidia-smi unavailable: {e}", "gpus": None}
    if proc.returncode != 0:
        reason = (proc.stderr or proc.stdout or "").strip() or f"exit {proc.returncode}"
        return {**meta, "available": False, "source": "nvidia-smi",
                "captured_at": stamp,
                "reason": f"nvidia-smi failed: {reason}", "gpus": None}
    gpus = []
    for line in proc.stdout.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 6:
            continue
        idx = _snap_num(parts[0], integer=True)
        if indices is not None and idx not in indices:
            continue
        gpus.append({
            "index": idx,
            "utilization_gpu_pct": _snap_num(parts[1], integer=True),
            "clocks_sm_mhz": _snap_num(parts[2], integer=True),
            "power_draw_w": _snap_num(parts[3]),
            "temperature_c": _snap_num(parts[4], integer=True),
            "memory_used_mib": _snap_num(parts[5]),
        })
    if not gpus:
        reason = ("nvidia-smi returned no GPU rows" if indices is None else
                  f"pinned client GPU index(es) {indices} not present in "
                  "nvidia-smi output")
        return {**meta, "available": False, "source": "nvidia-smi",
                "captured_at": stamp, "reason": reason, "gpus": None}
    return {**meta, "available": True, "source": "nvidia-smi",
            "captured_at": stamp, "reason": None, "gpus": gpus}


def capture_gpu_snapshot(now: datetime | None = None, *,
                         gpu_indices=None) -> dict:
    """Backward-compatible alias: client-local snapshot with optional pin."""
    return capture_client_gpu_snapshot(now, gpu_indices=gpu_indices)


def server_gpu_snapshot() -> dict:
    """The benchmark client never SSHes to the server: honest null + reason."""
    return {"scope": "server", "start": None, "end": None, "available": False,
            "reason": "server_gpu_not_queried"}


def _endpoint_scope(endpoint: Any) -> str:
    """Classify an endpoint (or list) as local/remote for provenance."""
    from urllib.parse import urlparse
    import platform
    values = endpoint if isinstance(endpoint, (list, tuple)) else [endpoint]
    scopes = []
    for value in values:
        if not isinstance(value, str) or not value.strip():
            continue
        parsed = urlparse(value if "://" in value else "//" + value)
        host = (parsed.hostname or "").lower()
        if not host:
            scopes.append("unknown")
        elif (host in ("localhost", "::1") or host.startswith("127.")
              or host == platform.node().lower()):
            scopes.append("local")
        else:
            scopes.append("remote")
    if not scopes:
        return "unknown"
    if "remote" in scopes:
        return "remote"
    if all(s == "local" for s in scopes):
        return "local"
    return "unknown"


# --------------------------------------------------------------------------- #
# Provenance
# --------------------------------------------------------------------------- #
def resolve_hash(value: str | None, *, what: str, flag: str) -> tuple[str | None, str | None]:
    """Explicit hash or ``None`` + reason; never guessed."""
    if value is None:
        return None, (f"{what} not supplied ({flag}/--server-meta/--note); "
                      "never guessed")
    text = str(value).strip()
    if not text or text == "not supplied":
        return None, (f"{what} not supplied ({flag}/--server-meta/--note); "
                      "never guessed")
    return text, None


def collect_clock_binding(results: dict) -> dict:
    """Collect schema_version/clock_id/origin_ns from measurement records."""
    clock_ids: list[str] = []
    origin_ns = None
    versions: set = set()
    single = results.get("single_stream") or {}
    if isinstance(single, dict):
        for recs in single.values():
            for rec in recs or []:
                if not isinstance(rec, dict):
                    continue
                if rec.get("clock_id") and rec["clock_id"] not in clock_ids:
                    clock_ids.append(rec["clock_id"])
                if origin_ns is None and rec.get("origin_ns") is not None:
                    origin_ns = rec.get("origin_ns")
                if "schema_version" in rec:
                    versions.add(rec.get("schema_version"))
    clock_id = clock_ids[0] if len(clock_ids) == 1 else (
        clock_ids[0] if clock_ids else None)
    return {
        "schema_version": MEASUREMENT_SCHEMA_VERSION,
        "clock_id": clock_id,
        "clock_ids": clock_ids,
        "origin_ns": origin_ns,
        "record_schema_versions": sorted(
            [v for v in versions if isinstance(v, int)], key=int),
        "bound": clock_id is not None,
        "clock_id_reason": (
            None if clock_id is not None
            else "no measurement record carried a timeline clock_id"),
    }


def build_provenance(run_id: str, *, model: str, endpoint: Any,
                     argv: list[str] | tuple[str, ...] | None,
                     comment: str | None, binary_sha256: str | None = None,
                     pack_sha256: str | None = None,
                     baseline_ref: str | None = None,
                     server_meta: dict | None = None,
                     note: dict | None = None,
                     gpu_snapshot_start: dict | None = None,
                     gpu_snapshot_end: dict | None = None,
                     results: dict | None = None,
                     status: str = "complete", reason: str | None = None,
                     now: datetime | None = None) -> dict:
    """Assemble mandatory provenance fields (unknown values stay null+reason)."""
    server_meta = server_meta if isinstance(server_meta, dict) else {}
    note = note if isinstance(note, dict) else {}
    bin_val = (binary_sha256 or server_meta.get("binary_sha256")
               or note.get("binary_sha256"))
    pack_val = (pack_sha256 or server_meta.get("pack_sha256")
                or note.get("pack_sha256"))
    bin_val, bin_reason = resolve_hash(bin_val, what="binary_sha256",
                                       flag="--binary-sha256")
    pack_val, pack_reason = resolve_hash(pack_val, what="pack_sha256",
                                         flag="--pack-sha256")
    server_gpu = server_meta.get("gpus") or server_meta.get("gpu0")
    if server_gpu is None:
        server_gpu = note.get("gpu0") or note.get("server_gpu")
    binding = collect_clock_binding(results or {})
    flags = redact_command(list(argv)) if argv is not None else None
    telemetry_ref = None
    if isinstance(results, dict):
        tel = results.get("telemetry")
        if isinstance(tel, dict) and isinstance(tel.get("artifact"), dict):
            telemetry_ref = dict(tel["artifact"])
        elif isinstance(results.get("telemetry_artifact"), dict):
            telemetry_ref = dict(results["telemetry_artifact"])
    return {
        "schema_version": MEASUREMENT_SCHEMA_VERSION,
        "run_id": run_id,
        "created_at": berlin_iso(now),
        "timezone": "Europe/Berlin",
        "betterbench_version": __version__,
        "model": model,
        "endpoint": endpoint,
        "status": status,
        "reason": reason,
        "binary_sha256": bin_val,
        "binary_sha256_reason": bin_reason,
        "pack_sha256": pack_val,
        "pack_sha256_reason": pack_reason,
        "baseline_ref": baseline_ref,
        "flags": flags,
        "flags_note": "argv verbatim; secret values redacted by env.redact_command",
        "host": _host_name(),
        "host_info": {
            "os": _platform_string(),
            "python": _python_version(),
            "hardware_source": "client_local",
        },
        "gpu": {
            "client_local": _local_gpus(),
            "server": server_gpu,
            "server_reason": (None if server_gpu is not None
                              else "server GPU not supplied (--server-meta/--note)"),
        },
        "server": server_block(note, server_meta),
        "telemetry": telemetry_ref,
        "endpoint_scope": _endpoint_scope(endpoint),
        "client_gpu_snapshot": {
            "start": gpu_snapshot_start,
            "end": gpu_snapshot_end,
        },
        "server_gpu_snapshot": server_gpu_snapshot(),
        "comment": comment,
        "comment_keys": parse_comment_keys(comment),
        "comment_missing": comment_missing(comment),
        "comment_warning": (COMMENT_MISSING_TEXT
                            if comment_missing(comment) else None),
        "clock_id": binding["clock_id"],
        "origin_ns": binding["origin_ns"],
        "measurement_schema": binding,
        "measurement_ids": {
            "run_id": run_id,
            "epoch_id": binding["clock_id"],
            "clock_ids": binding["clock_ids"],
            "schema_version": MEASUREMENT_SCHEMA_VERSION,
        },
        "artifacts": {},
    }


def _host_name() -> str:
    import platform
    return platform.node()


def _platform_string() -> str:
    import platform
    return platform.platform()


def _python_version() -> str:
    import platform
    return platform.python_version()


def validate_provenance(prov: dict) -> list[str]:
    """Return contract issues for a provenance object (empty = valid)."""
    issues: list[str] = []
    if not isinstance(prov, dict):
        return ["provenance is not an object"]
    sv = prov.get("schema_version")
    if (not isinstance(sv, int) or isinstance(sv, bool)
            or sv != MEASUREMENT_SCHEMA_VERSION):
        issues.append(f"unsupported provenance schema_version {sv!r}; "
                      f"expected {MEASUREMENT_SCHEMA_VERSION}")
    for key in ("run_id", "created_at", "betterbench_version", "flags",
                "host", "comment", "comment_keys", "status"):
        if key not in prov:
            issues.append(f"missing provenance field: {key}")
    for key in ("binary_sha256", "pack_sha256"):
        if prov.get(key) is None and not prov.get(f"{key}_reason"):
            issues.append(f"{key} is null without a reason")
    schema = prov.get("measurement_schema")
    if not isinstance(schema, dict):
        issues.append("missing measurement_schema binding")
    else:
        if schema.get("schema_version") != sv:
            issues.append("measurement_schema.schema_version does not match")
        if schema.get("clock_id") != prov.get("clock_id"):
            issues.append("measurement_schema.clock_id does not match clock_id")
        if not schema.get("bound") and not schema.get("clock_id_reason"):
            issues.append("unbound clock_id without a reason")
    server = prov.get("server")
    if server is not None:
        if not isinstance(server, dict):
            issues.append("server must be an object")
        else:
            if not isinstance(server.get("values"), dict):
                issues.append("server.values must be an object")
            if server.get("placeholder") != "not supplied":
                issues.append("server.placeholder must be 'not supplied'")
            if not isinstance(server.get("missing_fields"), list):
                issues.append("server.missing_fields must be a list")
    if "client_gpu_snapshot" in prov or "server_gpu_snapshot" in prov:
        client = prov.get("client_gpu_snapshot") or {}
        for side in ("start", "end"):
            s = client.get(side)
            if s is None:
                issues.append(f"client_gpu_snapshot.{side} missing")
            elif not isinstance(s, dict):
                issues.append(f"client_gpu_snapshot.{side} is not an object")
            elif not s.get("available") and not s.get("reason"):
                issues.append(
                    f"client_gpu_snapshot.{side} unavailable without a reason")
            elif "label" not in s:
                issues.append(f"client_gpu_snapshot.{side} missing label")
        srv = prov.get("server_gpu_snapshot")
        if not isinstance(srv, dict):
            issues.append("server_gpu_snapshot missing")
        else:
            for side in ("start", "end"):
                if srv.get(side) is None and not srv.get("reason"):
                    issues.append("server_gpu_snapshot null without a reason")
    else:
        # Legacy v2 provenance written before the client/server split stays
        # readable: old gpu_snapshot was client-local and unlabelled.
        snap = prov.get("gpu_snapshot") or {}
        for side in ("start", "end"):
            s = snap.get(side)
            if s is None:
                issues.append(f"gpu_snapshot.{side} missing")
            elif not s.get("available") and not s.get("reason"):
                issues.append(f"gpu_snapshot.{side} unavailable without a reason")
    return issues


def gpu_snapshots_view(prov: dict) -> dict:
    """Normalised client/server snapshot view, including legacy v2 runs."""
    if not isinstance(prov, dict):
        return {"client_gpu_snapshot": None,
                "server_gpu_snapshot": server_gpu_snapshot(), "legacy": True}
    if "client_gpu_snapshot" in prov or "server_gpu_snapshot" in prov:
        return {
            "client_gpu_snapshot": prov.get("client_gpu_snapshot"),
            "server_gpu_snapshot": prov.get("server_gpu_snapshot"),
            "legacy": False,
        }
    old = prov.get("gpu_snapshot") or {}
    legacy_client = {
        "start": old.get("start"), "end": old.get("end"),
        "label": "legacy v2 gpu_snapshot (client-local, unlabelled)",
        "legacy": True,
    }
    return {"client_gpu_snapshot": legacy_client,
            "server_gpu_snapshot": server_gpu_snapshot(), "legacy": True}


# --------------------------------------------------------------------------- #
# Artifact writing: immutable run bundle + power-log copy
# --------------------------------------------------------------------------- #
def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _power_log_ref(run_dir: Path, source: str | Path | None) -> dict:
    if not source:
        return {"status": "unavailable",
                "reason": "no power log supplied (--power-log or --note power_log=/path)",
                "copy": None, "source": None, "sha256": None, "bytes": None}
    src = Path(source)
    # Fail closed: a supplied power log that cannot be read aborts the write
    # instead of silently claiming "unavailable".
    data = read_power_log(src)
    rel = Path("raw") / src.name
    target = run_dir / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    atomic_create(target, data)
    return {"status": "copied", "source": str(src), "copy": str(rel),
            "sha256": sha256_bytes(data), "bytes": len(data), "reason": None}


def _atomic_write_bytes(path: str | Path, data: bytes) -> None:
    """Atomic byte write for --out sidecars (temp file + os.replace)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(
        f".{path.name}.{os.getpid()}.{secrets.token_hex(8)}.tmp")
    try:
        with open(tmp, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def write_power_log_sidecar(out_path: str | Path, source: str | Path) -> dict:
    """Fail-closed power-log copy beside an explicit ``--out`` file.

    Writes ``raw/<name>`` and ``power-log-ref.json`` into the output's parent
    directory (same layout as the immutable run-dir) and returns the ref.
    """
    data = read_power_log(source)
    src = Path(source)
    base = Path(out_path).parent
    rel = Path("raw") / src.name
    _atomic_write_bytes(base / rel, data)
    ref = {"status": "copied", "source": str(src), "copy": str(rel),
           "sha256": sha256_bytes(data), "bytes": len(data), "reason": None}
    _atomic_write_bytes(base / "power-log-ref.json",
                        json.dumps(ref, indent=2).encode("utf-8"))
    return ref


def write_run_bundle(run_dir: str | Path, *, report: dict, markdown: str,
                     provenance: dict, html_text: str | None = None,
                     power_log_source: str | Path | None = None,
                     power_log_ref: dict | None = None) -> dict:
    """Write the immutable run-dir artifacts (create-new, never overwrite).

    Order: report.json, report.md, optional report.html, power-log copy +
    power-log-ref.json, then provenance.json with artifact digests.  Every
    file is created via create-new atomics; an existing file fails loudly.
    """
    run_dir = Path(run_dir)
    artifacts: dict[str, dict] = {}
    # Fail closed before writing any artifact: a supplied power log that
    # cannot be read must not leave a partial run bundle behind.
    if power_log_ref is None and power_log_source:
        read_power_log(power_log_source)

    def _put(name: str, text: str | bytes) -> None:
        target = run_dir / name
        payload = text.encode("utf-8") if isinstance(text, str) else text
        atomic_create(target, payload)
        artifacts[name] = {"sha256": sha256_bytes(payload),
                           "bytes": len(payload)}

    _put("report.json", json.dumps(report, indent=2))
    _put("report.md", markdown)
    if html_text is not None:
        _put("report.html", html_text)
    ref = power_log_ref if power_log_ref is not None else _power_log_ref(
        run_dir, power_log_source)
    _put("power-log-ref.json", json.dumps(ref, indent=2))
    if ref.get("copy"):
        copy_path = run_dir / ref["copy"]
        artifacts[ref["copy"]] = {"sha256": ref["sha256"],
                                  "bytes": ref["bytes"]}
    prov = dict(provenance)
    prov["artifacts"] = artifacts
    _put("provenance.json", json.dumps(prov, indent=2))
    return prov


def index_started(root: str | Path, *, run_id: str, model: str,
                  binary_sha256: str | None, pack_sha256: str | None,
                  comment: str | None, now: datetime | None = None,
                  **extra) -> None:
    rec = {
        "schema_version": MEASUREMENT_SCHEMA_VERSION,
        "event": "started",
        "run_id": run_id,
        "time": berlin_iso(now),
        "model": model,
        "binary_sha256": binary_sha256,
        "pack_sha256": pack_sha256,
        "status": "started",
        "comment": comment,
        "comment_keys": parse_comment_keys(comment),
        "report_dir": run_id,
        **extra,
    }
    append_index(rec, root=root)


def index_finished(root: str | Path, *, run_id: str, status: str,
                   reason: str | None = None, now: datetime | None = None,
                   **extra) -> None:
    rec = {
        "schema_version": MEASUREMENT_SCHEMA_VERSION,
        "event": "finished",
        "run_id": run_id,
        "time": berlin_iso(now),
        "status": status,
        "reason": reason,
        **extra,
    }
    append_index(rec, root=root)


def apply_report_metadata(report: dict, *, run_id: str | None,
                          comment: str | None,
                          baseline_ref: str | None = None) -> dict:
    """Attach contract metadata to the envelope so the report header shows it."""
    report["run_id"] = run_id
    report["schema_version"] = MEASUREMENT_SCHEMA_VERSION
    report["comment"] = comment
    report["comment_keys"] = parse_comment_keys(comment)
    report["baseline_ref"] = baseline_ref
    if comment_missing(comment):
        report["comment_warning"] = COMMENT_MISSING_TEXT
    return report

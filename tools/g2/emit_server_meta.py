#!/usr/bin/env python3
"""G2 M0 sidecar metadata emitter (standalone, stdlib only).

Runs as blocking ``ExecStartPost`` of ``basalt-qwen4-bench.service``.  It reads
the fresh serve log, waits for ``/health`` + ``/v1/models`` + the
``[server] loaded ... <load_s>s`` line, captures the cold-start warm snapshot,
and writes one ``server-adapter/1`` document with the dual-emit flat mirrors
consumed by BetterBench hardening/validator:

  load_s, warm_verified=false, arc_state="cold", engine_instance_id

It also records the serve-log first-line/loaded-line timestamps, the 7+6
timing-key contract that the client's ``cold_first.timings`` must carry, and
the engine placement parsed from the load line.  It never starts/stops a
serve and never invents a missing value (null + ``missing[]`` instead).

The module is intentionally dependency-free so the window deploy can copy
this single file to ``/srv/llm-tools/betterbench-benchserve/emit_server_meta.py``.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

SCHEMA_ID = "server-adapter/1"
REQUIRED_TIMING_KEYS = (
    "cache_n", "prompt_n", "prompt_ms", "prompt_per_second",
    "predicted_n", "predicted_ms", "predicted_per_second",
)
OPTIONAL_TIMING_KEYS = (
    "decode_windows", "decode_window_tokens", "draft_n", "draft_n_accepted",
    "read_ms", "read_per_second",
)
LOAD_RE = re.compile(r"\[server\]\s+loaded\s+\S+\s+([0-9]+(?:\.[0-9]+)?)s\b")
ISO_PREFIX_RE = re.compile(
    r"^(\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:?\d{2})?)")
PLACEMENT_FILE_RE = re.compile(r"\[server\]\s+loaded\s+([0-9.]+)GiB\s+[0-9.]+s")
PLACEMENT_GPU_RE = re.compile(r"cuda\d+=([0-9.]+)GiB")
PLACEMENT_RAM_RE = re.compile(r"\bram=([0-9.]+)GiB")


def _now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat()


def _norm_ts(value: str | None) -> str | None:
    if not value:
        return None
    text = value.strip()
    m = ISO_PREFIX_RE.match(text)
    if not m:
        return None
    raw = m.group(1).replace(" ", "T")
    if raw.endswith("Z"):
        raw = raw[:-1] + "+00:00"
    if re.search(r"[+-]\d{2}$", raw):
        raw += ":00"
    try:
        parsed = dt.datetime.fromisoformat(raw)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        return None
    return parsed.isoformat()


def _leading_ts(line: str | None) -> str | None:
    if not line:
        return None
    return _norm_ts(line)


def _read_json(path: Path) -> Any:
    with path.open(encoding="utf-8") as fh:
        return json.load(fh)


def _http_json(url: str, timeout: float = 5.0) -> Any:
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _health_ok(health: Any, alias: str) -> bool:
    if not isinstance(health, dict):
        return False
    model = health.get("model")
    return (health.get("loaded") is True
            and health.get("loading") is False
            and (model is None or model == alias))


def _models_ok(models: Any, alias: str) -> bool:
    if not isinstance(models, dict):
        return False
    for item in models.get("data") or []:
        if not isinstance(item, dict) or item.get("id") != alias:
            continue
        status = item.get("status")
        value = status.get("value") if isinstance(status, dict) else status
        if value == "loaded":
            return True
    return False


def parse_serve_log(text: str, *, log_mtime: str | None = None) -> dict[str, Any]:
    """Parse the fresh serve log fixture into metadata (no fake values)."""
    raw_lines = text.splitlines()
    nonempty = [(idx, line) for idx, line in enumerate(raw_lines) if line.strip()]
    if not nonempty:
        raise ValueError("serve log is empty")
    first_idx, first_line = nonempty[0]
    matches: list[tuple[int, str, float]] = []
    for idx, line in nonempty:
        m = LOAD_RE.search(line)
        if m:
            matches.append((idx, line, float(m.group(1))))
    if not matches:
        raise ValueError("serve log has no '[server] loaded ... <load_s>s' line")
    loaded_idx, loaded_line, load_s = matches[-1]
    if load_s <= 0:
        raise ValueError(f"loaded line has non-positive load_s={load_s!r}")
    placement = None
    file_m = PLACEMENT_FILE_RE.search(loaded_line)
    gpu_m = PLACEMENT_GPU_RE.search(loaded_line)
    ram_m = PLACEMENT_RAM_RE.search(loaded_line)
    if file_m and (gpu_m or ram_m):
        placement = {
            "gpu0_gib": float(gpu_m.group(1)) if gpu_m else None,
            "ram_gib": float(ram_m.group(1)) if ram_m else None,
            "file_gib": float(file_m.group(1)),
            "source": "serve-log-loaded-line",
        }
        # Adapter requires all three placement keys with a number; drop the
        # placement object if one is truly absent instead of inventing zero.
        if placement["gpu0_gib"] is None or placement["ram_gib"] is None:
            placement = None
    first_ts = _leading_ts(first_line)
    loaded_ts = _leading_ts(loaded_line)
    return {
        "load_s": load_s,
        "load_s_source": "serve_log_loaded_line",
        "loaded_idx": loaded_idx,
        "loaded_line": loaded_line.strip(),
        "first_idx": first_idx,
        "first_line": first_line.strip(),
        "first_line_ts": first_ts,
        "first_line_ts_source": "line" if first_ts is not None else "unavailable",
        "loaded_ts": loaded_ts,
        "log_mtime": log_mtime,
        "placement": placement,
    }


def _parse_unit_start(raw: str | None) -> str | None:
    if not raw:
        return None
    text = raw.strip()
    if text.isdigit():
        try:
            return dt.datetime.fromtimestamp(int(text), dt.timezone.utc).replace(
                microsecond=0).isoformat()
        except (ValueError, OSError, OverflowError):
            return None
    for fmt in ("%a %Y-%m-%d %H:%M:%S %Z", "%a %Y-%m-%d %H:%M:%S %z"):
        try:
            parsed = dt.datetime.strptime(text, fmt)
            if parsed.tzinfo is None:
                parsed = parsed.replace(tzinfo=dt.timezone.utc)
            return parsed.astimezone(dt.timezone.utc).replace(
                microsecond=0).isoformat()
        except ValueError:
            continue
    return _norm_ts(text)


def _proc_stat_fields(pid: int) -> tuple[int, int] | None:
    try:
        raw = Path(f"/proc/{pid}/stat").read_text()
    except OSError:
        return None
    # comm may contain spaces and parentheses; split after the last ')'.
    rest = raw[raw.rfind(")") + 2:].split()
    if len(rest) < 20:
        return None
    try:
        return int(rest[1]), int(rest[19])  # ppid, starttime
    except ValueError:
        return None


def find_engine_process(main_pid: int) -> tuple[int | None, int | None]:
    """Find a child basalt --serve process; returns (pid, starttime)."""
    children_file = Path(f"/proc/{main_pid}/task/{main_pid}/children")
    try:
        children = [int(x) for x in children_file.read_text().split()]
    except OSError:
        children = []
    for pid in children:
        try:
            cmd = Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode(
                "utf-8", "replace")
        except OSError:
            continue
        if "basalt" in cmd and "--serve" in cmd:
            fields = _proc_stat_fields(pid)
            return pid, fields[1] if fields else None
    # Fallback: scan direct children even if the cmdline read raced.
    for pid in children:
        fields = _proc_stat_fields(pid)
        if fields and fields[0] == main_pid:
            return pid, fields[1]
    return None, None


def _nvidia_smi(argv: list[str]) -> str:
    proc = subprocess.run(["nvidia-smi", *argv], capture_output=True,
                          text=True, timeout=10)
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.strip() or "nvidia-smi failed")
    return proc.stdout


def _gpu_from_system(index: int, missing: list[str]) -> dict[str, Any]:
    csv = _nvidia_smi([
        f"--id={index}",
        "--query-gpu=index,name,uuid,memory.total,driver_version,pci.bus_id",
        "--format=csv,noheader,nounits",
    ]).splitlines()[0]
    parts = [p.strip() for p in csv.split(",")]
    if len(parts) < 6:
        raise RuntimeError(f"unexpected nvidia-smi output: {csv!r}")
    idx, name, uuid, mem_mib, driver, bus = parts[:6]
    bdf = bus[-12:] if len(bus) >= 12 else bus
    bdf = bdf.lower()
    if not re.fullmatch(r"[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]", bdf):
        bdf = None
    vram_gib = round(float(mem_mib) / 1024.0, 3)
    gpu: dict[str, Any] = {
        "index": int(idx), "name": name or None, "uuid": uuid or None,
        "bdf_guest": bdf, "bdf_host": bdf,
        "vram_gib": vram_gib, "driver": driver or None,
        "cuda": None, "power_limit_w": None,
        "pcie": None, "sampler": None,
    }
    for key in ("name", "uuid", "bdf_guest", "bdf_host", "driver", "cuda"):
        if gpu[key] is None:
            missing.append(key)
    missing += ["power_limit_w", "pcie", "sampler"]
    return gpu


def _read_arc_gib() -> float | None:
    try:
        text = Path("/proc/spl/kstat/zfs/arcstats").read_text()
    except OSError:
        return None
    m = re.search(r"^size\s+\d+\s+(\d+)\s*$", text, re.MULTILINE)
    return round(int(m.group(1)) / 2**30, 3) if m else None


def _read_pagecache_gib() -> float | None:
    try:
        text = Path("/proc/meminfo").read_text()
    except OSError:
        return None
    m = re.search(r"^Cached:\s+(\d+)\s+kB", text, re.MULTILINE)
    return round(int(m.group(1)) / 1024 / 1024, 3) if m else None


def _build_document(*, fixture: dict | None, args: argparse.Namespace,
                    log_text: str, log_path: str | None, log_mtime: str | None,
                    health: Any, models: Any, captured_at: str) -> dict[str, Any]:
    fx = fixture or {}
    alias = args.alias or fx.get("alias") or "qwen4-bench"
    unit = fx.get("unit") or args.unit
    main_pid = fx.get("main_pid", fx.get("main_pid"))
    engine_pid = fx.get("engine_pid")
    engine_start = fx.get("engine_starttime")
    if engine_pid is None and main_pid:
        engine_pid, engine_start = find_engine_process(int(main_pid))
        source = "engine_child_pid"
        if engine_pid is None:
            engine_pid, engine_start = int(main_pid), None
            source = "main_pid_fallback"
    else:
        source = "fixture_engine_pid"
    if engine_pid is None:
        raise RuntimeError("no engine PID (fixture engine_pid or systemd MainPID missing)")
    if engine_start is None and main_pid:
        fields = _proc_stat_fields(int(engine_pid))
        engine_start = fields[1] if fields else None
    if engine_start is None:
        raise RuntimeError("engine starttime unavailable; cannot build engine_instance_id")
    inst = f"pid:{int(engine_pid)}@{engine_start}"
    parsed = parse_serve_log(log_text, log_mtime=log_mtime)
    if not _health_ok(health, alias):
        raise RuntimeError(f"health not loaded/ready for alias {alias!r}: {health!r}")
    if not _models_ok(models, alias):
        raise RuntimeError(f"/v1/models does not list loaded alias {alias!r}: {models!r}")

    cell = fx.get("cell") or {
        "id": args.cell_id or "g2-m0-bench",
        "arm": args.arm or "G2-M0",
        "tool": "betterbench",
    }
    host = fx.get("host") or {
        "name": args.host_name or socket.gethostname(),
        "bdf_host": None,
    }
    guest = fx.get("guest") or {
        "os": "Linux" if sys.platform.startswith("linux") else None,
        "kernel": args.kernel or None,
        "cpu": args.cpu or None,
        "ram_gib": args.ram_gib,
    }
    gpus = fx.get("gpus")
    missing: list[str] = []
    if gpus is None:
        gpus = [_gpu_from_system(args.gpu_index, missing)]
    # Keep a supplied fixture's explicit missing[] entries.
    missing = list(fx.get("missing") or []) + missing
    if host.get("bdf_host") is None:
        missing.append("host.bdf_host")
    for key in ("name",):
        if host.get(key) is None:
            missing.append(f"host.{key}")
    for key in ("os", "kernel", "cpu", "ram_gib"):
        if guest.get(key) is None:
            missing.append(f"guest.{key}")
    for i, gpu in enumerate(gpus):
        for key in ("name", "uuid", "bdf_guest", "bdf_host", "vram_gib",
                    "driver", "cuda", "power_limit_w"):
            if gpu.get(key) is None:
                missing.append(key)
        if gpu.get("pcie") is None:
            missing.append(f"gpus[{i}].pcie")
        if gpu.get("sampler") is None:
            missing.append(f"gpus[{i}].sampler")

    arc_pre = fx.get("arc_gib_pre", args.arc_gib_pre)
    if arc_pre is None:
        arc_pre = _read_arc_gib()
    page_pre = fx.get("pagecache_gib_pre", args.pagecache_gib_pre)
    if page_pre is None:
        page_pre = _read_pagecache_gib()
    warm_arc: dict[str, Any] = {"pre": arc_pre, "post_warmup": None}
    warm_page: dict[str, Any] = {"pre": page_pre, "post_warmup": None}
    if arc_pre is None:
        missing.append("warm.arc_gib.pre")
    if page_pre is None:
        missing.append("warm.pagecache_gib.pre")
    missing += ["warm.arc_gib.post_warmup", "warm.pagecache_gib.post_warmup"]
    warm_pred = (
        "cold_at_start: warmup=0; warm.verified=false means server reports cold; "
        f"arc_pre={arc_pre if arc_pre is not None else 'unavailable'}GiB "
        f"pagecache_pre={page_pre if page_pre is not None else 'unavailable'}GiB")

    engine_cfg = fx.get("engine") or {}
    engine = {
        "binary_path": fx.get("binary_path") or args.binary_path,
        "binary_sha256": fx.get("binary_sha256") or args.binary_sha256,
        "binary_version": fx.get("binary_version") or args.binary_version,
        "build_commit": fx.get("build_commit") or args.build_commit,
        "pack_path": fx.get("pack_path") or args.pack_path,
        "pack_sha256": fx.get("pack_sha256") or args.pack_sha256,
        "quant": fx.get("quant") or args.quant,
        "kv": fx.get("kv") or args.kv,
        "load_s": parsed["load_s"],
        "placement": fx.get("placement", parsed["placement"]),
    }
    if fx.get("engine_args") or args.engine_args is not None:
        engine["engine_args"] = fx.get("engine_args") or args.engine_args
    for key in ("binary_path", "binary_sha256", "binary_version", "build_commit",
                "pack_path", "pack_sha256", "quant", "kv", "placement"):
        if engine.get(key) is None:
            missing.append(f"engine.{key}")
    # Respect fixture's explicit engine overrides for load_s? load_s always
    # comes from the serve log line; never trust a supplied number without it.

    doc: dict[str, Any] = {
        "schema": SCHEMA_ID,
        "captured_at": captured_at,
        "cell": cell,
        "host": host,
        "guest": guest,
        "gpus": gpus,
        "warm": {
            "verified": False,
            "arc_gib": warm_arc,
            "pagecache_gib": warm_page,
            "predicate": warm_pred,
        },
        "engine": engine,
        "missing": sorted(set(missing)),
        # Dual-emit flat mirrors for BetterBench hardening (_server_value):
        "load_s": parsed["load_s"],
        "load_s_source": parsed["load_s_source"],
        "warm_verified": False,
        "arc_state": "cold",
        "engine_instance_id": inst,
        "engine_instance_id_source": source,
        "unit": unit,
        "unit_start_ts": fx.get("unit_start_ts") or args.unit_start_ts,
        "main_pid": int(main_pid) if main_pid is not None else None,
        "engine_pid": int(engine_pid),
        "engine_starttime": engine_start,
        "log_path": log_path or fx.get("log_path"),
        "log_mtime": log_mtime or fx.get("log_mtime"),
        "log_first_line": parsed["first_line"],
        "log_first_line_ts": parsed["first_line_ts"],
        "log_first_line_ts_source": parsed["first_line_ts_source"],
        "log_loaded_line": parsed["loaded_line"],
        "log_loaded_ts": parsed["loaded_ts"],
        "log_loaded_line_index": parsed["loaded_idx"],
        "timings_contract": {
            "schema_version": 4,
            "required": list(REQUIRED_TIMING_KEYS),
            "optional": list(OPTIONAL_TIMING_KEYS),
            "all_allowed": list(REQUIRED_TIMING_KEYS) + list(OPTIONAL_TIMING_KEYS),
            "note": ("per-request 7+6 timings come from the serve SSE DONE "
                     "block; the sidecar documents the contract and never "
                     "fabricates cache_n/prompt_n values"),
        },
    }
    return doc


def _fixture_mode(path: Path, args: argparse.Namespace) -> dict[str, Any]:
    fixture = _read_json(path)
    if not isinstance(fixture, dict):
        raise ValueError("fixture root must be a JSON object")
    if "log_text" in fixture:
        log_text = fixture["log_text"]
        log_path = fixture.get("log_path")
    elif fixture.get("log_file"):
        log_path = Path(fixture["log_file"])
        if not log_path.is_absolute():
            log_path = path.parent / log_path
        log_text = log_path.read_text(encoding="utf-8")
        log_path = str(log_path)
    elif args.log:
        log_path = Path(args.log)
        log_text = log_path.read_text(encoding="utf-8")
        log_path = str(log_path)
    else:
        raise ValueError("fixture needs log_text or log_file (or pass --log)")
    log_mtime = fixture.get("log_mtime")
    if log_mtime is None and log_path:
        try:
            log_mtime = dt.datetime.fromtimestamp(
                Path(log_path).stat().st_mtime, dt.timezone.utc).replace(
                    microsecond=0).isoformat()
        except OSError:
            log_mtime = None
    captured_at = fixture.get("captured_at") or args.captured_at or _now_iso()
    health = fixture.get("health")
    models = fixture.get("models")
    if health is None or models is None:
        raise ValueError("fixture needs health and models objects")
    return _build_document(
        fixture=fixture, args=args, log_text=log_text, log_path=log_path,
        log_mtime=log_mtime, health=health, models=models,
        captured_at=captured_at)


def _live_mode(args: argparse.Namespace) -> dict[str, Any]:
    if not args.log:
        raise ValueError("--log is required outside fixture mode")
    log_path = Path(args.log)
    deadline = time.time() + max(0, args.max_wait)
    last_error = "not checked yet"
    while True:
        try:
            main_pid = subprocess.run(
                ["systemctl", "show", args.unit, "-p", "MainPID", "--value"],
                capture_output=True, text=True, timeout=10).stdout.strip()
            unit_start_raw = subprocess.run(
                ["systemctl", "show", args.unit, "-p",
                 "ActiveEnterTimestamp", "--value"],
                capture_output=True, text=True, timeout=10).stdout.strip()
            log_text = log_path.read_text(encoding="utf-8")
            parsed = parse_serve_log(log_text)
            base = args.endpoint.rstrip("/")
            health = _http_json(base + "/health")
            models = _http_json(base + "/v1/models")
            if not _health_ok(health, args.alias):
                raise RuntimeError(f"health not loaded: {health!r}")
            if not _models_ok(models, args.alias):
                raise RuntimeError(f"/v1/models alias not loaded: {models!r}")
            if main_pid.isdigit() and int(main_pid) > 0:
                args._main_pid = int(main_pid)
            log_mtime = dt.datetime.fromtimestamp(
                log_path.stat().st_mtime, dt.timezone.utc).replace(
                    microsecond=0).isoformat()
            fixture = {
                "unit": args.unit,
                "main_pid": getattr(args, "_main_pid", None),
                "unit_start_ts": _parse_unit_start(unit_start_raw),
                "log_mtime": log_mtime,
                "alias": args.alias,
            }
            return _build_document(
                fixture=fixture, args=args, log_text=log_text,
                log_path=str(log_path), log_mtime=log_mtime,
                health=health, models=models,
                captured_at=args.captured_at or _now_iso())
        except Exception as exc:  # noqa: BLE001 - report the last wait error
            last_error = str(exc)
            if time.time() >= deadline:
                raise TimeoutError(
                    f"server meta not ready within {args.max_wait}s: {last_error}")
            time.sleep(max(0.2, args.poll_interval))


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Emit G2 M0 server-adapter/1 metadata from a fresh serve log.")
    p.add_argument("--from-fixture", default=None,
                   help="offline JSON fixture (log_text/log_file + health/models + facts)")
    p.add_argument("--unit", default="basalt-qwen4-bench.service")
    p.add_argument("--log", default=None)
    p.add_argument("--endpoint", default="http://192.168.250.100:8082")
    p.add_argument("--alias", default="qwen4-bench")
    p.add_argument("--out", required=True)
    p.add_argument("--max-wait", type=float, default=900.0)
    p.add_argument("--poll-interval", type=float, default=2.0)
    p.add_argument("--captured-at", default=None)
    p.add_argument("--unit-start-ts", default=None)
    p.add_argument("--binary-path", default=None)
    p.add_argument("--binary-sha256", default=None)
    p.add_argument("--binary-version", default=None)
    p.add_argument("--build-commit", default=None)
    p.add_argument("--pack-path", default=None)
    p.add_argument("--pack-sha256", default=None)
    p.add_argument("--quant", default=None)
    p.add_argument("--kv", default=None)
    p.add_argument("--engine-args", default=None)
    p.add_argument("--gpu-index", type=int, default=1)
    p.add_argument("--cell-id", default=None)
    p.add_argument("--arm", default=None)
    p.add_argument("--host-name", default=None)
    p.add_argument("--kernel", default=None)
    p.add_argument("--cpu", default=None)
    p.add_argument("--ram-gib", type=float, default=None)
    p.add_argument("--arc-gib-pre", type=float, default=None)
    p.add_argument("--pagecache-gib-pre", type=float, default=None)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.from_fixture:
            doc = _fixture_mode(Path(args.from_fixture), args)
        else:
            doc = _live_mode(args)
        _atomic_write(Path(args.out),
                      json.dumps(doc, indent=2, ensure_ascii=False) + "\n")
    except Exception as exc:  # noqa: BLE001 - ExitStartPost must fail loudly
        print(f"emit_server_meta: ERROR: {exc}", file=sys.stderr)
        return 1
    print(f"emit_server_meta: wrote {args.out} "
          f"instance={doc['engine_instance_id']} load_s={doc['load_s']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Guest server-meta generator (B2, Task #124 + Owner Nachtrag 8).

Collects server-side facts on the guest (or from an offline fixture) and
writes a flat JSON object accepted by ``betterbench run --server-meta``:

  * per GPU: UUID, PCI BDF, power limit/draw (nvidia-smi), VRAM used/total,
    SM/mem clocks, utilization, temperature, driver;
  * CPU model + load average, RAM total/available, guest kernel/host;
  * engine binary path/SHA-256/version/build commit, pack path/size/SHA
    (optional)/quant, storage filesystem/medium of the pack path;
  * engine flags and the concurrency config gate fields (max_running,
    max_queue, slots_per_gpu, kv_cache_caps, spec_flags, cuda_graphs,
    gpu_mode, kv, ple_io, row_cache).  Flags are only extracted when present
    in the supplied engine args; no engine flag or default is invented.

Fields that cannot be derived honestly from guest metadata (SSD read GB/s,
per-tier hit % + GB, CUDA graph flags when the engine args do not expose
them) stay null and are listed in ``missing`` / ``not_derivable``.

Optional ``--meta-tsv PATH`` writes a ``key<TAB>value`` cell meta file.  Cell
context (tag, warm_cold, command, corpus, runs_jsonl, raw_manifest_sha256,
decode512_definition, optional peer lines) comes from ``cell_meta`` in the
fixture or from CLI flags; it is never invented here.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import platform
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

META_SCHEMA = "guest-server-meta/1"
GPU_QUERY = (
    "index,name,uuid,pci.bus_id,driver_version,power.limit,power.draw,"
    "memory.used,memory.total,clocks.sm,clocks.mem,utilization.gpu,"
    "temperature.gpu")

# Flat canonical fields mirrored into BetterBench machine.SERVER_FIELDS.
FLAT_FIELDS = (
    "host", "guest_vm", "guest_kernel", "gpu0", "gpu1", "driver_cuda",
    "power_limit", "binary_sha256", "pack_sha256", "basalt_bench",
    "timestamp", "gpu_inventory", "gpu_uuid", "gpu_bdf",
    "gpu_power_limit_w", "gpu_power_draw_w", "gpu_vram_used_mib",
    "gpu_vram_total_mib", "gpu_sm_clock_mhz", "cpu_model", "cpu_load",
    "ram_total_gib", "ram_available_gib", "binary_path",
    "binary_version", "build_commit", "pack_path", "pack_size_bytes",
    "quant", "engine_flags", "filesystem", "storage_medium",
    "max_running", "max_queue", "slots_per_gpu", "kv_cache_caps",
    "spec_flags", "cuda_graphs", "gpu_mode", "gpu_devices", "kv",
    "ple_io", "row_cache",
    "ssd_read_gbps", "tier_hits",
)
TSV_REQUIRED = (
    "timestamp", "tag", "warm_cold", "cpu_model", "guest_kernel",
    "gpu_inventory", "driver_cuda", "sm_clock_mhz",
    "power_limit_w_nvidia_smi", "power_draw_w", "binary_path",
    "binary_sha256", "binary_version", "build_commit", "pack_path",
    "pack_sha256", "command", "decode512_definition", "corpus",
    "runs_jsonl", "raw_manifest_sha256",
)
DEFAULT_DECODE512 = (
    "completion_tokens/(timings.predicted_ms/1000), ohne Prompt-Zeit; "
    "prompt_ms/TTFT separat")
FLAG_VALUE_KEYS = (
    "max-running", "max-queue", "max-context", "kv", "kv-pool",
    "kv-resident", "ple-io", "spec", "gpu-mode", "gpu",
    "prompt-cache", "prompt-cache-root", "conversation-cache-mib",
    "conversation-cache-disk-mib", "vram-reserve-mib", "row-cache",
    "row-cache-mib", "row-cache-size",
)


def _now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat()


def _num(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip()
    if not text or "N/A" in text.upper() or text.lower() in ("unknown", "none"):
        return None
    try:
        return float(text)
    except ValueError:
        return None


def _run(cmd: list[str], timeout: float = 5.0) -> str | None:
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True,
                              timeout=timeout)
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    return proc.stdout


def _hash_file(path: Path) -> str | None:
    digest = hashlib.sha256()
    try:
        with path.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1024 * 1024), b""):
                digest.update(chunk)
    except OSError:
        return None
    return digest.hexdigest()


def _parse_gpu_csv(text: str) -> list[dict]:
    gpus: list[dict] = []
    for line in text.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 13:
            continue
        try:
            index = int(parts[0])
        except ValueError:
            index = len(gpus)
        bdf = parts[3].lower()
        gpus.append({
            "index": index,
            "name": parts[1] or None,
            "uuid": parts[2] or None,
            "bdf": bdf or None,
            "driver_version": parts[4] or None,
            "power_limit_w": _num(parts[5]),
            "power_draw_w": _num(parts[6]),
            "vram_used_mib": _num(parts[7]),
            "vram_total_mib": _num(parts[8]),
            "sm_clock_mhz": _num(parts[9]),
            "mem_clock_mhz": _num(parts[10]),
            "utilization_gpu_pct": _num(parts[11]),
            "temperature_c": _num(parts[12]),
        })
    return gpus


def _probe_gpus() -> list[dict]:
    out = _run(["nvidia-smi", f"--query-gpu={GPU_QUERY}",
                "--format=csv,noheader,nounits"], timeout=8.0)
    return _parse_gpu_csv(out or "")


def _probe_cuda() -> str | None:
    out = _run(["nvidia-smi"], timeout=8.0) or ""
    m = re.search(r"CUDA Version:\s*([0-9.]+)", out)
    return m.group(1) if m else None


def _probe_cpu() -> dict:
    model = None
    logical = os.cpu_count() or 0
    try:
        for line in Path("/proc/cpuinfo").read_text(
                encoding="utf-8", errors="replace").splitlines():
            if line.lower().startswith("model name"):
                _, _, value = line.partition(":")
                if value.strip():
                    model = value.strip()
                    break
    except OSError:
        pass
    loadavg: dict[str, float] | None = None
    try:
        l1, l5, l15 = os.getloadavg()
        loadavg = {"loadavg_1m": round(l1, 3), "loadavg_5m": round(l5, 3),
                   "loadavg_15m": round(l15, 3)}
    except OSError:
        loadavg = None
    return {"model": model or platform.processor() or None,
            "logical_cpus": logical,
            "loadavg": loadavg}


def _probe_ram() -> dict:
    total_kib = available_kib = None
    try:
        for line in Path("/proc/meminfo").read_text(
                encoding="utf-8", errors="replace").splitlines():
            key, _, rest = line.partition(":")
            parts = rest.split()
            if not parts:
                continue
            try:
                value = int(parts[0])
            except ValueError:
                continue
            if key.strip() == "MemTotal":
                total_kib = value
            elif key.strip() == "MemAvailable":
                available_kib = value
    except OSError:
        pass
    return {
        "total_gib": (round(total_kib * 1024 / 2**30, 3)
                      if total_kib is not None else None),
        "available_gib": (round(available_kib * 1024 / 2**30, 3)
                          if available_kib is not None else None),
    }


def _probe_guest_vm() -> str | None:
    out = _run(["systemd-detect-virt"], timeout=2.0)
    if out and out.strip() and out.strip() != "none":
        return out.strip()
    return None


def _mount_lookup(path: str | None) -> dict:
    result = {"filesystem": None, "mount_point": None, "device": None}
    if not path:
        return result
    target = os.path.abspath(path)
    best: tuple[int, str, str, str] | None = None
    try:
        mounts = Path("/proc/mounts").read_text(
            encoding="utf-8", errors="replace").splitlines()
    except OSError:
        mounts = []
    for line in mounts:
        parts = line.split()
        if len(parts) < 3:
            continue
        device, mount, fstype = parts[0], parts[1], parts[2]
        mount = mount.replace("\\040", " ")
        if target == mount or target.startswith(mount.rstrip("/") + "/"):
            if best is None or len(mount) > best[0]:
                best = (len(mount), mount, fstype, device)
    if best is not None:
        _, mount, fstype, device = best
        result.update({"filesystem": fstype, "mount_point": mount,
                       "device": device})
    return result


def _classify_medium(filesystem: str | None, device: str | None) -> str | None:
    if not filesystem:
        return None
    fs = filesystem.lower()
    if fs in ("ext4", "ext3", "xfs", "btrfs"):
        medium = "ssd-or-hdd" if not device else fs
        if device and device.startswith("/dev/"):
            name = Path(device).name
            try:
                rot = Path(
                    f"/sys/class/block/{name}/queue/rotational"
                ).read_text().strip()
                medium = (f"{fs} on "
                          f"{'ssd' if rot == '0' else 'hdd'} ({device})")
            except OSError:
                medium = f"{fs} ({device})"
        return medium
    if fs in ("virtiofs", "fuse", "fuse.virtiofs", "fuseblk", "overlay"):
        return fs
    if fs == "zfs":
        return f"zfs ({device})" if device else "zfs"
    return fs


def _probe_storage(pack_path: str | None, pack_shas: str | None) -> dict:
    info = _mount_lookup(pack_path)
    size_bytes = None
    if pack_path:
        try:
            size_bytes = Path(pack_path).stat().st_size
        except OSError:
            size_bytes = None
    return {
        "pack_path": pack_path,
        "pack_size_bytes": size_bytes,
        "pack_sha256": pack_shas,
        "filesystem": info["filesystem"],
        "mount_point": info["mount_point"],
        "device": info["device"],
        "storage_medium": _classify_medium(info["filesystem"], info["device"]),
    }


def _probe_binary(path: str | None, sha_arg: str | None,
                  version_arg: str | None, commit_arg: str | None) -> dict:
    sha = sha_arg
    if sha is None and path:
        p = Path(path)
        if p.is_file():
            sha = _hash_file(p)
    version = version_arg
    if version is None and path and Path(path).is_file():
        out = _run([path, "--version"], timeout=3.0)
        if out:
            first = next((ln.strip() for ln in out.splitlines() if ln.strip()),
                         None)
            version = first or None
    commit = commit_arg
    if commit is None and version:
        m = re.search(r"\(([0-9a-fA-F]{7,40})(?:-[^)]*)?\)", version)
        if m:
            commit = m.group(1)
    return {"binary_path": path, "binary_sha256": sha,
            "binary_version": version, "build_commit": commit}


def parse_engine_args(args_text: str | None) -> dict[str, Any]:
    """Extract known concurrency/cache/spec flags from an engine arg string.

    Only flags actually present are returned; no defaults are invented.
    """
    if not args_text or not isinstance(args_text, str):
        return {}
    try:
        import shlex
        tokens = shlex.split(args_text)
    except ValueError:
        tokens = args_text.split()
    found: dict[str, str] = {}
    i = 0
    while i < len(tokens):
        token = tokens[i]
        if token.startswith("--"):
            name, eq, value = token[2:].partition("=")
            if name in FLAG_VALUE_KEYS:
                if eq:
                    found[name] = value
                elif i + 1 < len(tokens) and not tokens[i + 1].startswith("--"):
                    found[name] = tokens[i + 1]
                    i += 1
                else:
                    found[name] = ""
        i += 1
    graph_flags = []
    for token in tokens:
        if token.startswith("--") and "graph" in token.lower():
            graph_flags.append(token)
    return {"flags": found, "graph_flags": graph_flags}


def _build_config_gate(raw: dict, parsed_args: dict) -> dict:
    flags = parsed_args.get("flags") or {}
    def pick(explicit_key: str, flag_name: str) -> Any:
        if raw.get(explicit_key) is not None:
            return raw.get(explicit_key)
        if flag_name in flags:
            return flags[flag_name]
        return None
    def int_pick(explicit_key: str, flag_name: str) -> Any:
        value = pick(explicit_key, flag_name)
        num = _num(value)
        if num is None:
            return None
        return int(num) if num.is_integer() else num
    cache_flags = {}
    for flag in ("kv-pool", "kv-resident", "max-context", "prompt-cache",
                 "prompt-cache-root", "conversation-cache-mib",
                 "conversation-cache-disk-mib", "vram-reserve-mib"):
        if flag in flags:
            cache_flags[flag.replace("-", "_")] = flags[flag]
    kv_cache_caps = raw.get("kv_cache_caps")
    if kv_cache_caps is None and cache_flags:
        kv_cache_caps = cache_flags
    spec_flags = raw.get("spec_flags")
    if spec_flags is None and "spec" in flags:
        spec_flags = f"--spec {flags['spec']}".strip()
    cuda_graphs = raw.get("cuda_graphs")
    cuda_graphs_source = "supplied" if cuda_graphs is not None else None
    if cuda_graphs is None and parsed_args.get("graph_flags"):
        cuda_graphs = " ".join(parsed_args["graph_flags"])
        cuda_graphs_source = "engine_args"
    return {
        "max_running": int_pick("max_running", "max-running"),
        "max_queue": int_pick("max_queue", "max-queue"),
        "slots_per_gpu": int_pick("slots_per_gpu", "slots_per_gpu"),
        "kv_cache_caps": kv_cache_caps,
        "spec_flags": spec_flags,
        "cuda_graphs": cuda_graphs,
        "cuda_graphs_source": cuda_graphs_source,
        "gpu_mode": pick("gpu_mode", "gpu-mode"),
        "gpu_devices": pick("gpu_devices", "gpu"),
        "kv": pick("kv", "kv"),
        "ple_io": pick("ple_io", "ple-io"),
        "row_cache": (raw.get("row_cache")
                      if raw.get("row_cache") is not None
                      else (flags.get("row-cache")
                            or flags.get("row-cache-mib")
                            or flags.get("row-cache-size"))),
    }


def _collect_live(args: argparse.Namespace) -> dict:
    gpus = _probe_gpus()
    cpu = _probe_cpu()
    ram = _probe_ram()
    binary = _probe_binary(args.binary_path, args.binary_sha256,
                           args.binary_version, args.build_commit)
    pack_sha = args.pack_sha256
    if pack_sha is None and args.auto_pack_sha and args.pack_path:
        pack_sha = _hash_file(Path(args.pack_path))
    storage = _probe_storage(args.pack_path, pack_sha)
    return {
        "source": "live",
        "synthetic": False,
        "timestamp": args.timestamp or _now_iso(),
        "host": args.host_name or platform.node() or None,
        "guest_vm": args.guest_vm or _probe_guest_vm(),
        "guest_kernel": args.kernel or platform.release() or None,
        "gpu_inventory": gpus,
        "driver_cuda": _driver_cuda_text(gpus, args.cuda),
        "cpu": cpu,
        "cpu_load": _cpu_load_text(cpu),
        "ram": ram,
        "binary": binary,
        "storage": storage,
        "pack_path": args.pack_path,
        "pack_sha256": pack_sha,
        "pack_size_bytes": storage.get("pack_size_bytes"),
        "filesystem": storage.get("filesystem"),
        "storage_medium": storage.get("storage_medium"),
        "quant": args.quant,
        "engine_args": args.engine_args,
        "engine_flags": args.engine_args,
        "raw": {
            "max_running": args.max_running,
            "max_queue": args.max_queue,
            "slots_per_gpu": args.slots_per_gpu,
            "kv_cache_caps": args.kv_cache_caps,
            "spec_flags": args.spec_flags,
            "cuda_graphs": args.cuda_graphs,
            "gpu_mode": args.gpu_mode,
            "gpu_devices": args.gpu_devices,
            "kv": args.kv,
            "ple_io": args.ple_io,
            "row_cache": args.row_cache,
        },
    }


def _driver_cuda_text(gpus: list[dict], cuda: str | None) -> str | None:
    drivers = sorted({g.get("driver_version") for g in gpus
                      if g.get("driver_version")})
    parts = []
    if drivers:
        parts.append("driver " + "/".join(drivers))
    if cuda:
        parts.append("cuda " + cuda)
    return "; ".join(parts) if parts else None


def _cpu_load_text(cpu: dict) -> str | None:
    load = cpu.get("loadavg") if isinstance(cpu, dict) else None
    cpus = cpu.get("logical_cpus") if isinstance(cpu, dict) else None
    if not isinstance(load, dict) and not cpus:
        return None
    bits = []
    if isinstance(load, dict):
        bits.extend(f"{k}={load[k]}" for k in
                    ("loadavg_1m", "loadavg_5m", "loadavg_15m")
                    if load.get(k) is not None)
    if cpus:
        bits.append(f"logical_cpus={cpus}")
    return ", ".join(bits) if bits else None


def _collect_fixture(fixture: dict, args: argparse.Namespace) -> dict:
    gpus = fixture.get("gpu_inventory")
    if gpus is None:
        gpus = fixture.get("gpus") or []
    gpus = [dict(g) for g in gpus if isinstance(g, dict)]
    cpu = fixture.get("cpu")
    if not isinstance(cpu, dict):
        cpu = {
            "model": fixture.get("cpu_model"),
            "logical_cpus": fixture.get("logical_cpus"),
            "loadavg": fixture.get("loadavg"),
        }
    ram = fixture.get("ram")
    if not isinstance(ram, dict):
        ram = {"total_gib": fixture.get("ram_total_gib"),
               "available_gib": fixture.get("ram_available_gib")}
    binary = fixture.get("binary")
    if not isinstance(binary, dict):
        binary = {
            "binary_path": fixture.get("binary_path"),
            "binary_sha256": fixture.get("binary_sha256"),
            "binary_version": fixture.get("binary_version"),
            "build_commit": fixture.get("build_commit"),
        }
    storage = fixture.get("storage")
    if not isinstance(storage, dict):
        storage = {
            "pack_path": fixture.get("pack_path"),
            "pack_size_bytes": fixture.get("pack_size_bytes"),
            "pack_sha256": fixture.get("pack_sha256"),
            "filesystem": fixture.get("filesystem"),
            "storage_medium": fixture.get("storage_medium"),
        }
    raw = {key: fixture.get(key) for key in (
        "max_running", "max_queue", "slots_per_gpu", "kv_cache_caps",
        "spec_flags", "cuda_graphs", "gpu_mode", "gpu_devices", "kv",
        "ple_io", "row_cache")}
    for key in list(raw):
        if raw[key] is None:
            raw[key] = args_value(args, key)
    return {
        "timestamp": fixture.get("timestamp") or args.timestamp or _now_iso(),
        "host": fixture.get("host") or args.host_name,
        "guest_vm": fixture.get("guest_vm") or args.guest_vm,
        "guest_kernel": fixture.get("guest_kernel") or args.kernel,
        "gpu_inventory": gpus,
        "driver_cuda": fixture.get("driver_cuda"),
        "cpu": cpu,
        "cpu_load": fixture.get("cpu_load") or _cpu_load_text(cpu),
        "ram": ram,
        "binary": binary,
        "storage": storage,
        "pack_path": storage.get("pack_path"),
        "pack_sha256": storage.get("pack_sha256"),
        "pack_size_bytes": storage.get("pack_size_bytes"),
        "filesystem": storage.get("filesystem"),
        "storage_medium": storage.get("storage_medium"),
        "quant": fixture.get("quant") or args.quant,
        "engine_args": fixture.get("engine_args") or fixture.get(
            "engine_flags") or args.engine_args,
        "engine_flags": fixture.get("engine_flags") or fixture.get(
            "engine_args") or args.engine_args,
        "raw": raw,
        "source": "fixture",
        "synthetic": True,
        "cell_meta": fixture.get("cell_meta")
        if isinstance(fixture.get("cell_meta"), dict) else {},
        "unavailable": fixture.get("not_derivable"),
    }


def args_value(args: argparse.Namespace, key: str) -> Any:
    return getattr(args, key, None)


def _build_document(raw: dict) -> dict:
    gpus = raw.get("gpu_inventory") or []
    cpu = raw.get("cpu") or {}
    ram = raw.get("ram") or {}
    binary = raw.get("binary") or {}
    storage = raw.get("storage") or {}
    parsed_args = parse_engine_args(raw.get("engine_args"))
    config_gate = _build_config_gate(raw.get("raw") or {}, parsed_args)

    names = [g.get("name") for g in gpus]
    gpu_uuids = [g.get("uuid") for g in gpus]
    gpu_bdfs = [g.get("bdf") or g.get("pci_bus_id") for g in gpus]
    power_limits = [g.get("power_limit_w") for g in gpus]
    power_draws = [g.get("power_draw_w") for g in gpus]
    vram_used = [g.get("vram_used_mib") for g in gpus]
    vram_total = [g.get("vram_total_mib") for g in gpus]
    sm_clocks = [g.get("sm_clock_mhz") for g in gpus]

    def _fmt_limits(values: list) -> str | None:
        if not values:
            return None
        parts = []
        for i, value in enumerate(values):
            parts.append(f"GPU{i}="
                         + (f"{value:g} W" if isinstance(value, (int, float))
                            else "[N/A]"))
        return "; ".join(parts) + " (source=nvidia-smi)"

    source = raw.get("source") or "live"
    synthetic = bool(raw.get("synthetic")) or source == "fixture"
    doc: dict[str, Any] = {
        "meta_schema": META_SCHEMA,
        "source": source,
        "synthetic": synthetic,
        "timestamp": raw.get("timestamp"),
        "host": raw.get("host"),
        "guest_vm": raw.get("guest_vm"),
        "guest_kernel": raw.get("guest_kernel"),
        "gpu_inventory": gpus,
        "gpu_uuid": gpu_uuids,
        "gpu_bdf": gpu_bdfs,
        "gpu0": names[0] if len(names) > 0 else None,
        "gpu1": names[1] if len(names) > 1 else None,
        "gpu_power_limit_w": power_limits,
        "gpu_power_draw_w": power_draws,
        "gpu_vram_used_mib": vram_used,
        "gpu_vram_total_mib": vram_total,
        "gpu_sm_clock_mhz": sm_clocks,
        "power_limit": _fmt_limits(power_limits),
        "driver_cuda": raw.get("driver_cuda"),
        "cpu": cpu,
        "cpu_model": cpu.get("model"),
        "cpu_load": raw.get("cpu_load"),
        "ram": ram,
        "ram_total_gib": ram.get("total_gib"),
        "ram_available_gib": ram.get("available_gib"),
        "binary_path": binary.get("binary_path"),
        "binary_sha256": binary.get("binary_sha256"),
        "binary_version": binary.get("binary_version"),
        "build_commit": binary.get("build_commit"),
        "basalt_bench": binary.get("binary_version"),
        "pack_path": raw.get("pack_path"),
        "pack_size_bytes": raw.get("pack_size_bytes"),
        "pack_sha256": raw.get("pack_sha256"),
        "quant": raw.get("quant"),
        "engine_flags": raw.get("engine_flags"),
        "filesystem": raw.get("filesystem"),
        "storage_medium": raw.get("storage_medium"),
        "engine_info": {
            "binary_path": binary.get("binary_path"),
            "binary_sha256": binary.get("binary_sha256"),
            "binary_version": binary.get("binary_version"),
            "build_commit": binary.get("build_commit"),
            "engine_args": raw.get("engine_args"),
            "engine_flags": raw.get("engine_flags"),
        },
        "pack_info": {
            "pack_path": raw.get("pack_path"),
            "pack_size_bytes": raw.get("pack_size_bytes"),
            "pack_size_gib": (round(raw["pack_size_bytes"] / 2**30, 3)
                              if isinstance(raw.get("pack_size_bytes"),
                                            (int, float)) else None),
            "pack_sha256": raw.get("pack_sha256"),
            "quant": raw.get("quant"),
        },
        "storage_info": storage,
        "config_gate": config_gate,
        "ssd_read_gbps": None,
        "tier_hits": None,
        "not_derivable": {
            "ssd_read_gbps": (
                "not derivable from guest metadata alone; requires a measured "
                "pack read/load benchmark"),
            "tier_hits": (
                "per-tier hit % + GB (VRAM/RAM/SSD-cold) are not derivable "
                "from guest metadata alone; require engine per-tier counters"),
        },
    }
    doc.update({key: config_gate.get(key) for key in (
        "max_running", "max_queue", "slots_per_gpu", "kv_cache_caps",
        "spec_flags", "cuda_graphs", "gpu_mode", "kv", "ple_io",
        "row_cache")})
    if doc.get("gpu_devices") is None:
        doc["gpu_devices"] = config_gate.get("gpu_devices")

    missing: list[str] = []
    for key in FLAT_FIELDS:
        value = doc.get(key)
        if value is None or value == "" or value == []:
            missing.append(key)
    unavailable: dict[str, str] = dict(doc["not_derivable"])
    if doc.get("cuda_graphs") is None:
        unavailable["cuda_graphs"] = (
            "not exposed in supplied engine args/fixture; no flag invented")
    if isinstance(raw.get("unavailable"), dict):
        unavailable.update(raw["unavailable"])
    doc["missing"] = sorted(set(missing))
    doc["unavailable"] = unavailable
    doc["cell_meta"] = raw.get("cell_meta") or {}
    return doc


def _fmt_mhz(values: list) -> str:
    if not values:
        return "n/a (source=nvidia-smi)"
    parts = []
    for i, value in enumerate(values):
        parts.append(f"GPU{i}=" + (f"{value:g} MHz" if isinstance(
            value, (int, float)) else "[N/A]"))
    return "; ".join(parts) + " (source=nvidia-smi)"


def _fmt_draw(values: list) -> str:
    if not values:
        return "n/a (source=nvidia-smi)"
    parts = []
    for i, value in enumerate(values):
        parts.append(f"GPU{i}=" + (f"{value:g} W" if isinstance(
            value, (int, float)) else "[N/A]"))
    return "; ".join(parts) + " (source=nvidia-smi)"


def _gpu_inventory_tsv(gpus: list[dict]) -> str:
    parts = []
    for g in gpus:
        parts.append(", ".join(str(x) for x in (
            g.get("index", "?"), g.get("name") or "unknown",
            g.get("uuid") or "unknown",
            g.get("bdf") or g.get("pci_bus_id") or "unknown")))
    return "; ".join(parts) + (";" if parts else "")


def render_meta_tsv(doc: dict, args: argparse.Namespace) -> str:
    """Render a cell .meta.tsv with the 21 REQUIRED keys first."""
    cell = doc.get("cell_meta") or {}
    gpus = doc.get("gpu_inventory") or []
    def pick(*names, default=None):
        for name in names:
            value = getattr(args, name, None)
            if value is not None:
                return value
        for name in names:
            if name in cell and cell.get(name) is not None:
                return cell.get(name)
        return default

    values = {
        "timestamp": doc.get("timestamp"),
        "tag": pick("tag", default="solo-tp1"),
        "warm_cold": pick("warm_cold", default="unknown"),
        "cpu_model": doc.get("cpu_model"),
        "guest_kernel": doc.get("guest_kernel"),
        "gpu_inventory": _gpu_inventory_tsv(gpus),
        "driver_cuda": doc.get("driver_cuda"),
        "sm_clock_mhz": _fmt_mhz(doc.get("gpu_sm_clock_mhz") or []),
        "power_limit_w_nvidia_smi": doc.get("power_limit")
        or "n/a (source=nvidia-smi)",
        "power_draw_w": _fmt_draw(doc.get("gpu_power_draw_w") or []),
        "binary_path": doc.get("binary_path"),
        "binary_sha256": doc.get("binary_sha256"),
        "binary_version": doc.get("binary_version"),
        "build_commit": doc.get("build_commit"),
        "pack_path": doc.get("pack_path"),
        "pack_sha256": doc.get("pack_sha256"),
        "command": pick("command") or doc.get("engine_flags")
        or (doc.get("engine_info") or {}).get("engine_args"),
        "decode512_definition": pick("decode512_definition",
                                     default=DEFAULT_DECODE512),
        "corpus": pick("corpus"),
        "runs_jsonl": pick("runs_jsonl"),
        "raw_manifest_sha256": pick("raw_manifest_sha256"),
    }
    lines = ["key\tvalue"]
    for key in TSV_REQUIRED:
        value = values.get(key)
        lines.append(f"{key}\t{'' if value is None else value}")
    for key in ("peer_expert_line", "gpus_start_line"):
        value = pick(key, default="n/a")
        lines.append(f"{key}\t{value}")
    for key, value in cell.items():
        if key in TSV_REQUIRED or key in ("peer_expert_line", "gpus_start_line"):
            continue
        lines.append(f"{key}\t{value}")
    return "\n".join(lines) + "\n"


def emit_tsv_row(key: str, value: Any) -> str:
    return f"{key}\t{value}"


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Emit guest server-meta (B2) for BetterBench --server-meta.")
    p.add_argument("--out", required=True, help="output JSON path")
    p.add_argument("--from-fixture", default=None,
                   help="offline fixture JSON (no live probes)")
    p.add_argument("--meta-tsv", default=None,
                   help="optional cell .meta.tsv output")
    p.add_argument("--timestamp", default=None)
    p.add_argument("--host-name", default=None)
    p.add_argument("--guest-vm", default=None)
    p.add_argument("--kernel", default=None)
    p.add_argument("--cuda", default=None)
    p.add_argument("--binary-path", default=None)
    p.add_argument("--binary-sha256", default=None)
    p.add_argument("--binary-version", default=None)
    p.add_argument("--build-commit", default=None)
    p.add_argument("--pack-path", default=None)
    p.add_argument("--pack-sha256", default=None)
    p.add_argument("--auto-pack-sha", action="store_true",
                   help="hash the pack file (opt-in; can be very large)")
    p.add_argument("--quant", default=None)
    p.add_argument("--engine-args", "--engine-flags", dest="engine_args",
                   default=None)
    p.add_argument("--max-running", type=int, default=None)
    p.add_argument("--max-queue", type=int, default=None)
    p.add_argument("--slots-per-gpu", type=int, default=None)
    p.add_argument("--kv-cache-caps", default=None)
    p.add_argument("--spec-flags", default=None)
    p.add_argument("--cuda-graphs", default=None)
    p.add_argument("--gpu-mode", default=None)
    p.add_argument("--gpu-devices", default=None)
    p.add_argument("--kv", default=None)
    p.add_argument("--ple-io", dest="ple_io", default=None)
    p.add_argument("--row-cache", dest="row_cache", default=None)
    # TSV cell context (never invented from guest hardware):
    p.add_argument("--tag", default=None)
    p.add_argument("--warm-cold", dest="warm_cold", default=None)
    p.add_argument("--command", default=None)
    p.add_argument("--decode512-definition", default=None)
    p.add_argument("--corpus", default=None)
    p.add_argument("--runs-jsonl", default=None)
    p.add_argument("--raw-manifest-sha256", default=None)
    p.add_argument("--peer-expert-line", default=None)
    p.add_argument("--gpus-start-line", default=None)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.from_fixture:
        fixture = json.loads(Path(args.from_fixture).read_text(
            encoding="utf-8"))
        if not isinstance(fixture, dict):
            raise ValueError("fixture root must be a JSON object")
        raw = _collect_fixture(fixture, args)
    else:
        raw = _collect_live(args)
    doc = _build_document(raw)
    _atomic_write(Path(args.out),
                  json.dumps(doc, indent=2, ensure_ascii=False) + "\n")
    if args.meta_tsv:
        _atomic_write(Path(args.meta_tsv), render_meta_tsv(doc, args))
    n_gpu = len(doc.get("gpu_inventory") or [])
    print(f"emit_guest_server_meta: wrote {args.out} gpus={n_gpu} "
          f"missing={len(doc.get('missing') or [])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

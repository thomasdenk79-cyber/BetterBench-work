"""Machine block: client-local facts plus explicit server-adapter fields.

BetterBench usually runs on a different host from the inference server.  The
machine block therefore has two clearly separated halves:

* ``machine`` -- facts collected on the client host (uname/kernel, scheduler
  hint, CPU model/logical+physical counts, RAM, VFIO devices, local GPU/PCIe
  or Thunderbolt attachment hints, optional local ZFS pools).  Every value
  carries ``source: "client_local"``.
* ``server`` -- the server-side setup from the report pattern (host/guest VM,
  GPU names/UUID/BDF, driver/CUDA, power limit, VFIO, eGPU link, pool
  parameters, binary/pack hashes).  A client cannot measure these; fields are
  filled only from structured ``--note`` keys or ``--server-meta`` JSON and
  otherwise carry the literal placeholder ``not supplied``.

Nothing here requires root.  Optional probes (dmidecode, nvidia-smi, zpool)
run with a short timeout and fail soft into ``not supplied`` with a reason.
"""
from __future__ import annotations

import json
import os
import platform
import re
import subprocess
import time
from pathlib import Path
from typing import Any

from .engine_fields import MISSING

SERVER_FIELDS = (
    "host", "guest_vm", "guest_kernel", "gpu0", "gpu1", "driver_cuda",
    "power_limit", "vfio", "egpu_link", "pool_params", "binary_sha256",
    "pack_sha256", "basalt_bench",
    # B2 guest server-meta fields (Task #124 + Owner Nachtrag 8 config gate):
    "timestamp", "gpu_inventory", "gpu_uuid", "gpu_bdf",
    "gpu_power_limit_w", "gpu_power_draw_w", "gpu_vram_used_mib",
    "gpu_vram_total_mib", "gpu_sm_clock_mhz", "cpu_model", "cpu_load",
    "ram_total_gib", "ram_available_gib", "binary_path",
    "binary_version", "build_commit", "pack_path", "pack_size_bytes",
    "quant", "engine_flags", "filesystem", "storage_medium",
    "max_running", "max_queue", "slots_per_gpu", "kv_cache_caps",
    "spec_flags", "cuda_graphs", "gpu_mode", "gpu_devices", "kv",
    "ple_io", "row_cache",
    # Honestly open/not-derivable from guest metadata alone (added later when
    # real engine/IO measurements exist; never guessed here):
    "ssd_read_gbps", "tier_hits",
    # Optional patch/PR provenance supplied in server metadata.
    "tested_patches",
)

NOTE_ALIASES = {
    "host": ("server_host", "host"),
    "guest_vm": ("guest_vm", "vm"),
    "guest_kernel": ("guest_kernel",),
    "gpu0": ("gpu0", "gpu_0", "gpu"),
    "gpu1": ("gpu1", "gpu_1"),
    "driver_cuda": ("driver_cuda", "driver", "cuda"),
    "power_limit": ("power_limit", "power_limit_w", "power_limits"),
    "vfio": ("vfio", "vfio_passthrough"),
    "egpu_link": ("egpu_link", "egpu", "gpu_link", "connection"),
    "pool_params": ("pool_params", "pool", "zfs_pool"),
    "binary_sha256": ("binary_sha256", "binary"),
    "pack_sha256": ("pack_sha256", "pack"),
    "basalt_bench": ("basalt_bench", "basalt_bench_version"),
    "timestamp": ("timestamp", "captured_at"),
    "gpu_inventory": ("gpu_inventory",),
    "gpu_uuid": ("gpu_uuid", "gpu_uuids"),
    "gpu_bdf": ("gpu_bdf", "gpu_pci_bus_id"),
    "gpu_power_limit_w": ("gpu_power_limit_w", "power_limit_w"),
    "gpu_power_draw_w": ("gpu_power_draw_w", "power_draw_w"),
    "gpu_vram_used_mib": ("gpu_vram_used_mib", "vram_used_mib"),
    "gpu_vram_total_mib": ("gpu_vram_total_mib", "vram_total_mib"),
    "gpu_sm_clock_mhz": ("gpu_sm_clock_mhz", "sm_clock_mhz"),
    "cpu_model": ("cpu_model", "cpu"),
    "cpu_load": ("cpu_load", "cpu_loadavg"),
    "ram_total_gib": ("ram_total_gib", "ram_gib"),
    "ram_available_gib": ("ram_available_gib", "ram_free_gib"),
    "binary_path": ("binary_path", "engine_binary_path"),
    "binary_version": ("binary_version", "engine_version"),
    "build_commit": ("build_commit", "engine_commit"),
    "pack_path": ("pack_path", "model_path", "checkpoint_path"),
    "pack_size_bytes": ("pack_size_bytes", "pack_bytes"),
    "quant": ("quant", "quantization"),
    "engine_flags": ("engine_flags", "engine_args", "command"),
    "filesystem": ("filesystem", "fs_type"),
    "storage_medium": ("storage_medium", "medium"),
    "max_running": ("max_running", "max-running", "slots"),
    "max_queue": ("max_queue", "max-queue"),
    "slots_per_gpu": ("slots_per_gpu", "slots"),
    "kv_cache_caps": ("kv_cache_caps", "kv_pool"),
    "spec_flags": ("spec_flags", "spec"),
    "cuda_graphs": ("cuda_graphs", "cuda-graphs"),
    "gpu_mode": ("gpu_mode", "gpu-mode"),
    "gpu_devices": ("gpu_devices", "gpus_used"),
    "kv": ("kv", "kv_format"),
    "ple_io": ("ple_io", "ple-io"),
    "row_cache": ("row_cache", "row-cache"),
    "tested_patches": ("tested_patches", "patches", "tested_prs", "pr_list",
                       "prs", "patches_tested", "patch_list"),
}


def _read_text(path: str | Path, default: str | None = None) -> str | None:
    try:
        return Path(path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return default


def _run(cmd: list[str], timeout: float = 2.0) -> str | None:
    try:
        out = subprocess.run(cmd, capture_output=True, text=True,
                             timeout=timeout)
    except (OSError, subprocess.SubprocessError):
        return None
    if out.returncode != 0:
        return None
    return out.stdout


def _scheduler_info() -> dict:
    """Best-effort scheduler hint from uname build string and sysfs."""
    info: dict[str, Any] = {"name": MISSING, "evidence": []}
    try:
        uname = platform.uname()
        build = " ".join(x for x in (uname.release, uname.version) if x)
    except Exception:
        build = ""
    low = build.lower()
    for token, label in (("bore", "BORE"), ("eevdf", "EEVDF"),
                         ("bmq", "BMQ"), ("cfs", "CFS"),
                         ("preempt_dynamic", "PREEMPT_DYNAMIC")):
        if token in low:
            info["evidence"].append(f"uname:{label}")
    scx = _read_text("/sys/kernel/sched_ext/state")
    if scx:
        info["evidence"].append(f"sched_ext:{scx.strip()}")
        if "enabled" in scx.lower():
            info["name"] = "sched_ext"
            return info
    cmdline = _read_text("/proc/cmdline", "") or ""
    for token in ("scx", "bore", "bmq"):
        if token in cmdline.lower():
            info["evidence"].append(f"cmdline:{token}")
    if info["evidence"]:
        info["name"] = info["evidence"][0].split(":", 1)[1]
    return info


def _cpu_info() -> dict:
    model = None
    phys_cores: set[tuple[str, str]] = set()
    logical = 0
    cur_phys = "0"
    cur_core = "0"
    cur_model = None
    text = _read_text("/proc/cpuinfo", "") or ""
    for line in text.splitlines():
        if not line.strip():
            if cur_model and model is None:
                model = cur_model.strip()
            if logical and cur_phys is not None and cur_core is not None:
                phys_cores.add((cur_phys, cur_core))
            cur_model = None
            continue
        key, sep, val = line.partition(":")
        if not sep:
            continue
        key = key.strip().lower()
        val = val.strip()
        if key == "processor":
            logical += 1
            if key == "processor":
                pass
        elif key == "model name":
            cur_model = val
        elif key == "physical id":
            cur_phys = val
        elif key == "core id":
            cur_core = val
    if cur_model and model is None:
        model = cur_model.strip()
    if logical and cur_phys is not None and cur_core is not None:
        phys_cores.add((cur_phys, cur_core))
    return {
        "model": model or platform.processor() or MISSING,
        "logical_cpus": logical or os.cpu_count() or 0,
        "physical_cores": len(phys_cores) if phys_cores else None,
        "architecture": platform.machine() or MISSING,
    }


def _ram_info() -> dict:
    out: dict[str, Any] = {
        "total_bytes": None, "total_gib": None, "available_gib": None,
        "mts": MISSING,
    }
    meminfo = _read_text("/proc/meminfo", "") or ""
    for line in meminfo.splitlines():
        key, sep, val = line.partition(":")
        if not sep:
            continue
        if key == "MemTotal":
            m = re.search(r"(\d+)", val)
            if m:
                total = int(m.group(1)) * 1024
                out["total_bytes"] = total
                out["total_gib"] = round(total / 2**30, 1)
        elif key in ("MemAvailable", "MemFree"):
            m = re.search(r"(\d+)", val)
            if m and out["available_gib"] is None:
                out["available_gib"] = round(int(m.group(1)) * 1024 / 2**30, 1)
    # RAM module type/speed needs privileged dmidecode; absent is honest.
    text = _run(["dmidecode", "-t", "memory"], timeout=2.0)
    if text:
        types = sorted({m.strip() for m in re.findall(r"^\s*Type:\s*(.+)$", text, re.M)
                        if m.strip() and m.strip() not in ("Unknown", "Other")})
        speeds = sorted({m.strip() for m in re.findall(r"^\s*Speed:\s*(.+)$", text, re.M)
                         if "MT/s" in m or "MHz" in m})
        if types or speeds:
            out["mts"] = " · ".join(types + speeds)
        else:
            out["mts"] = MISSING
    else:
        out["mts"] = f"{MISSING} (dmidecode unavailable/needs root)"
    return out


def _vfio_info() -> dict:
    driver = Path("/sys/bus/pci/drivers/vfio-pci")
    devices: list[str] = []
    if driver.is_dir():
        skip = {"module", "bind", "unbind", "new_id", "remove_id"}
        try:
            for entry in sorted(driver.iterdir()):
                name = entry.name
                if name in skip or not re.match(r"^[0-9a-fA-F]{4}:", name):
                    continue
                devices.append(name)
        except OSError:
            pass
    return {
        "vfio_pci_driver_present": driver.is_dir(),
        "devices": devices,
        "count": len(devices),
    }


def _local_gpus() -> dict:
    gpus: list[dict] = []
    query = ("index,name,uuid,pci.bus_id,driver_version,utilization.gpu,"
             "power.draw,power.limit,clocks.sm,pcie.link.gen.current,"
             "pcie.link.width.current,memory.total")
    out = _run(["nvidia-smi", f"--query-gpu={query}",
                "--format=csv,noheader,nounits"], timeout=2.0)
    if out:
        for line in out.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < len(query.split(",")):
                continue
            g = {
                "index": parts[0], "name": parts[1], "uuid": parts[2],
                "pci_bus_id": parts[3], "driver_version": parts[4],
                "pcie_link": {
                    "gen": parts[9], "width": parts[10],
                    "source": "nvidia-smi query-gpu",
                },
                "connection": MISSING,
            }
            bdf = parts[3].lower()
            # sysfs path hint: thunderbolt ancestors or PCIe link presence
            resolved = ""
            try:
                resolved = str(Path(f"/sys/bus/pci/devices/{bdf}").resolve())
            except OSError:
                pass
            if "thunderbolt" in resolved.lower():
                g["connection"] = "thunderbolt"
            elif Path(f"/sys/bus/pci/devices/{bdf}/current_link_speed").exists():
                speed = _read_text(f"/sys/bus/pci/devices/{bdf}/current_link_speed", "")
                g["connection"] = f"pcie ({speed.strip()})" if speed else "pcie"
            gpus.append(g)
    return {
        "source": "client_local",
        "gpus": gpus,
        "nvidia_smi_available": bool(out),
        "pcie_tx_rx": MISSING,
        "pcie_tx_rx_reason": (
            "nvidia-smi --query-gpu exposes link gen/width but no PCIe "
            "throughput counters"),
    }


def _local_pools() -> list[dict]:
    if not Path("/proc/spl/kstat/zfs").exists():
        return []
    out = _run(["zpool", "list", "-Hp", "-o", "name,size,free"], timeout=2.0)
    if not out:
        return []
    pools = []
    for line in out.strip().splitlines():
        parts = line.split()
        if len(parts) >= 3:
            try:
                pools.append({"name": parts[0], "size_bytes": int(parts[1]),
                              "free_bytes": int(parts[2])})
            except ValueError:
                continue
    return pools


def is_synthetic_server_meta(server_meta: dict | None) -> bool:
    """True when server metadata is explicitly marked as fixture/synthetic.

    Fail-closed helper: a generator ``--from-fixture`` document carries
    ``synthetic: true`` and ``source: fixture``; such metadata must never be
    reported as a real server capture.
    """
    if not isinstance(server_meta, dict):
        return False
    if server_meta.get("synthetic") is True:
        return True
    source = server_meta.get("source")
    return isinstance(source, str) and source.strip().lower() in (
        "fixture", "synthetic")


def server_block(notes: dict | None = None,
                 server_meta: dict | None = None) -> dict:
    """Resolve the server-adapter field block (shared by report+provenance).

    Values come only from structured ``--server-meta``/``--note`` inputs;
    every unresolved canonical field keeps the literal ``not supplied``.
    Synthetic/fixture-marked metadata is rejected into the not-supplied path.
    """
    notes = notes or {}
    server_meta = server_meta if isinstance(server_meta, dict) else {}
    synthetic_rejected = is_synthetic_server_meta(server_meta)
    if synthetic_rejected:
        server_meta = {}
    flat_notes = {str(k).strip(): v for k, v in notes.items()}
    server_values: dict[str, dict] = {}
    supplied: list[str] = []
    missing: list[str] = []

    for canonical in SERVER_FIELDS:
        value = None
        source = None
        if canonical in server_meta:
            value = server_meta.get(canonical)
            source = "--server-meta"
        if value is None:
            for alias in NOTE_ALIASES.get(canonical, (canonical,)):
                if alias in server_meta:
                    value = server_meta.get(alias)
                    source = "--server-meta"
                    break
                if alias in flat_notes:
                    value = flat_notes.get(alias)
                    source = "--note"
                    break
                if f"server_{alias}" in flat_notes:
                    value = flat_notes.get(f"server_{alias}")
                    source = "--note"
                    break
        if value is None or value == "":
            value = MISSING
            source = None
            missing.append(canonical)
        else:
            supplied.append(canonical)
        server_values[canonical] = {"value": value, "source": source or MISSING}

    # Convenience flat map for report/formatter consumers.
    server_flat = {k: v["value"] for k, v in server_values.items()}
    meta_supplied = bool(server_meta)
    if meta_supplied:
        meta_status = "supplied"
        meta_reason = None
    elif synthetic_rejected:
        meta_status = "unknown"
        meta_reason = ("server metadata rejected: synthetic fixture metadata "
                       "(--server-meta)")
    else:
        meta_status = "unknown"
        meta_reason = ("server metadata not supplied (--server-meta missing); "
                       "only C1-only runs without a concurrency stage may "
                       "proceed without it, with all server fields honestly "
                       "not supplied")
    return {
        "source": "server_adapter",
        "meta_supplied": meta_supplied,
        "meta_status": meta_status,
        "meta_reason": meta_reason,
        "synthetic_rejected": synthetic_rejected,
        "meta_schema": (server_meta.get("meta_schema")
                        or server_meta.get("schema")),
        "fields": server_values,
        "values": server_flat,
        "supplied_fields": supplied,
        "missing_fields": missing,
        "placeholder": MISSING,
    }


def concurrency_gate_issues(server_meta: dict | None,
                            target_concurrency: int | None) -> list[str]:
    """Fail-closed pre-measure gate: max_running >= target concurrency.

    ``Concurrency`` needs an explicit verified capacity: a missing/None
    ``max_running`` (or missing metadata object) is fail-closed with a reason.
    Every CLI path invokes this gate; C1-only runs without a concurrency stage
    are the only documented exception and persist an honest unknown metadata
    block instead of silently omitting it.
    """
    if not isinstance(server_meta, dict) or target_concurrency is None:
        return ["config gate: server metadata missing (--server-meta missing); "
                f"refusing to assume capacity for target concurrency "
                f"{target_concurrency}"]
    if "max_running" not in server_meta or server_meta.get("max_running") is None:
        return ["config gate: max_running not supplied; refusing to assume "
                f"capacity for target concurrency {int(target_concurrency)}"]
    raw = server_meta.get("max_running")
    if isinstance(raw, bool) or not isinstance(raw, int):
        return [f"config gate: max_running={raw!r} is not an integer; "
                "refusing to assume capacity for target concurrency "
                f"{int(target_concurrency)}"]
    max_running = raw
    if max_running < int(target_concurrency):
        return [f"config gate: max_running={max_running} < target "
                f"concurrency {int(target_concurrency)}; refusing to measure "
                "queue artefacts (Owner Nachtrag 8)"]
    return []


def collect_machine(notes: dict | None = None,
                    server_meta: dict | None = None) -> dict:
    """Collect the two-part machine block.

    ``notes`` are the flat ``--note KEY=VALUE`` mapping; ``server_meta`` is an
    optional JSON object from ``--server-meta FILE``.  Server fields resolve
    only from those structured inputs, otherwise they stay ``not supplied``.
    """
    try:
        u = platform.uname()
        uname = {
            "sysname": u.system, "nodename": u.node, "release": u.release,
            "version": u.version, "machine": u.machine,
        }
    except Exception:
        uname = {"release": MISSING}
    sched = _scheduler_info()
    local_gpu = _local_gpus()
    pools = _local_pools()
    machine = {
        "source": "client_local",
        "collected_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "host": platform.node() or MISSING,
        "os": platform.platform() or MISSING,
        "uname": uname,
        "kernel": uname.get("release", MISSING),
        "kernel_build": uname.get("version", MISSING),
        "scheduler": sched,
        "cpu": _cpu_info(),
        "ram": _ram_info(),
        "vfio": _vfio_info(),
        "gpu": local_gpu,
        "zfs_pools_local": pools,
    }
    block = server_block(notes, server_meta)
    return {
        "machine": machine,
        "server": block,
        "tools": {
            "betterbench": {
                "version": None,  # filled by caller with package version
                "revision": None,
            },
            "basalt_bench": block["values"].get("basalt_bench", MISSING),
        },
    }

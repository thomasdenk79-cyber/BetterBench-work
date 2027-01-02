#!/usr/bin/env python3
"""Read-only hardware/runtime metadata collector for benchmarks (task #72).

All nvidia-smi / /proc / lspci calls are read-only and add no GPU load.
Missing values stay null with an explicit reason ("UNKNOWN", never 0).
Power limit reported as [N/A] by NVML on mobile GPUs is recorded as
power_limit_w=null + power_limit_raw="[N/A]" + power_limit_verified=false.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import time
from datetime import datetime, timezone

MANDATORY_FIELDS = [
    "gpu_model", "gpu_uuid", "pci_bdf", "vram_total_mib", "vram_used_mib",
    "power_limit_w", "power_draw_w", "gpu_util_avg_pct", "gpu_util_max_pct",
    "sm_clock_mhz", "sm_clock_max_mhz", "throttle_reasons", "temperature_c",
    "cpu_model", "cpu_cores", "ram_total_mib", "ram_available_mib",
    "driver_version", "cuda_version", "engine_binary_sha256", "pack_sha256",
    "max_running", "kv_pool", "endpoint", "model",
]


def run(cmd: list[str]) -> str:
    try:
        return subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


def sha256(path: str | None) -> tuple[str | None, str]:
    if not path:
        return None, "not supplied"
    if not os.path.isfile(path):
        return None, f"missing path: {path}"
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest(), "computed"


def gpu_query(fields: str, gpu: int) -> str:
    return run(["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader,nounits", "-i", str(gpu)])


def first_number(raw: str) -> float | None:
    try:
        return float(raw.split(",")[0].strip())
    except (ValueError, IndexError):
        return None


def pci_bdf(uuid: str | None, gpu: int) -> str | None:
    if not uuid:
        return None
    try:
        out = subprocess.check_output(["nvidia-smi", "-L"], text=True, stderr=subprocess.DEVNULL)
        for line in out.splitlines():
            if uuid.lower() in line.lower():
                m = re.search(r"([0-9a-fA-F]{4}:[0-9a-fA-F]{2}:[0-9a-fA-F]{2}\.[0-9a-fA-F])", line)
                if m:
                    return m.group(1)
    except (OSError, subprocess.CalledProcessError):
        pass
    lines = [ln for ln in run(["lspci", "-D", "-n", "-d", "10de:"]).splitlines() if "0300:" in ln]
    return lines[gpu].split()[0] if gpu < len(lines) else None


def collect(args: argparse.Namespace) -> dict:
    gpu_index = args.gpu
    fields = ("name,uuid,memory.total,memory.used,power.limit,power.draw,"
              "utilization.gpu,clocks.sm,clocks.max.sm,clocks_throttle_reasons.active,temperature.gpu")
    utils, powers, draws, clks, temps = [], [], [], [], []
    samples = max(1, args.samples)
    raw_limit, raw_name, raw_uuid = "", None, None
    vram_total = vram_used = sm_clk = sm_clk_max = temp = None
    throttle = None
    for i in range(samples):
        line = gpu_query(fields, gpu_index)
        if not line:
            break
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 11:
            break
        raw_name, raw_uuid = parts[0], parts[1]
        vram_total, vram_used = first_number(parts[2]), first_number(parts[3])
        raw_limit = parts[4]
        u, d, c, t = first_number(parts[6]), first_number(parts[5]), first_number(parts[7]), first_number(parts[10])
        sm_clk_max = first_number(parts[8])
        throttle = parts[9]
        if u is not None:
            utils.append(u)
        if d is not None:
            draws.append(d)
        if c is not None:
            clks.append(c)
        if t is not None:
            temps.append(t)
        if i + 1 < samples:
            time.sleep(args.interval)

    driver = run(["cat", "/proc/driver/nvidia/version"]).splitlines()[0] if os.path.isfile("/proc/driver/nvidia/version") else ""
    cuda = ""
    nvcc = run(["nvcc", "--version"])
    if "release" in nvcc:
        cuda = nvcc.split("release")[-1].strip().split(",")[0].strip()
    cpu = ""
    for line in run(["lscpu"]).splitlines():
        if line.lower().startswith("model name:"):
            cpu = line.split(":", 1)[1].strip()
    if not cpu and os.path.isfile("/proc/cpuinfo"):
        for line in open("/proc/cpuinfo", encoding="utf-8", errors="replace"):
            if line.lower().startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    mem = {}
    for line in run(["free", "-m"]).splitlines()[1:2]:
        cols = line.split()
        if len(cols) >= 7:
            mem = {"ram_total_mib": int(cols[1]), "ram_available_mib": int(cols[6])}
    binary_sha, binary_src = sha256(args.binary)
    pack_sha, pack_src = sha256(args.pack)
    server_meta = None
    if args.server_meta:
        try:
            with open(args.server_meta, encoding="utf-8") as fh:
                server_meta = json.load(fh)
        except (OSError, json.JSONDecodeError):
            server_meta = None
    if server_meta:
        binary_sha = binary_sha or server_meta.get("binary_sha256")
        pack_sha = pack_sha or server_meta.get("pack_sha256")

    power_limit = None if raw_limit in ("", "[N/A]", "N/A") else first_number(raw_limit)

    data = {
        "schema": "lane3-hw-meta/1",
        "sampled_at_utc": datetime.now(timezone.utc).isoformat(),
        "host": os.uname().nodename,
        "gpu_index": gpu_index,
        "gpu_model": raw_name,
        "gpu_uuid": raw_uuid,
        "pci_bdf": pci_bdf(raw_uuid, gpu_index),
        "vram_total_mib": vram_total,
        "vram_used_mib": vram_used,
        "power_limit_w": power_limit,
        "power_limit_raw": raw_limit or "UNKNOWN",
        "power_limit_verified": power_limit is not None,
        "power_draw_avg_w": round(sum(draws) / len(draws), 2) if draws else None,
        "power_draw_max_w": max(draws) if draws else None,
        "power_draw_w": round(sum(draws) / len(draws), 2) if draws else None,
        "gpu_util_avg_pct": round(sum(utils) / len(utils), 2) if utils else None,
        "gpu_util_max_pct": max(utils) if utils else None,
        "sm_clock_mhz": round(sum(clks) / len(clks), 2) if clks else None,
        "sm_clock_max_mhz": sm_clk_max,
        "throttle_reasons": throttle if throttle not in ("", "OFF") else "none",
        "temperature_c": round(sum(temps) / len(temps), 2) if temps else None,
        "cpu_model": cpu or None,
        "cpu_cores": os.cpu_count(),
        **mem,
        "driver_version": driver or None,
        "cuda_version": cuda or None,
        "engine_binary_sha256": binary_sha,
        "engine_binary_sha_source": binary_src if binary_sha else "unknown",
        "pack_sha256": pack_sha,
        "pack_sha_source": pack_src if pack_sha else "unknown",
        "max_running": args.max_running,
        "kv_pool": args.kv_pool,
        "endpoint": args.endpoint,
        "model": args.model,
        "sample_count": len(utils),
        "sample_interval_s": args.interval,
        "collection_mode": "dry-run" if args.dry_run else "live",
        "provenance": "read-only nvidia-smi /proc lscpu free; no GPU load; UNKNOWN never rendered as 0",
        "server_meta": server_meta,
    }
    if args.dry_run:
        data["dry_run_note"] = "schema + read-only host snapshot only; no benchmark endpoint contacted"
    missing = [f for f in MANDATORY_FIELDS if data.get(f) is None]
    data["missing_fields"] = missing
    return data


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--samples", type=int, default=1)
    p.add_argument("--interval", type=float, default=1.0)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--out", default=None)
    p.add_argument("--endpoint", default=None)
    p.add_argument("--model", default=None)
    p.add_argument("--binary", default=None)
    p.add_argument("--pack", default=None)
    p.add_argument("--server-meta", default=None)
    p.add_argument("--max-running", type=int, default=None)
    p.add_argument("--kv-pool", default=None)
    args = p.parse_args()
    data = collect(args)
    text = json.dumps(data, indent=2, sort_keys=True) + "\n"
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as fh:
            fh.write(text)
    print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

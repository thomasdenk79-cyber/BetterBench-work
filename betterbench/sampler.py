"""Low-overhead system sampler during a benchmark run.

Polls client-local system counters in a background thread at a fixed interval
(default 1 s): loadavg, CPU %, memory free/used, swap and zram, ARC (if ZFS),
block-device IO read/write MB/s from /proc/diskstats deltas, and (when
nvidia-smi is readable) per-GPU utilization, power, SM/memory clocks, PCIe
link gen/width and VRAM.  PCIe tx/rx counters are not exposed by
``nvidia-smi --query-gpu``; that field is explicitly ``not supplied``.

Overhead boundary (recorded in the summary, warned when exceeded):
  * poll duration max <= 100 ms and <= half the sample interval;
  * sampler process CPU time <= 1 % of run wall time;
  * one ``nvidia-smi`` subprocess per poll with a 2 s timeout, no file writes.
When a boundary is exceeded the sampler records a warning and keeps the run.
"""
from __future__ import annotations

import os
import re
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

from .engine_fields import MISSING

MAX_POLL_MS = 100.0
MAX_CPU_FRACTION = 0.01
EXCLUDED_BLOCK_PREFIXES = ("loop", "ram", "zram", "sr", "fd", "mqueue", "nbd")


def _read_text(path: str | Path, default: str = "") -> str:
    try:
        return Path(path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return default


def _proc_stat_cpu() -> tuple[int, int] | None:
    """(total_jiffies, idle_jiffies) from /proc/stat first line."""
    text = _read_text("/proc/stat")
    for line in text.splitlines():
        if line.startswith("cpu "):
            parts = line.split()[1:]
            try:
                vals = [int(x) for x in parts]
            except ValueError:
                return None
            if len(vals) < 4:
                return None
            idle = vals[3] + (vals[4] if len(vals) > 4 else 0)
            return sum(vals), idle
    return None


def _disk_counters() -> dict[str, tuple[int, int]]:
    """Whole-device (sectors_read, sectors_written) from /proc/diskstats."""
    names = set()
    try:
        for entry in Path("/sys/block").iterdir():
            name = entry.name
            if name.startswith(EXCLUDED_BLOCK_PREFIXES):
                continue
            names.add(name)
    except OSError:
        return {}
    out: dict[str, tuple[int, int]] = {}
    for line in _read_text("/proc/diskstats").splitlines():
        parts = line.split()
        if len(parts) < 14:
            continue
        name = parts[2]
        if name not in names:
            continue
        try:
            # fields after name: 0 reads_completed, 1 merged, 2 sectors_read,
            # 3 ms_read, 4 writes_completed, 5 merged, 6 sectors_written
            sec_r = int(parts[5])
            sec_w = int(parts[9])
        except (ValueError, IndexError):
            continue
        out[name] = (sec_r, sec_w)
    return out


def _meminfo() -> dict[str, int]:
    out: dict[str, int] = {}
    for line in _read_text("/proc/meminfo").splitlines():
        key, sep, val = line.partition(":")
        if not sep:
            continue
        m = re.search(r"(\d+)", val)
        if m:
            out[key.strip()] = int(m.group(1))  # kB
    return out


def _arc_bytes() -> int | None:
    text = _read_text("/proc/spl/kstat/zfs/arcstats")
    if not text:
        return None
    for line in text.splitlines():
        parts = line.split()
        if len(parts) >= 3 and parts[0] == "size":
            try:
                return int(parts[2])
            except ValueError:
                return None
    return None


def _zram_used_bytes() -> tuple[int | None, bool]:
    """Return (used_bytes, device_present) from zram mm_stat."""
    try:
        devices = sorted(Path("/sys/block").glob("zram*"))
    except OSError:
        devices = []
    if not devices:
        return None, False
    total = 0
    found = False
    for dev in devices:
        text = _read_text(dev / "mm_stat")
        parts = text.split()
        if parts:
            try:
                total += int(parts[0])  # orig_data_size
                found = True
            except ValueError:
                continue
        else:
            ds = _read_text(dev / "disksize").strip()
            if ds.isdigit():
                total += int(ds)
                found = True
    return (total if found else None), True


def _nvidia_smi() -> dict:
    query = ("index,name,uuid,pci.bus_id,utilization.gpu,power.draw,"
             "power.limit,clocks.sm,clocks.mem,pcie.link.gen.current,"
             "pcie.link.width.current,memory.used,memory.total,"
             "temperature.gpu")
    try:
        out = subprocess.run(
            ["nvidia-smi", f"--query-gpu={query}",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=2.0)
    except (OSError, subprocess.SubprocessError) as e:
        return {"available": False, "error": type(e).__name__, "gpus": []}
    if out.returncode != 0:
        return {"available": False,
                "error": f"exit {out.returncode}", "gpus": []}

    def num(s: str):
        s = s.strip()
        if not s or s.upper() in ("N/A", "[N/A]", "NA", "NOT SUPPORTED"):
            return None
        try:
            return float(s)
        except ValueError:
            return None

    gpus = []
    for line in out.stdout.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 14:
            continue
        gpus.append({
            "index": parts[0], "name": parts[1], "uuid": parts[2],
            "pci_bus_id": parts[3],
            "util_pct": num(parts[4]),
            "power_w": num(parts[5]),
            "power_limit_w": num(parts[6]),
            "sm_clock_mhz": num(parts[7]),
            "mem_clock_mhz": num(parts[8]),
            "pcie_gen": num(parts[9]),
            "pcie_width": num(parts[10]),
            "vram_used_mib": num(parts[11]),
            "vram_total_mib": num(parts[12]),
            "temp_c": num(parts[13]),
            "pcie_tx_rx": MISSING,
        })
    return {"available": True, "gpus": gpus}


def _collect_raw(prev: dict | None, now: float) -> tuple[dict, dict]:
    sample: dict[str, Any] = {"t": now}
    state: dict[str, Any] = {}
    try:
        load = os.getloadavg()
        sample["load1"] = load[0]
        sample["load5"] = load[1]
        sample["load15"] = load[2]
    except OSError:
        sample["load1"] = None

    cpu = _proc_stat_cpu()
    state["cpu"] = cpu
    if prev and prev.get("cpu") and cpu:
        d_total = cpu[0] - prev["cpu"][0]
        d_idle = cpu[1] - prev["cpu"][1]
        sample["cpu_pct"] = (100.0 * (d_total - d_idle) / d_total
                             if d_total > 0 else None)
    else:
        sample["cpu_pct"] = None

    mem = _meminfo()
    total_kb = mem.get("MemTotal")
    avail_kb = mem.get("MemAvailable", mem.get("MemFree"))
    if total_kb and avail_kb is not None:
        sample["mem_total_gib"] = total_kb / 1024 / 1024
        sample["mem_free_gib"] = avail_kb / 1024 / 1024
        sample["mem_used_gib"] = (total_kb - avail_kb) / 1024 / 1024
    else:
        sample["mem_free_gib"] = None

    swap_total = mem.get("SwapTotal")
    swap_free = mem.get("SwapFree")
    if swap_total is not None and swap_free is not None:
        sample["swap_total_gib"] = swap_total / 1024 / 1024
        sample["swap_used_gib"] = (swap_total - swap_free) / 1024 / 1024
    else:
        sample["swap_used_gib"] = None

    zram_used, zram_present = _zram_used_bytes()
    state["zram_present"] = zram_present
    sample["zram_used_gib"] = (zram_used / 2**30) if zram_used is not None else None

    arc = _arc_bytes()
    state["arc_present"] = arc is not None
    sample["arc_gib"] = (arc / 2**30) if arc is not None else None

    disks = _disk_counters()
    state["disks"] = disks
    if prev and prev.get("disks") is not None:
        dt = now - prev.get("t", now)
        if dt > 0:
            d_r = d_w = 0
            for name, (sr, sw) in disks.items():
                psr, psw = prev["disks"].get(name, (sr, sw))
                d_r += max(0, sr - psr)
                d_w += max(0, sw - psw)
            sample["io_read_mb_s"] = d_r * 512 / 1e6 / dt
            sample["io_write_mb_s"] = d_w * 512 / 1e6 / dt
    else:
        sample["io_read_mb_s"] = None
        sample["io_write_mb_s"] = None

    nv = _nvidia_smi()
    state["nvidia"] = nv
    sample["nvidia_available"] = nv["available"]
    sample["gpus"] = nv["gpus"]
    if not nv["available"]:
        sample["nvidia_error"] = nv.get("error")
    return sample, state


def _stats(vals: list[float | None]) -> dict:
    xs = [float(v) for v in vals if isinstance(v, (int, float))]
    if not xs:
        return {"mean": None, "min": None, "max": None, "n": 0}
    return {"mean": sum(xs) / len(xs), "min": min(xs), "max": max(xs),
            "n": len(xs)}


class SystemSampler:
    def __init__(self, interval_s: float = 1.0, enabled: bool = True):
        self.interval_s = max(0.1, float(interval_s))
        self.enabled = bool(enabled)
        self._samples: list[dict] = []
        self._phases: list[tuple[float, str]] = []
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._poll_ms: list[float] = []
        self._thread_cpu_s = 0.0
        self._wall_t0 = 0.0
        self._prev_state: dict | None = None
        self._missing: dict[str, str] = {}
        self._started_at: str | None = None

    def start(self) -> "SystemSampler":
        if not self.enabled:
            return self
        self._thread_cpu_s = 0.0
        self._wall_t0 = time.perf_counter()
        self._started_at = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        self._thread = threading.Thread(target=self._loop, name="bb-sampler",
                                        daemon=True)
        self._thread.start()
        return self

    def stop(self) -> "SystemSampler":
        if not self.enabled:
            return self
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=max(3.0, self.interval_s * 3))
            self._thread = None
        return self

    def set_phase(self, phase: str) -> None:
        if not self.enabled:
            return
        with self._lock:
            self._phases.append((time.perf_counter(), str(phase)))

    def _phase_for(self, ts: float) -> str:
        phase = "run"
        for t, name in self._phases:
            if ts >= t:
                phase = name
        return phase

    def _loop(self) -> None:
        # Prime the deltas immediately, then poll once per interval.
        while not self._stop.is_set():
            t_poll = time.perf_counter()
            t_cpu = time.thread_time()
            try:
                sample, state = _collect_raw(self._prev_state, t_poll)
                self._prev_state = state
                with self._lock:
                    sample["phase"] = self._phase_for(t_poll)
                    self._samples.append(sample)
                    if not state.get("arc_present"):
                        self._missing.setdefault(
                            "arc", "no ZFS arcstats on client host")
                    if not state.get("zram_present"):
                        self._missing.setdefault(
                            "zram", "no zram device on client host")
                    nv = state.get("nvidia") or {}
                    if not nv.get("available"):
                        self._missing.setdefault(
                            "nvidia_smi",
                            f"nvidia-smi unavailable ({nv.get('error', 'unknown')})")
            except Exception as e:  # sampler must never break the run
                with self._lock:
                    self._missing.setdefault(
                        "sampler_error", f"{type(e).__name__}: {e}")
            elapsed_ms = (time.perf_counter() - t_poll) * 1000.0
            self._poll_ms.append(elapsed_ms)
            self._thread_cpu_s += time.thread_time() - t_cpu
            remaining = self.interval_s - (time.perf_counter() - t_poll)
            if remaining > 0:
                self._stop.wait(remaining)

    def summary(self) -> dict:
        if not self.enabled:
            return {"enabled": False, "samples": 0, "fields": {},
                    "per_phase": {}, "gpus": {}, "missing": {},
                    "overhead": {"polls": 0}, "warnings": []}
        with self._lock:
            samples = list(self._samples)
            missing = dict(self._missing)
            polls = list(self._poll_ms)
        duration = (time.perf_counter() - self._wall_t0) if self._wall_t0 else 0.0
        cpu_time = self._thread_cpu_s
        fields = {}
        for key in ("load1", "cpu_pct", "mem_free_gib", "mem_used_gib",
                    "swap_used_gib", "zram_used_gib", "arc_gib",
                    "io_read_mb_s", "io_write_mb_s"):
            fields[key] = _stats([s.get(key) for s in samples])

        per_phase: dict[str, dict] = {}
        phases = sorted({s.get("phase", "run") for s in samples})
        for phase in phases:
            ps = [s for s in samples if s.get("phase") == phase]
            per_phase[phase] = {
                "samples": len(ps),
                **{key: _stats([s.get(key) for s in ps]) for key in
                   ("load1", "cpu_pct", "mem_free_gib", "mem_used_gib",
                    "swap_used_gib", "zram_used_gib", "arc_gib",
                    "io_read_mb_s", "io_write_mb_s")},
            }

        # Per-GPU aggregates (peer = one block per GPU index/uuid).
        gpu_groups: dict[str, list[dict]] = {}
        for s in samples:
            for g in s.get("gpus") or []:
                key = f"{g.get('index')}:{g.get('uuid')}"
                gpu_groups.setdefault(key, []).append(g)
        gpus = {}
        for key, gs in gpu_groups.items():
            first = gs[0]
            entry = {"index": first.get("index"), "name": first.get("name"),
                     "uuid": first.get("uuid"),
                     "pci_bus_id": first.get("pci_bus_id")}
            for f in ("util_pct", "power_w", "power_limit_w", "sm_clock_mhz",
                      "mem_clock_mhz", "pcie_gen", "pcie_width",
                      "vram_used_mib", "vram_total_mib", "temp_c"):
                entry[f] = _stats([g.get(f) for g in gs])
            entry["pcie_tx_rx"] = MISSING
            gpus[key] = entry

        polls_sorted = sorted(polls)
        mean_poll = (sum(polls) / len(polls)) if polls else 0.0
        max_poll = polls_sorted[-1] if polls_sorted else 0.0
        p95_poll = (polls_sorted[min(len(polls_sorted) - 1,
                                     int(len(polls_sorted) * 0.95))]
                    if polls_sorted else 0.0)
        cpu_fraction = (cpu_time / duration) if duration > 0 else 0.0
        warnings = []
        if max_poll > MAX_POLL_MS:
            warnings.append(
                f"sampler poll max {max_poll:.1f} ms > {MAX_POLL_MS:.0f} ms limit")
        if max_poll > self.interval_s * 500.0:
            warnings.append(
                f"sampler poll max {max_poll:.1f} ms > half interval "
                f"{self.interval_s * 500.0:.0f} ms")
        if cpu_fraction > MAX_CPU_FRACTION:
            warnings.append(
                f"sampler CPU fraction {cpu_fraction * 100:.2f}% > "
                f"{MAX_CPU_FRACTION * 100:.1f}% limit")
        for key in ("arc", "zram", "nvidia_smi", "pcie_tx_rx"):
            if key == "pcie_tx_rx":
                missing.setdefault(
                    key, "nvidia-smi --query-gpu exposes no PCIe tx/rx counters")
        return {
            "enabled": True,
            "started_at": self._started_at,
            "interval_s": self.interval_s,
            "duration_s": duration,
            "samples": len(samples),
            "fields": fields,
            "per_phase": per_phase,
            "gpus": gpus,
            "missing": missing,
            "overhead": {
                "polls": len(polls),
                "poll_ms_mean": mean_poll,
                "poll_ms_p95": p95_poll,
                "poll_ms_max": max_poll,
                "sampler_cpu_time_ms": cpu_time * 1000.0,
                "sampler_cpu_fraction": cpu_fraction,
                "limits": {
                    "poll_ms_max": MAX_POLL_MS,
                    "cpu_fraction_max": MAX_CPU_FRACTION,
                },
            },
            "warnings": warnings,
        }

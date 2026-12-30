"""Client-machine system sampler — unified Stufe A + DS hardening module.

One module, one sampler thread, one interval.  Scope is explicit: the sampler
reads the *client* machine's /proc (loadavg, CPU, memory/swap, diskstats, ZFS
arcstats) and, where readable locally, zram and nvidia-smi per-GPU data.  When
client != server those values describe the client, never the server; server
GPU/power/ARC warmth requires a server-adapter field.

Pure parsers (``parse_*``) are unit-testable offline with synthetic text.
``SystemSampler`` runs one background thread (default interval 1.0 s), tags
snapshots with the current phase, and returns an aggregate summary from
``stop()``.  Every snapshot carries its own monotonic window timestamp ``ts``;
CPU% and IO MB/s are computed from consecutive snapshot deltas, so a single
snapshot yields None for those (honest, not zero).

PCIe tx/rx counters are not exposed by ``nvidia-smi --query-gpu`` and stay the
explicit placeholder ``not supplied``.  zram reports the compressed footprint
(``compr_data_size`` from mm_stat), not the logical ``orig_data_size``.

Overhead boundary (recorded in the summary, warned when exceeded):
  * poll max <= 100 ms and <= half the sample interval;
  * sampler thread CPU <= 1 % of run wall time;
  * one nvidia-smi subprocess per poll with a 2 s timeout, no file writes.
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

ARCSTATS_PATHS = (
    Path("/proc/spl/kstat/zfs/arcstats"),
    Path("/sys/kernel/debug/spl/kstat/zfs/arcstats"),
)
MAX_POLL_MS = 100.0
MAX_CPU_FRACTION = 0.01
EXCLUDED_BLOCK_PREFIXES = ("loop", "ram", "zram", "sr", "fd", "mqueue", "nbd")


# --------------------------------------------------------------------------- #
# Pure parsers (synthetic-text testable)
# --------------------------------------------------------------------------- #
def parse_loadavg(text: str) -> dict:
    parts = text.split()
    try:
        return {"loadavg_1m": float(parts[0]),
                "loadavg_5m": float(parts[1]),
                "loadavg_15m": float(parts[2])}
    except (IndexError, ValueError):
        return {}


def parse_cpu_stat(text: str) -> dict | None:
    """First ``cpu`` line of /proc/stat -> cumulative jiffies dict."""
    for line in text.splitlines():
        if line.startswith("cpu "):
            vals = [int(v) for v in line.split()[1:]]
            if len(vals) >= 4:
                return {"idle": vals[3] + (vals[4] if len(vals) > 4 else 0),
                        "total": sum(vals)}
            return None
    return None


def parse_meminfo(text: str) -> dict:
    vals: dict[str, int] = {}
    for line in text.splitlines():
        if ":" not in line:
            continue
        k, _, rest = line.partition(":")
        try:
            vals[k.strip()] = int(rest.split()[0]) * 1024  # kB -> bytes
        except (IndexError, ValueError):
            continue
    out: dict = {}
    if "MemTotal" in vals and "MemAvailable" in vals:
        out["mem_total_bytes"] = vals["MemTotal"]
        out["mem_free_bytes"] = vals.get("MemFree")
        out["mem_used_bytes"] = vals["MemTotal"] - vals["MemAvailable"]
        out["mem_available_bytes"] = vals["MemAvailable"]
    elif "MemTotal" in vals:
        out["mem_total_bytes"] = vals["MemTotal"]
        out["mem_free_bytes"] = vals.get("MemFree")
    if "SwapTotal" in vals:
        out["swap_total_bytes"] = vals["SwapTotal"]
        out["swap_used_bytes"] = vals["SwapTotal"] - vals.get("SwapFree", 0)
    return out


def parse_diskstats(text: str, devices: set[str] | None = None) -> dict:
    """Sum read/write sectors over real block devices.

    Without ``devices`` (pure parser default) names starting with loop/ram/
    zram/sr/fd/mqueue/nbd are skipped; ``snapshot`` passes the whole-device
    names from /sys/block so partitions are never double-counted.
    """
    read_sectors = write_sectors = 0
    for line in text.splitlines():
        parts = line.split()
        if len(parts) < 10:  # need through sectors_written (index 9)
            continue
        name = parts[2]
        if devices is not None:
            if name not in devices:
                continue
        elif name.startswith(EXCLUDED_BLOCK_PREFIXES):
            continue
        try:
            read_sectors += int(parts[5])
            write_sectors += int(parts[9])
        except ValueError:
            continue
    return {"io_read_bytes": read_sectors * 512,
            "io_write_bytes": write_sectors * 512}


def parse_arcstats(text: str) -> dict:
    """ZFS arcstats kstat text -> size/hits/misses (bytes / counts)."""
    vals: dict[str, float] = {}
    for line in text.splitlines():
        parts = line.split()
        if len(parts) >= 3 and parts[0] in ("size", "hits", "misses"):
            try:
                vals[parts[0]] = float(parts[2])
            except ValueError:
                continue
        elif len(parts) == 2:
            try:
                vals[parts[0]] = float(parts[1])
            except ValueError:
                continue
    out: dict = {}
    if "size" in vals:
        out["arc_size_bytes"] = vals["size"]
    if "hits" in vals and "misses" in vals:
        out["arc_hits"] = vals["hits"]
        out["arc_misses"] = vals["misses"]
    return out


# --------------------------------------------------------------------------- #
# Snapshot collection
# --------------------------------------------------------------------------- #
def _read(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None


def _block_devices() -> set[str] | None:
    try:
        names = {entry.name for entry in Path("/sys/block").iterdir()}
    except OSError:
        return None
    if not names:
        return None
    return {n for n in names if not n.startswith(EXCLUDED_BLOCK_PREFIXES)}


def _zram_compr_bytes() -> tuple[int | None, bool]:
    """Compressed zram footprint (mm_stat compr_data_size), device present."""
    try:
        devices = sorted(Path("/sys/block").glob("zram*"))
    except OSError:
        devices = []
    if not devices:
        return None, False
    total = 0
    found = False
    for dev in devices:
        text = _read(dev / "mm_stat") or ""
        parts = text.split()
        try:
            if len(parts) >= 2:
                total += int(parts[1])  # compr_data_size (compressed)
                found = True
            elif len(parts) == 1:
                total += int(parts[0])  # orig_data_size fallback
                found = True
        except ValueError:
            continue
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


def snapshot(proc: Path = Path("/proc"), *, sample_gpu: bool = True,
             sample_zram: bool = True) -> dict:
    """One instantaneous client snapshot with its own window timestamp ``ts``.

    Missing sources are absent keys (never guessed); ``ts`` is monotonic and
    is the timestamp used by delta metrics (CPU%, IO MB/s) between snapshots.
    """
    snap: dict[str, Any] = {"ts": time.monotonic()}
    if (t := _read(proc / "loadavg")):
        snap.update(parse_loadavg(t))
    if (t := _read(proc / "stat")):
        if (c := parse_cpu_stat(t)):
            snap["cpu"] = c
    if (t := _read(proc / "meminfo")):
        snap.update(parse_meminfo(t))
    if (t := _read(proc / "diskstats")):
        devices = _block_devices() if Path(proc) == Path("/proc") else None
        snap.update(parse_diskstats(t, devices))
    for p in ARCSTATS_PATHS:
        if (t := _read(p)):
            snap.update(parse_arcstats(t))
            snap["arc_present"] = True
            break
    else:
        snap["arc_present"] = False
    if sample_zram:
        zram, present = _zram_compr_bytes()
        snap["zram_present"] = present
        if zram is not None:
            snap["zram_compr_bytes"] = zram
    if sample_gpu:
        nv = _nvidia_smi()
        snap["nvidia_available"] = nv["available"]
        snap["gpus"] = nv["gpus"]
        if not nv["available"]:
            snap["nvidia_error"] = nv.get("error")
    return snap


# --------------------------------------------------------------------------- #
# Pure summary
# --------------------------------------------------------------------------- #
def _mean(vals: list) -> float | None:
    vals = [v for v in vals if isinstance(v, (int, float))
            and not isinstance(v, bool)]
    return sum(vals) / len(vals) if vals else None


def _stats(vals: list) -> dict:
    xs = [float(v) for v in vals if isinstance(v, (int, float))
          and not isinstance(v, bool)]
    if not xs:
        return {"mean": None, "min": None, "max": None, "n": 0}
    return {"mean": sum(xs) / len(xs), "min": min(xs), "max": max(xs),
            "n": len(xs)}


def _delta_stats(snaps: list[dict], key: str) -> dict:
    vals = []
    for a, b in zip(snaps, snaps[1:]):
        ts_a, ts_b = a.get("ts"), b.get("ts")
        if not isinstance(ts_a, (int, float)) or not isinstance(ts_b, (int, float)):
            continue
        dt = ts_b - ts_a
        if dt <= 0:
            continue
        va, vb = a.get(key), b.get(key)
        if isinstance(va, (int, float)) and isinstance(vb, (int, float)):
            vals.append((vb - va) / dt / 1e6)
    return _stats(vals)


def summarise(snaps: list[dict]) -> dict:
    """Aggregate snapshots into legacy flattened fields + extended stats.

    CPU% and IO MB/s are interval deltas between consecutive snapshots using
    each snapshot's own ``ts``; a single snapshot yields None for those
    (honest, not zero).  ``missing`` maps a field/group to an explicit reason.
    """
    snaps = list(snaps or [])
    missing: dict[str, str] = {}
    if not snaps:
        return {
            "samples": 0, "scope": "client_machine", "enabled": True,
            "loadavg_1m": None, "loadavg_5m": None, "loadavg_15m": None,
            "cpu_pct_mean": None, "mem_free_bytes_mean": None,
            "mem_used_bytes_mean": None, "swap_used_bytes_mean": None,
            "arc_size_bytes_mean": None, "io_read_mbps_mean": None,
            "io_write_mbps_mean": None,
            "gpu": {"status": "n/a (client≠server)", "util_pct": None,
                    "power_draw_w": None, "clocks_sm_mhz": None},
            "pcie": {"status": "n/a (eGPU/TB)", "topology": None,
                     "tx_mbps": None, "rx_mbps": None},
            "fields": {}, "per_phase": {}, "gpus": {},
            "missing": {"all": "no snapshots collected"},
        }

    cpu_pcts: list[float] = []
    io_r: list[float] = []
    io_w: list[float] = []
    for a, b in zip(snaps, snaps[1:]):
        ts_a, ts_b = a.get("ts"), b.get("ts")
        if not isinstance(ts_a, (int, float)) or not isinstance(ts_b, (int, float)):
            continue
        dt = ts_b - ts_a
        if dt <= 0:
            continue
        if a.get("cpu") and b.get("cpu"):
            tot = b["cpu"]["total"] - a["cpu"]["total"]
            idle = b["cpu"]["idle"] - a["cpu"]["idle"]
            if tot > 0:
                cpu_pcts.append(100.0 * (1.0 - idle / tot))
        if "io_read_bytes" in a and "io_read_bytes" in b:
            io_r.append((b["io_read_bytes"] - a["io_read_bytes"]) / dt / 1e6)
            io_w.append((b["io_write_bytes"] - a["io_write_bytes"]) / dt / 1e6)

    if not any("loadavg_1m" in s for s in snaps):
        missing["loadavg"] = "loadavg unavailable"
    if not cpu_pcts:
        missing["cpu"] = "need >=2 snapshots for CPU% delta"
    if not any("mem_used_bytes" in s for s in snaps):
        missing["mem"] = "meminfo unavailable"
    if not any("swap_used_bytes" in s for s in snaps):
        missing["swap"] = "swap info unavailable"
    if not any(s.get("arc_present") for s in snaps):
        missing["arc"] = "no ZFS arcstats on client host"
    if not any(s.get("zram_present") for s in snaps):
        missing["zram"] = "no zram device on client host"
    if not io_r:
        missing["io"] = "need >=2 snapshots with diskstats for IO delta"
    if not any(s.get("nvidia_available") for s in snaps):
        err = next((s.get("nvidia_error") for s in snaps
                    if s.get("nvidia_error")), "nvidia-smi unavailable")
        missing["nvidia_smi"] = f"nvidia-smi unavailable ({err})"
    missing.setdefault(
        "pcie_tx_rx",
        "nvidia-smi --query-gpu exposes no PCIe tx/rx counters")

    def gib(v):
        return v / 2**30 if isinstance(v, (int, float)) else None

    def key_series(fn, key):
        return [fn(s.get(key)) if fn else s.get(key) for s in snaps]

    fields = {
        "load1": _stats(key_series(None, "loadavg_1m")),
        "cpu_pct": _stats(cpu_pcts),
        "mem_free_gib": _stats(key_series(gib, "mem_free_bytes")),
        "mem_used_gib": _stats(key_series(gib, "mem_used_bytes")),
        "swap_used_gib": _stats(key_series(gib, "swap_used_bytes")),
        "zram_compr_gib": _stats(key_series(gib, "zram_compr_bytes")),
        "arc_gib": _stats(key_series(gib, "arc_size_bytes")),
        "io_read_mb_s": _stats(io_r),
        "io_write_mb_s": _stats(io_w),
    }

    per_phase: dict[str, dict] = {}
    phases = []
    for s in snaps:
        ph = s.get("phase", "run")
        if ph not in phases:
            phases.append(ph)
    for ph in phases:
        ps = [s for s in snaps if s.get("phase", "run") == ph]
        d_cpu = _delta_stats(ps, "__cpu_pct")
        # CPU delta needs special handling (cpu is a dict); recompute for phase
        phase_cpu = []
        for a, b in zip(ps, ps[1:]):
            if a.get("cpu") and b.get("cpu"):
                tot = b["cpu"]["total"] - a["cpu"]["total"]
                idle = b["cpu"]["idle"] - a["cpu"]["idle"]
                if tot > 0:
                    phase_cpu.append(100.0 * (1.0 - idle / tot))
        per_phase[ph] = {
            "samples": len(ps),
            "load1": _stats([s.get("loadavg_1m") for s in ps]),
            "cpu_pct": _stats(phase_cpu),
            "mem_free_gib": _stats([gib(s.get("mem_free_bytes")) for s in ps]),
            "mem_used_gib": _stats([gib(s.get("mem_used_bytes")) for s in ps]),
            "swap_used_gib": _stats([gib(s.get("swap_used_bytes")) for s in ps]),
            "zram_compr_gib": _stats([gib(s.get("zram_compr_bytes")) for s in ps]),
            "arc_gib": _stats([gib(s.get("arc_size_bytes")) for s in ps]),
            "io_read_mb_s": _delta_stats(ps, "io_read_bytes"),
            "io_write_mb_s": _delta_stats(ps, "io_write_bytes"),
        }

    gpu_groups: dict[str, list[dict]] = {}
    for s in snaps:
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

    if gpus:
        gpu_legacy = {"status": "client_local", "util_pct": None,
                      "power_draw_w": None, "clocks_sm_mhz": None,
                      "per_gpu": gpus}
        pcie_legacy = {"status": "client_local", "topology": None,
                       "tx_mbps": None, "rx_mbps": None}
    else:
        gpu_legacy = {"status": "n/a (client≠server)", "util_pct": None,
                      "power_draw_w": None, "clocks_sm_mhz": None}
        pcie_legacy = {"status": "n/a (eGPU/TB)", "topology": None,
                       "tx_mbps": None, "rx_mbps": None}

    return {
        "samples": len(snaps),
        "scope": "client_machine",
        "enabled": True,
        "loadavg_1m": _mean([s.get("loadavg_1m") for s in snaps]),
        "loadavg_5m": _mean([s.get("loadavg_5m") for s in snaps]),
        "loadavg_15m": _mean([s.get("loadavg_15m") for s in snaps]),
        "cpu_pct_mean": _mean(cpu_pcts),
        "mem_free_bytes_mean": _mean([s.get("mem_free_bytes") for s in snaps]),
        "mem_used_bytes_mean": _mean([s.get("mem_used_bytes") for s in snaps]),
        "swap_used_bytes_mean": _mean([s.get("swap_used_bytes") for s in snaps]),
        "arc_size_bytes_mean": _mean([s.get("arc_size_bytes") for s in snaps]),
        "io_read_mbps_mean": _mean(io_r),
        "io_write_mbps_mean": _mean(io_w),
        "gpu": gpu_legacy,
        "pcie": pcie_legacy,
        "fields": fields,
        "per_phase": per_phase,
        "gpus": gpus,
        "missing": missing,
    }


class SystemSampler:
    """Single background sampler: immediate snapshot, then one per interval.

    ``stop()`` takes a final snapshot and returns the summary.  Safe for very
    short runs (summary still has the first snapshot).  ``set_phase`` tags
    subsequent snapshots and computes per-phase means without extra threads.
    The cached ``_summary`` is invalidated on ``start()``, on every new
    snapshot and on a phase change; a second ``stop()`` after a phase change
    or restart therefore never returns a stale first summary.
    """

    def __init__(self, interval: float = 1.0,
                 proc: Path = Path("/proc"), *,
                 enabled: bool = True, sample_gpu: bool = True):
        self.interval = max(0.1, float(interval))
        self.proc = proc
        self.enabled = bool(enabled)
        self.sample_gpu = sample_gpu
        self._snaps: list[dict] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._phase = "run"
        self._poll_ms: list[float] = []
        self._thread_cpu_s = 0.0
        self._wall_t0 = 0.0
        self._started_at: str | None = None
        self._summary: dict | None = None
        self._dirty: bool = True

    def start(self) -> "SystemSampler":
        if not self.enabled:
            return self
        self._wall_t0 = time.perf_counter()
        self._started_at = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        self._summary = None
        self._dirty = True
        self._snaps = []
        self._poll_ms = []
        self._thread_cpu_s = 0.0
        self._stop.clear()
        self._take_snapshot()
        self._thread = threading.Thread(target=self._loop, name="bb-sysmetrics",
                                        daemon=True)
        self._thread.start()
        return self

    def set_phase(self, phase: str) -> None:
        phase = str(phase)
        if phase != self._phase:
            self._phase = phase
            self._dirty = True

    def _take_snapshot(self) -> None:
        t_poll = time.perf_counter()
        t_cpu = time.thread_time()
        try:
            snap = snapshot(self.proc, sample_gpu=self.sample_gpu)
        except Exception as e:  # sampler must never break the run
            snap = {"ts": time.monotonic(), "phase": self._phase,
                    "nvidia_error": f"{type(e).__name__}: {e}"}
        snap["phase"] = self._phase
        self._snaps.append(snap)
        self._dirty = True
        self._poll_ms.append((time.perf_counter() - t_poll) * 1000.0)
        self._thread_cpu_s += time.thread_time() - t_cpu

    def _loop(self) -> None:
        while not self._stop.wait(self.interval):
            self._take_snapshot()

    def summary(self) -> dict:
        if not self.enabled:
            return {"enabled": False, "samples": 0, "fields": {},
                    "per_phase": {}, "gpus": {}, "missing": {},
                    "overhead": {"polls": 0}, "warnings": [],
                    "scope": "client_machine"}
        if self._summary is not None and not self._dirty:
            return self._summary
        if self._thread is not None:
            self._stop.set()
            self._thread.join(timeout=max(3.0, self.interval * 3))
            self._thread = None
        self._take_snapshot()
        duration = (time.perf_counter() - self._wall_t0) if self._wall_t0 else 0.0
        base = summarise(self._snaps)
        polls = sorted(self._poll_ms)
        mean_poll = (sum(polls) / len(polls)) if polls else 0.0
        max_poll = polls[-1] if polls else 0.0
        p95_poll = (polls[min(len(polls) - 1, int(len(polls) * 0.95))]
                    if polls else 0.0)
        cpu_fraction = (self._thread_cpu_s / duration) if duration > 0 else 0.0
        warnings = []
        if max_poll > MAX_POLL_MS:
            warnings.append(
                f"sampler poll max {max_poll:.1f} ms > {MAX_POLL_MS:.0f} ms limit")
        if max_poll > self.interval * 500.0:
            warnings.append(
                f"sampler poll max {max_poll:.1f} ms > half interval "
                f"{self.interval * 500.0:.0f} ms")
        if cpu_fraction > MAX_CPU_FRACTION:
            warnings.append(
                f"sampler CPU fraction {cpu_fraction * 100:.2f}% > "
                f"{MAX_CPU_FRACTION * 100:.1f}% limit")
        base.update({
            "started_at": self._started_at,
            "interval_s": self.interval,
            "duration_s": duration,
            "overhead": {
                "polls": len(polls),
                "poll_ms_mean": mean_poll,
                "poll_ms_p95": p95_poll,
                "poll_ms_max": max_poll,
                "sampler_cpu_time_ms": self._thread_cpu_s * 1000.0,
                "sampler_cpu_fraction": cpu_fraction,
                "limits": {"poll_ms_max": MAX_POLL_MS,
                           "cpu_fraction_max": MAX_CPU_FRACTION},
            },
            "warnings": warnings,
        })
        self._summary = base
        self._dirty = False
        return base

    def stop(self) -> dict:
        self._stop.set()
        summary = self.summary()
        return summary

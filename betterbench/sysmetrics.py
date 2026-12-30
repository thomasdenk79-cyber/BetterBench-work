"""Client-machine system sampler (Stufe A, priority (1)).

Scope is explicit and limited: the sampler reads the *client* machine's
/proc (loadavg, CPU, memory/swap, diskstats) and, when present on the
client, ZFS arcstats.  BetterBench is an HTTP client, so when client !=
server these numbers describe the client, not the server.  GPU util /
power / clocks and PCIe throughput are therefore never sampled here and
are reported as ``n/a (client≠server)`` / ``n/a (eGPU/TB)``; a server
sampler is Stufe B work.

All parsers are pure functions over text so they are unit-testable
offline; ``SystemSampler`` only reads the real files in a background
thread and aggregates means.
"""
from __future__ import annotations

import threading
import time
from pathlib import Path

ARCSTATS_PATHS = (
    Path("/proc/spl/kstat/zfs/arcstats"),
    Path("/sys/kernel/debug/spl/kstat/zfs/arcstats"),
)


def parse_loadavg(text: str) -> dict:
    parts = text.split()
    try:
        return {"loadavg_1m": float(parts[0]), "loadavg_5m": float(parts[1]),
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


def parse_diskstats(text: str) -> dict:
    """Sum read/write sectors over real block devices (skip loop/ram)."""
    read_sectors = write_sectors = 0
    for line in text.splitlines():
        parts = line.split()
        if len(parts) < 10:  # need through sectors_written (index 9)
            continue
        name = parts[2]
        if name.startswith(("loop", "ram")):
            continue
        try:
            read_sectors += int(parts[5])
            write_sectors += int(parts[9])
        except ValueError:
            continue
    return {"io_read_bytes": read_sectors * 512,
            "io_write_bytes": write_sectors * 512}


def parse_arcstats(text: str) -> dict:
    """ZFS arcstats kstat text -> size/hits/misses (bytes / counts).

    The kstat format is ``name value`` lines (after a header).  Only the
    fields BetterBench reports are extracted; anything absent stays None.
    """
    vals: dict[str, float] = {}
    for line in text.splitlines():
        parts = line.split()
        if len(parts) == 2:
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


def _read(path: Path) -> str | None:
    try:
        return path.read_text(errors="replace")
    except OSError:
        return None


def snapshot(proc: Path = Path("/proc")) -> dict:
    """One instantaneous client snapshot; missing sources are absent keys."""
    snap: dict = {"ts": time.monotonic()}
    if (t := _read(proc / "loadavg")):
        snap.update(parse_loadavg(t))
    if (t := _read(proc / "stat")):
        if (c := parse_cpu_stat(t)):
            snap["cpu"] = c
    if (t := _read(proc / "meminfo")):
        snap.update(parse_meminfo(t))
    if (t := _read(proc / "diskstats")):
        snap.update(parse_diskstats(t))
    for p in ARCSTATS_PATHS:
        if (t := _read(p)):
            snap.update(parse_arcstats(t))
            snap["arc_present"] = True
            break
    else:
        snap["arc_present"] = False
    return snap


def _mean(vals: list) -> float | None:
    vals = [v for v in vals if v is not None]
    return sum(vals) / len(vals) if vals else None


def summarise(snaps: list[dict]) -> dict:
    """Mean system metrics over snapshots.  CPU% and IO MB/s are interval
    deltas between consecutive snapshots, so a single snapshot yields
    None for those (honest, not zero)."""
    if not snaps:
        return {"samples": 0, "scope": "client_machine",
                "gpu": {"status": "n/a (client≠server)"},
                "pcie": {"status": "n/a (eGPU/TB)", "topology": None},
                "missing": ["loadavg", "cpu", "mem", "swap", "arc", "io"]}
    cpu_pcts: list[float] = []
    io_r: list[float] = []
    io_w: list[float] = []
    for a, b in zip(snaps, snaps[1:]):
        dt = b.get("ts", 0) - a.get("ts", 0)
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
    missing = []
    if not any("loadavg_1m" in s for s in snaps):
        missing.append("loadavg")
    if not cpu_pcts:
        missing.append("cpu")
    if not any("mem_used_bytes" in s for s in snaps):
        missing.append("mem")
    if not any("swap_used_bytes" in s for s in snaps):
        missing.append("swap")
    if not any(s.get("arc_present") for s in snaps):
        missing.append("arc")
    if not io_r:
        missing.append("io")
    return {
        "samples": len(snaps),
        "scope": "client_machine",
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
        "gpu": {"status": "n/a (client≠server)", "util_pct": None,
                "power_draw_w": None, "clocks_sm_mhz": None},
        "pcie": {"status": "n/a (eGPU/TB)", "topology": None,
                 "tx_mbps": None, "rx_mbps": None},
        "missing": missing,
    }


class SystemSampler:
    """Background sampler: immediate snapshot, then one per ``interval``.

    ``stop()`` takes a final snapshot and returns the summary.  Safe to
    use for very short runs (summary still has the first snapshot).
    """

    def __init__(self, interval: float = 0.5, proc: Path = Path("/proc")):
        self.interval = interval
        self.proc = proc
        self._snaps: list[dict] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> "SystemSampler":
        self._snaps = [snapshot(self.proc)]
        self._stop.clear()

        def _loop():
            while not self._stop.wait(self.interval):
                self._snaps.append(snapshot(self.proc))

        self._thread = threading.Thread(target=_loop, daemon=True)
        self._thread.start()
        return self

    def stop(self) -> dict:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2)
        self._snaps.append(snapshot(self.proc))
        return summarise(self._snaps)

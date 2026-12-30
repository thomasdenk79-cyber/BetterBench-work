"""Run fingerprint for reproducibility (plan §6.5).

Hardware is deliberately not detected: BetterBench usually runs on a different
machine from the inference server, so local CPU/GPU/memory would describe the
client, not the server. Record server hardware with ``--note`` instead.
Whatever the fingerprint does carry (host, os, python) is client-local and is
labelled as such with ``hardware_source: "client_local"`` so no reader can
mistake it for server-side provenance.
"""
from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import time
from pathlib import Path
from typing import Any


def fingerprint(endpoint: str, model: str, extra: dict | None = None) -> dict[str, Any]:
    fp = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "host": platform.node(),
        "os": platform.platform(),
        "python": platform.python_version(),
        "endpoint": endpoint,
        "model": model,
        # Everything above describes the machine BetterBench ran ON, not the
        # machine that served the tokens. Say so in the data, not only in docs.
        "hardware_source": "client_local",
        "revision": git_revision(),
    }
    if extra:
        # Never let caller-supplied metadata shadow a measured fact: --note
        # host=whatever must not overwrite the real host this ran on.
        clash = sorted(set(extra) & set(fp))
        if clash:
            raise ValueError(f"metadata keys collide with the environment "
                             f"fingerprint: {', '.join(clash)}")
        fp.update(extra)
    return fp


def machine_block(cfg: dict | None = None, notes: dict | None = None) -> dict:
    """Machine/setup block for ``--report-detail=full`` only.

    Describes the machine BetterBench ran on (client), labelled as such.
    Fields that cannot be read locally (RAM MT/s, scheduler, basalt-bench
    version/commit, GPU topology) are None and listed under ``missing`` —
    they are supplied via ``--note basalt_bench_version=…`` /
    ``--note gpu_topology=…`` or not at all.  Server GPU/power are never
    read here (client != server).
    """
    notes = notes or {}
    cfg = cfg or {}
    missing: list[str] = []
    try:
        uname = platform.uname()
        uname_s = " ".join(x for x in (uname.system, uname.node, uname.release,
                                       uname.version, uname.machine) if x)
        kernel = uname.release
    except Exception:
        uname_s, kernel = None, None
    os_name = None
    try:
        for line in Path("/etc/os-release").read_text().splitlines():
            if line.startswith("PRETTY_NAME="):
                os_name = line.split("=", 1)[1].strip().strip('"')
                break
    except OSError:
        pass
    cpu_model = ram_total = None
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name") and not cpu_model:
                cpu_model = line.split(":", 1)[1].strip()
    except OSError:
        pass
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemTotal:"):
                ram_total = int(line.split()[1]) * 1024
                break
    except (OSError, ValueError, IndexError):
        pass
    virt = None
    try:
        product = Path("/sys/class/dmi/id/product_name").read_text().strip()
        if any(k in product for k in ("VMware", "KVM", "VirtualBox",
                                      "QEMU", "Microsoft")):
            virt = f"VM ({product})"
        else:
            virt = "unknown (DMI product: %s)" % product
    except OSError:
        virt = "unknown (no DMI)"
    block = {
        "scope": "client_machine",
        "uname": uname_s,
        "kernel": kernel,
        "os": os_name or platform.platform(),
        "cpu_model": cpu_model,
        "ram_total_bytes": ram_total,
        "ram_mt_s": None,
        "scheduler": None,
        "virtualization": virt,
        "gpu_topology": notes.get("gpu_topology"),
        "betterbench_version": None,   # filled by the CLI
        "betterbench_commit": None,    # filled by the CLI
        "basalt_bench_version": notes.get("basalt_bench_version"),
        "basalt_bench_commit": notes.get("basalt_bench_commit"),
        "pool_workers": (cfg.get("concurrency_levels")
                         if isinstance(cfg, dict) else None),
    }
    for key, label in (("ram_mt_s", "ram_mt_s"), ("scheduler", "scheduler"),
                       ("gpu_topology", "gpu_topology"),
                       ("basalt_bench_version", "basalt_bench_version"),
                       ("basalt_bench_commit", "basalt_bench_commit")):
        if block[key] is None:
            missing.append(label)
    block["missing"] = missing
    return block


def content_hash(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True,
                                     default=str).encode()).hexdigest()[:16]


def git_revision() -> str | None:
    """The git commit this package tree sits on, or None (reported, never
    guessed). A wheel install has no .git — None is the honest answer there,
    and the report warns about it instead of staying silent. The revision is
    reported only when this imported package file is actually tracked by
    that repository; an enclosing unrelated checkout must not claim it."""
    try:
        here = Path(__file__).resolve().parent
        top_out = subprocess.run(
            ["git", "-C", str(here), "rev-parse", "--show-toplevel"],
            capture_output=True, text=True, timeout=5)
        if top_out.returncode != 0:
            return None
        top = Path(top_out.stdout.strip()).resolve()
        rel = Path(__file__).resolve().relative_to(top)
        tracked = subprocess.run(
            ["git", "-C", str(top), "ls-files", "--error-unmatch", "--",
             str(rel)],
            capture_output=True, text=True, timeout=5)
        if tracked.returncode != 0:
            return None
        out = subprocess.run(["git", "-C", str(top), "rev-parse", "HEAD"],
                             capture_output=True, text=True, timeout=5)
        rev = out.stdout.strip() if out.returncode == 0 else ""
        if not rev:
            return None
        # Uncommitted changes are not the recorded commit: mark the tree dirty
        # instead of silently attributing a modified tree to the clean SHA.
        dirty = subprocess.run(
            ["git", "-C", str(top), "status", "--porcelain", "--",
             "betterbench", "config", "tests", "tools", "pyproject.toml"],
            capture_output=True, text=True, timeout=5)
        if dirty.returncode != 0:
            return None
        if dirty.stdout.strip():
            rev += "-dirty"
        return rev
    except Exception:
        return None


def corpus_content_hash(corpus: dict, synthetic: dict | None = None) -> str:
    """Full 64-hex SHA-256 over the corpus and optional synthetic descriptors.

    Every loaded prompt object (messages, caps, buckets) is canonically
    serialized. ``synthetic`` is a stable, versioned descriptor of the prompt
    generators actually selected by the run; it deliberately excludes random
    nonces and server-generated replies. Omitting it preserves the legacy
    corpus-only digest byte-for-byte.

    Schema-3 compatibility: old envelopes remain valid and renderable. Hashes
    from old synthetic-phase runs were corpus-only, however, and are not directly
    comparable with new hashes that include synthetic descriptors.
    """
    corpus_payload = {c: [p.__dict__ if hasattr(p, "__dict__") else p
                          for p in ps] for c, ps in sorted(corpus.items())}
    payload = corpus_payload if synthetic is None else {
        "corpus": corpus_payload,
        "synthetic": synthetic,
    }
    canon = json.dumps(payload, sort_keys=True, default=str, ensure_ascii=False)
    return hashlib.sha256(canon.encode("utf-8")).hexdigest()

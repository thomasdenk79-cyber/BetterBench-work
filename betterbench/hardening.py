"""Hardening report sections: detail grades, cold/warm split, core table.

Renders the owner report pattern (§1 setup/machine block, §2 system state per
cell, §3 cold/warm structure with warm headline, §4 core table, §5 details,
§6 honesty box) and defines the cold/warm and engine-field semantics.

Detail grades:
  * ``compact``  -- §4 core table rows + one info line pointing at the full report.
  * ``standard`` -- §3 + §4 + §6.
  * ``full``     -- §1 ... §6 (plus native BetterBench sections in report.py).

Every value that a client cannot observe stays the literal ``not supplied``
(German label in the concept: "nicht geliefert") -- never zero, never guessed.
"""
from __future__ import annotations

from typing import Any

from .engine_fields import ALIASES, MISSING, summarize_engine_fields

DETAILS = ("full", "standard", "compact")

COLD_WARM_DEFINITION = {
    "cold": (
        "engine load + first prefill (before warmup); reported on its own line "
        "and never used for the warm comparison"),
    "warm": (
        "headline; measured only after at least 2 warmup passes per category "
        "(decode) and 2 prefill warmup passes; client preconditions are "
        "checkable, server ARC/pagecache warmth requires a server-adapter "
        "verification"),
}


def normalize_detail(detail: str | None) -> str:
    d = (detail or "full").strip().lower()
    if d not in DETAILS:
        raise ValueError(f"report detail must be one of {', '.join(DETAILS)}; "
                         f"got {detail!r}")
    return d


def _num(v) -> float | None:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    return float(v)


def _fmt(v, digits: int = 1, unit: str = "") -> str:
    x = _num(v)
    return f"{x:.{digits}f}{unit}" if x is not None else MISSING


def _fmt_or_dash(v, digits: int = 1, unit: str = "") -> str:
    x = _num(v)
    return f"{x:.{digits}f}{unit}" if x is not None else "—"


def _warm_hits(results: dict) -> dict[str, int]:
    """Prefix-cache hit counts per phase (independent of report import)."""
    out: dict[str, int] = {}

    def add(phase: str, n: int) -> None:
        out[phase] = out.get(phase, 0) + n

    for recs in (results.get("single_stream") or {}).values():
        add("single_stream", sum(1 for r in recs if r.get("cached_tokens")))
    add("prefill", sum(
        1 for d in results.get("prefill") or []
        for c in d.get("cached_tokens") or [] if c))
    conc = 0
    for row in results.get("concurrency") or []:
        if "replay_ttft_ms" in row:
            conc += sum(1 for c in row.get("seed_cached_tokens") or [] if c)
        else:
            conc += sum(1 for c in row.get("cached_tokens") or [] if c)
    add("concurrency", conc)
    return out


def _server_value(results: dict, key: str):
    adapter = results.get("server_adapter")
    if isinstance(adapter, dict) and key in adapter:
        return adapter.get(key)
    mach = results.get("machine")
    if isinstance(mach, dict):
        srv = mach.get("server")
        if isinstance(srv, dict):
            vals = srv.get("values") or {}
            if key in vals and vals.get(key) not in (None, "", MISSING):
                return vals.get(key)
    notes = (results.get("env") or {}).get("notes") or {}
    if key in notes:
        return notes.get(key)
    if f"server_{key}" in notes:
        return notes.get(f"server_{key}")
    return None


def _truthy(v) -> bool | None:
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        return bool(v)
    if isinstance(v, str):
        s = v.strip().lower()
        if s in ("1", "true", "yes", "y", "ok", "verified", "warm"):
            return True
        if s in ("0", "false", "no", "n", "cold", "unverified"):
            return False
    return None


def build_cold_block(results: dict) -> dict:
    """Explicit cold block: engine load (adapter only) + first prefill row."""
    first_prefill = []
    for d in results.get("prefill") or []:
        if d.get("skipped"):
            continue
        cold = d.get("cold_first")
        if isinstance(cold, dict) and cold:
            entry = {
                "target_depth": d.get("target_depth"),
                "prompt_tokens": cold.get("prompt_tokens"),
                "ttft_ms": cold.get("ttft_ms"),
                "pp_tps": cold.get("pp_tps"),
                "cached_share": cold.get("cached_share"),
                "source": "first request per depth before warmup",
            }
            if isinstance(cold.get("timings"), dict):
                entry["timings"] = dict(cold["timings"])
            first_prefill.append(entry)
    load_s = _server_value(results, "load_s")
    existing = results.get("cold") if isinstance(results.get("cold"), dict) else {}
    block = {
        "definition": COLD_WARM_DEFINITION["cold"],
        "load_s": load_s if load_s is not None else MISSING,
        "load_s_source": ("server_adapter" if load_s is not None
                          else MISSING),
        "first_prefill": first_prefill,
        "first_prefill_status": ("reported" if first_prefill else MISSING),
    }
    if existing.get("single_stream"):
        block["single_stream"] = existing["single_stream"]
        block["warmup_per_category"] = (
            existing.get("warmup_per_category")
            if existing.get("warmup_per_category") is not None
            else (results.get("config") or {}).get("warmup"))
    return block


def analyze_cold_warm(results: dict) -> dict:
    """Classify warm readiness/verification and contamination reasons."""
    cfg = results.get("config") or {}
    hits = _warm_hits(results)
    reasons: list[str] = []
    contaminated_reasons: list[str] = []
    preconditions: dict[str, dict] = {}

    if results.get("single_stream"):
        warmup = cfg.get("warmup")
        ok_n = isinstance(warmup, int) and warmup >= 2
        preconditions["single_stream"] = {
            "warmup": warmup, "required_warmup": 2, "met": ok_n,
        }
        if not ok_n:
            msg = (f"single_stream warmup={warmup!r} < 2 "
                   "(warm precondition missing)")
            reasons.append(msg)
            contaminated_reasons.append(msg)
        if cfg.get("unique_nonce") is True and hits.get("single_stream", 0):
            msg = (f"{hits['single_stream']} single_stream requests served "
                   "from prefix cache despite unique_nonce")
            reasons.append(msg)
            contaminated_reasons.append(msg)

    if results.get("prefill"):
        pw = cfg.get("prefill_warmup")
        ok_n = isinstance(pw, int) and pw >= 2
        preconditions["prefill"] = {
            "prefill_warmup": pw, "required_warmup": 2, "met": ok_n,
        }
        if not ok_n:
            msg = (f"prefill_warmup={pw!r} < 2 "
                   "(warm precondition missing)")
            reasons.append(msg)
            contaminated_reasons.append(msg)
        cacheable = cfg.get("prefill_cacheable")
        if cacheable is not True and hits.get("prefill", 0):
            msg = (f"{hits['prefill']} prefill requests served from prefix "
                   "cache on an intended-cold sweep")
            reasons.append(msg)
            contaminated_reasons.append(msg)
        if cacheable is True:
            reasons.append(
                "prefill_cacheable=true: prefill sweep deliberately measures a "
                "warm prefix cache (not a cold prefill comparison)")

    if results.get("concurrency") and cfg.get("concurrency_multiturn") is not True:
        if hits.get("concurrency", 0) and cfg.get("unique_nonce") is True:
            msg = (f"{hits['concurrency']} concurrency requests served from "
                   "prefix cache despite unique_nonce")
            reasons.append(msg)
            contaminated_reasons.append(msg)

    server_verified = _truthy(_server_value(results, "warm_verified"))
    arc_state = _server_value(results, "arc_state")
    if server_verified is True:
        verification = {
            "status": "server_verified",
            "source": "server_adapter",
            "arc_state": arc_state if arc_state is not None else MISSING,
        }
    elif server_verified is False:
        verification = {
            "status": "server_reports_cold",
            "source": "server_adapter",
            "arc_state": arc_state if arc_state is not None else MISSING,
        }
        msg = ("server adapter reports warm_verified=false "
               "(ARC/pagecache cold)")
        reasons.append(msg)
        contaminated_reasons.append(msg)
    else:
        verification = {
            "status": "client_preconditions_only",
            "source": MISSING,
            "arc_state": arc_state if arc_state is not None else MISSING,
            "note": ("ARC/pagecache warmth on the server cannot be verified "
                     "from an HTTP client; requires a server-adapter field"),
        }

    contaminated = bool(contaminated_reasons)
    return {
        "definition": COLD_WARM_DEFINITION,
        "headline": "warm",
        "preconditions": preconditions,
        "prefix_cache_hits": hits,
        "warm_verification": verification,
        "cold_contaminated": contaminated,
        "contaminated_reasons": contaminated_reasons,
        "reasons": reasons,
        "cold": build_cold_block(results),
    }


def hardening_present(results: dict) -> bool:
    return any(k in results for k in (
        "machine", "system", "cold", "cold_warm", "engine_fields",
        "server_adapter"))


def _get_machine(results: dict) -> tuple[dict, dict]:
    mach = results.get("machine") if isinstance(results.get("machine"), dict) else {}
    local = mach.get("machine") if isinstance(mach.get("machine"), dict) else {}
    server = mach.get("server") if isinstance(mach.get("server"), dict) else {}
    if not server:
        adapter = results.get("server_adapter")
        vals = {}
        if isinstance(adapter, dict):
            for k, v in adapter.items():
                if k in ("engine_fields", "warm_verified"):
                    continue
                vals[k] = v
        for k, v in ((results.get("env") or {}).get("notes") or {}).items():
            if k.startswith("server_") and k[7:] not in vals:
                vals[k[7:]] = v
        server = {"source": "server_adapter", "values": vals,
                  "supplied_fields": sorted(vals),
                  "missing_fields": [],
                  "placeholder": MISSING}
    return local, server


def _setup_section(results: dict) -> list[str]:
    env = results.get("env") or {}
    cfg = results.get("config") or {}
    sysblock = results.get("system") if isinstance(results.get("system"), dict) else {}
    local, server = _get_machine(results)
    sval = server.get("values") or {}
    if not sval and isinstance(server.get("fields"), dict):
        sval = {k: (v.get("value") if isinstance(v, dict) else v)
                for k, v in server["fields"].items()}
    cpu = local.get("cpu") or {}
    ram = local.get("ram") or {}
    sched = local.get("scheduler") or {}
    uname = local.get("uname") or {}
    gpu_local = local.get("gpu") or {}
    tools = (results.get("machine") or {}).get("tools") or {}
    bb = tools.get("betterbench") or {}
    bb_ver = bb.get("version") or results.get("betterbench_version") or MISSING
    bb_rev = bb.get("revision") or env.get("revision") or MISSING

    window = env.get("timestamp", MISSING)
    if sysblock.get("started_at") or sysblock.get("duration_s"):
        window = (f"{window} · sampler {sysblock.get('started_at', MISSING)}"
                  f" · {_fmt(sysblock.get('duration_s'), 1, ' s')}")

    def sv(key: str) -> str:
        v = sval.get(key, MISSING)
        return str(v) if v not in (None, "") else MISSING

    rows = [
        ("Date/window (UTC/local)", window),
        ("Host (client local)", f"{local.get('host', MISSING)} · "
         f"{local.get('os', MISSING)}"),
        ("Kernel (client local)", f"{local.get('kernel', MISSING)} · "
         f"{str(local.get('kernel_build', MISSING))[:80]}"),
        ("Scheduler (client hint)", str(sched.get("name", MISSING)) +
         (f" · {', '.join(sched.get('evidence') or [])}"
          if sched.get("evidence") else "")),
        ("CPU", f"{cpu.get('model', MISSING)} · "
         f"{cpu.get('logical_cpus', 0)} logical / "
         f"{cpu.get('physical_cores', MISSING)} physical"),
        ("RAM", f"{_fmt_or_dash(ram.get('total_gib'), 1, ' GiB')} · "
         f"MTs/modules: {ram.get('mts', MISSING)}"),
        ("Local GPU / PCIe", ", ".join(
            f"{g.get('name')} ({g.get('pci_bus_id')}, link {g.get('pcie_link', {}).get('gen', '?')}/"
            f"{g.get('pcie_link', {}).get('width', '?')}, {g.get('connection')})"
            for g in gpu_local.get("gpus") or []) or MISSING),
        ("VFIO (client local)", f"driver={local.get('vfio', {}).get('vfio_pci_driver_present', MISSING)}"
         f" · devices={local.get('vfio', {}).get('count', 0)}"),
        ("Tools", f"BetterBench `{bb_ver}` @ `{bb_rev}` · "
         f"basalt-bench `{bb.get('basalt_bench') or sv('basalt_bench')}`"),
        ("Server: host", sv("host")),
        ("Server: guest VM / kernel", f"{sv('guest_vm')} / {sv('guest_kernel')}"),
        ("Server: GPU0 / GPU1", f"{sv('gpu0')} / {sv('gpu1')}"),
        ("Server: driver/CUDA", sv("driver_cuda")),
        ("Server: power limit", sv("power_limit")),
        ("Server: VFIO", sv("vfio")),
        ("Server: eGPU link (TB vs PCIe)", sv("egpu_link")),
        ("Server: pool parameters", sv("pool_params")),
        ("Server: binary / pack SHA-256",
         f"{sv('binary_sha256')} / {sv('pack_sha256')}"),
    ]
    out = ["## 1. Setup / machine block", "",
           "| Field | Value |", "|---|---|"]
    out += [f"| {k} | {v} |" for k, v in rows]
    missing = server.get("missing_fields") or sorted(
        k for k in ("host", "guest_vm", "guest_kernel", "gpu0", "gpu1",
                    "driver_cuda", "power_limit", "vfio", "egpu_link",
                    "pool_params", "binary_sha256", "pack_sha256")
        if sv(k) == MISSING)
    if missing:
        out.append(f"\n*Server-adapter fields not supplied: "
                   f"{', '.join(missing)} (placeholder: `{MISSING}`).*")
    out.append("")
    return out


def _gpu_cell(results: dict) -> str:
    system = results.get("system") if isinstance(results.get("system"), dict) else {}
    gpus = system.get("gpus") or {}
    if not gpus:
        local, _ = _get_machine(results)
        g = (local.get("gpu") or {}).get("gpus") or []
        if g:
            return "; ".join(
                f"{x.get('pci_bus_id')} {x.get('pcie_link', {}).get('gen', '?')}/"
                f"{x.get('pcie_link', {}).get('width', '?')} {x.get('connection')}"
                for x in g)
        return MISSING
    bits = []
    for key, g in sorted(gpus.items()):
        bits.append(f"{g.get('name', key)} gen{_fmt_or_dash(g.get('pcie_gen', {}).get('mean'), 0)}"
                    f"/x{_fmt_or_dash(g.get('pcie_width', {}).get('mean'), 0)}")
    return "; ".join(bits)


def _system_section(results: dict) -> list[str]:
    system = results.get("system") if isinstance(results.get("system"), dict) else {}
    cw = results.get("cold_warm") or analyze_cold_warm(results)
    out = ["## 2. System state per cell/phase (client, mean during measurement)", "",
           "| Cell/phase | RAM free (GiB) | Swap / zram compr. (GiB) | ARC (GiB) | "
           "Load 1m | CPU % | IO read MB/s | IO write MB/s | PCIe/TB |",
           "|---|---:|---:|---:|---:|---:|---:|---:|---|"]
    if not system.get("enabled"):
        reason = ("sampler disabled" if system.get("enabled") is False
                  else MISSING)
        out.append(f"| run | {MISSING} | {MISSING} | {MISSING} | {MISSING} | "
                   f"{MISSING} | {MISSING} | {MISSING} | {MISSING} |")
        out.append(f"\n*System sampler: {reason}.*")
        out.append("")
        return out
    per_phase = system.get("per_phase") or {}
    rows = []
    for phase, agg in per_phase.items():
        rows.append((phase, agg))
    if not rows:
        rows.append(("run", system.get("fields") or {}))
    gpu_txt = _gpu_cell(results)
    missing = system.get("missing") or {}
    for phase, agg in rows:
        mem = agg.get("mem_free_gib") or {}
        swap = agg.get("swap_used_gib") or {}
        zram = agg.get("zram_compr_gib") or {}
        arc = agg.get("arc_gib") or {}
        load = agg.get("load1") or {}
        cpu = agg.get("cpu_pct") or {}
        io_r = agg.get("io_read_mb_s") or {}
        io_w = agg.get("io_write_mb_s") or {}

        def m(d, digits=1, unit=""):
            return _fmt_or_dash(d.get("mean"), digits, unit)

        swap_txt = m(swap, 1)
        if zram.get("n"):
            swap_txt += f" / {m(zram, 1)}"
        else:
            swap_txt = f"{swap_txt} / {MISSING}"
        arc_txt = m(arc, 1)
        if arc.get("n") == 0:
            arc_txt = "—"
        cold = phase in ("cold", "cold_first_prefill", "load")
        tag = f"{phase} ({'COLD' if cold else 'warm'})"
        if cw.get("cold_contaminated") and not cold:
            tag += " ⚠ cold_contaminated"
        out.append(f"| {tag} | {m(mem)} | {swap_txt} | {arc_txt} | "
                   f"{m(load, 2)} | {m(cpu, 1, ' %')} | {m(io_r, 1)} | "
                   f"{m(io_w, 1)} | {gpu_txt} |")
    notes = []
    for key in ("arc", "zram", "nvidia_smi", "pcie_tx_rx", "sampler_error"):
        if key in missing:
            notes.append(f"{key}: {missing[key]}")
    if notes:
        out.append(f"\n*Missing: {'; '.join(notes)}.*")
    out.append("")
    return out


def _cold_warm_section(results: dict) -> list[str]:
    cw = results.get("cold_warm") or analyze_cold_warm(results)
    cold = cw.get("cold") or build_cold_block(results)
    v = cw.get("warm_verification") or {}
    out = ["## 3. Structure per cell (cold separate, warm = headline)", ""]
    # Cold line
    first = cold.get("first_prefill") or []
    if first:
        items = []
        for f in first:
            items.append(
                f"~{f.get('target_depth')} tok: TTFT "
                f"{_fmt_or_dash(f.get('ttft_ms'), 1, ' ms')}, "
                f"{_fmt_or_dash(f.get('pp_tps'), 1, ' tok/s')}")
        first_txt = "; ".join(items)
    else:
        first_txt = MISSING
    out.append(f"- **cold** (load + first prefill only): engine load "
               f"{cold.get('load_s', MISSING)} · first prefill: {first_txt} "
               f"— separate cold row, excluded from warm comparison.")
    # Warm line
    pre = cw.get("preconditions") or {}
    pre_bits = []
    for phase, d in pre.items():
        pre_bits.append(f"{phase} {d.get('warmup', '?')}/{d.get('required_warmup', 2)} warmup "
                        f"{'OK' if d.get('met') else 'FAIL'}")
    out.append(f"- **warm** (headline): preconditions: "
               f"{', '.join(pre_bits) or MISSING} · warm verification: "
               f"**{v.get('status', MISSING)}** (source: {v.get('source', MISSING)}, "
               f"ARC: {v.get('arc_state', MISSING)}).")
    if v.get("note"):
        out.append(f"  - {v['note']}.")
    reasons = cw.get("reasons") or []
    if reasons:
        for r in reasons:
            out.append(f"  - ⚠ {r}")
    if cw.get("cold_contaminated"):
        out.append("  - **⚠ cold_contaminated**: warm headline rows are marked "
                   "and must not be quoted as clean warm numbers.")
    out.append("")
    return out


def _engine_cells(results: dict, phase: str, summary: dict) -> dict[str, str]:
    # Per-run engine values if present, else phase summary, else MISSING.
    def field_cell(field: str) -> str:
        ph = (summary.get("phases") or {}).get(phase) or {}
        entry = ph.get(field)
        if entry:
            return f"{entry['mean']:.1f}% (n={entry['n']})"
        f = (summary.get("fields") or {}).get(field) or {}
        if f.get("mean") is not None:
            return f"{f['mean']:.1f}% (n={f['n']})"
        return MISSING

    hit = field_cell("expert_vram_hit_pct")
    rc_hit = field_cell("ple_rc_hit_pct")
    rc_fill = field_cell("ple_rc_fill_pct")
    return {"expert": hit, "rc": f"{rc_hit} / {rc_fill}"}


def _core_section(results: dict) -> list[str]:
    from .report import concurrency_rows, prefill_rows, single_rows
    cw = results.get("cold_warm") or analyze_cold_warm(results)
    eng = results.get("engine_fields") or summarize_engine_fields(results)
    cfg = results.get("config") or {}
    cell = (f"{cfg.get('name', '') + ' · ' if cfg.get('name') else ''}"
            f"unique_nonce={cfg.get('unique_nonce', MISSING)} · "
            f"prefill_cacheable={cfg.get('prefill_cacheable', MISSING)}")
    warm_tag = "warm"
    if cw.get("cold_contaminated"):
        warm_tag = "warm ⚠ cold_contaminated"
    out = ["## 4. Core table (warm headline) — BetterBench", "",
           "| Cell (FS · IO · RC) | Modus | Kat. | Prefill tok/s | "
           "Decode agg tok/s | ms/window | passes/s | TTFT p95 ms | "
           "TPOT p95 ms | Expert-VRAM-Hit % | PLE-RC Hit % / Füll % |",
           "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|"]
    rows_added = 0
    def _prefill_tps(cat: str):
        recs = (results.get("single_stream") or {}).get(cat) or []
        tok = sum(r.get("prompt_tokens") or 0 for r in recs
                  if isinstance(r, dict) and r.get("ok"))
        ttft_s = sum((r.get("ttft_ms") or 0) / 1000.0 for r in recs
                     if isinstance(r, dict) and r.get("ok")
                     and r.get("prompt_tokens") and r.get("ttft_ms"))
        return (tok / ttft_s) if ttft_s > 0 else None

    STUFE_A_KEYS = ("ttft_p95", "tpot_p50_ms", "tpot_p95_ms",
                    "ms_per_window", "passes_per_s", "pp_p95",
                    "scaling_efficiency", "per_request_retention",
                    "error_rate", "window_basis")

    def _with_raw(row: dict, raw: dict | None) -> dict:
        """Generic None-safe merge of a report row with its raw result row.

        Stufe A fields (p95/TPOT/ms-window/passes-s/scaling) may be computed
        by the row builder or already present in the raw row after merge; the
        renderer reads whichever exists, never invents a value.
        """
        out = dict(row)
        if isinstance(raw, dict):
            for key in STUFE_A_KEYS:
                if out.get(key) is None and raw.get(key) is not None:
                    out[key] = raw.get(key)
        return out

    def _raw_by(rows_key: str, match_key: str, value):
        for raw in results.get(rows_key) or []:
            if isinstance(raw, dict) and raw.get(match_key) == value:
                return raw
        return None

    def _a_val(row: dict, *keys):
        for key in keys:
            v = row.get(key)
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                return v
        return None

    for r in single_rows(results):
        e = _engine_cells(results, "single_stream", eng)
        pre_tps = r.get("pp_tps_med")
        if pre_tps is None:
            pre_tps = _prefill_tps(r["category"])
        ms_win = _a_val(r, "ms_per_window")
        passes = _a_val(r, "passes_per_s")
        ttft95 = _a_val(r, "ttft_p95")
        tpot95 = _a_val(r, "tpot_p95_ms", "tpot_p50_ms")
        out.append(
            f"| {cell} | TP1 solo | {r['category']} | "
            f"{_fmt_or_dash(pre_tps, 1) if pre_tps is not None else MISSING} | "
            f"{_fmt_or_dash(r.get('decode_weighted'), 1) if r.get('decode_weighted') is not None else MISSING} | "
            f"{_fmt_or_dash(ms_win, 2) if ms_win is not None else MISSING} | "
            f"{_fmt_or_dash(passes, 1) if passes is not None else MISSING} | "
            f"{_fmt_or_dash(ttft95, 1) if ttft95 is not None else MISSING} | "
            f"{_fmt_or_dash(tpot95, 2) if tpot95 is not None else MISSING} | "
            f"{e['expert']} | {e['rc']} |")
        rows_added += 1
    for d in prefill_rows(results):
        if d.get("skipped"):
            continue
        raw = _raw_by("prefill", "target_depth", d.get("target_depth"))
        d = _with_raw(d, raw)
        e = _engine_cells(results, "prefill", eng)
        ms_win = _a_val(d, "ms_per_window")
        passes = _a_val(d, "passes_per_s")
        ttft95 = _a_val(d, "ttft_p95")
        tpot95 = _a_val(d, "tpot_p95_ms", "tpot_p50_ms")
        out.append(
            f"| {cell} | warm | prefill ~{d['target_depth']} | "
            f"{_fmt_or_dash(d.get('pp_med'), 1)} | — | "
            f"{_fmt_or_dash(ms_win, 2) if ms_win is not None else MISSING} | "
            f"{_fmt_or_dash(passes, 1) if passes is not None else MISSING} | "
            f"{_fmt_or_dash(ttft95, 1) if ttft95 is not None else MISSING} | "
            f"{_fmt_or_dash(tpot95, 2) if tpot95 is not None else MISSING} | "
            f"{e['expert']} | {e['rc']} |")
        rows_added += 1
    for c in concurrency_rows(results):
        raw = _raw_by("concurrency", "level", c.get("level"))
        c = _with_raw(c, raw)
        e = _engine_cells(results, "concurrency", eng)
        ms_win = _a_val(c, "ms_per_window")
        passes = _a_val(c, "passes_per_s")
        ttft95 = _a_val(c, "ttft_p95")
        tpot95 = _a_val(c, "tpot_p95_ms", "tpot_p50_ms")
        extra = []
        scale = _a_val(c, "scaling_efficiency")
        ret = _a_val(c, "per_request_retention")
        if scale is not None:
            extra.append(f"scale {scale:.2f}x")
        if ret is not None:
            extra.append(f"retain {ret:.2f}")
        mode = f"C{c['level']}" + (f" ({', '.join(extra)})" if extra else "")
        out.append(
            f"| {cell} | {mode} | decode | — | "
            f"{_fmt_or_dash(c.get('aggregate_decode_tps'), 1)} | "
            f"{_fmt_or_dash(ms_win, 2) if ms_win is not None else MISSING} | "
            f"{_fmt_or_dash(passes, 1) if passes is not None else MISSING} | "
            f"{_fmt_or_dash(ttft95, 1) if ttft95 is not None else MISSING} | "
            f"{_fmt_or_dash(tpot95, 2) if tpot95 is not None else MISSING} | "
            f"{e['expert']} | {e['rc']} |")
        rows_added += 1
    if not rows_added:
        out.append(f"| {cell} | — | {MISSING} | {MISSING} | {MISSING} | "
                   f"{MISSING} | {MISSING} | {MISSING} | {MISSING} | "
                   f"{MISSING} | {MISSING} |")
    out.append(f"\n*Mode: {warm_tag}. `{MISSING}` marks fields an HTTP client "
               "cannot observe or fields owned by merged Stufe A (p95/TPOT/"
               "ms/window/passes/s); they are read here when present and never "
               "estimated.*")
    out.append("*Definitions: Expert-VRAM-Hit = share of expert lookups served "
               "from VRAM in the window; PLE-RC Hit/Füll = row-cache hit share "
               "and occupancy of capacity; only explicit server/adapter values "
               "are accepted (never derived from HTTP timings).*")
    out.append("")
    return out


def _details_section(results: dict) -> list[str]:
    env = results.get("env") or {}
    cfg = results.get("config") or {}
    system = results.get("system") if isinstance(results.get("system"), dict) else {}
    eng = results.get("engine_fields") or summarize_engine_fields(results)
    cw = results.get("cold_warm") or analyze_cold_warm(results)
    out = ["## 5. Engine / system details per cell", ""]
    out.append(f"- Config: greedy={cfg.get('greedy', MISSING)} · "
               f"warmup={cfg.get('warmup', MISSING)} · "
               f"passes={cfg.get('runs_per_category', MISSING)} · "
               f"prefill_warmup={cfg.get('prefill_warmup', MISSING)} · "
               f"depths={cfg.get('prefill_depths', MISSING)}")
    out.append(f"- Corpus hash: `{env.get('corpus_hash', MISSING)}` · "
               f"revision: `{env.get('revision', MISSING)}` · "
               f"endpoint: `{env.get('endpoint', MISSING)}`")
    out.append(f"- Engine fields definitions: "
               f"{'; '.join(f'{k}: {v}' for k, v in (eng.get('definitions') or {}).items())}")
    if eng.get("missing"):
        out.append(f"- Engine fields `{MISSING}`: {', '.join(eng['missing'])}")
    if system.get("enabled"):
        ov = system.get("overhead") or {}
        out.append(f"- Sampler: {system.get('samples', 0)} samples over "
                   f"{_fmt_or_dash(system.get('duration_s'), 1, ' s')} @ "
                   f"{system.get('interval_s', MISSING)} s · poll mean/max "
                   f"{_fmt_or_dash(ov.get('poll_ms_mean'), 1)}/"
                   f"{_fmt_or_dash(ov.get('poll_ms_max'), 1)} ms · CPU "
                   f"{_fmt_or_dash((ov.get('sampler_cpu_fraction') or 0) * 100, 2, ' %')}")
        for key, g in sorted((system.get("gpus") or {}).items()):
            out.append(
                f"- GPU `{g.get('name')}` ({g.get('pci_bus_id')}): util mean/max "
                f"{_fmt_or_dash(g.get('util_pct', {}).get('mean'), 1, ' %')}/"
                f"{_fmt_or_dash(g.get('util_pct', {}).get('max'), 1, ' %')} · "
                f"power avg/max {_fmt_or_dash(g.get('power_w', {}).get('mean'), 1, ' W')}/"
                f"{_fmt_or_dash(g.get('power_w', {}).get('max'), 1, ' W')} · "
                f"SM avg {_fmt_or_dash(g.get('sm_clock_mhz', {}).get('mean'), 0, ' MHz')} · "
                f"VRAM max {_fmt_or_dash(g.get('vram_used_mib', {}).get('max'), 0, ' MiB')} · "
                f"PCIe tx/rx {g.get('pcie_tx_rx', MISSING)}")
        if system.get("warnings"):
            out.append(f"- ⚠ Sampler overhead warnings: {'; '.join(system['warnings'])}")
    else:
        out.append(f"- System sampler: {MISSING} / disabled")
    out.append(f"- Parity output-hash / drift-control: {MISSING} "
               "(not readable by HTTP client; server adapter field)")
    if results.get("mode") == "abba" or results.get("order") or results.get("blocks"):
        out.append(f"- ABBA order: {results.get('order', MISSING)}")
        for b in results.get("blocks") or []:
            if not isinstance(b, dict):
                continue
            out.append(
                f"  - block `{b.get('label', MISSING)}` side `{b.get('side', MISSING)}`: "
                f"decode med {_fmt_or_dash(b.get('decode_tps_med'), 1)} t/s · "
                f"TTFT p95 {_fmt_or_dash(b.get('ttft_p95'), 1)} ms · "
                f"TPOT p50 {_fmt_or_dash(b.get('tpot_p50_ms'), 2)} ms · "
                f"ms/window {_fmt_or_dash(b.get('ms_per_window'), 2)} · "
                f"passes/s {_fmt_or_dash(b.get('passes_per_s'), 1)}")
    else:
        out.append("- ABBA run order across tools: see parallel protocol in the "
                   "hardening concept; merged Stufe A provides ABBA CLI mode "
                   f"(no ABBA block in this results file: {MISSING})")
    out.append(f"- Raw paths: results JSON + HTML beside it; "
               f"cold first-prefill rows: {cw.get('cold', {}).get('first_prefill_status', MISSING)}")
    out.append("")
    return out


def _honesty_section(results: dict, source_path: str | None = None) -> list[str]:
    env = results.get("env") or {}
    cfg = results.get("config") or {}
    system = results.get("system") if isinstance(results.get("system"), dict) else {}
    cw = results.get("cold_warm") or analyze_cold_warm(results)
    eng = results.get("engine_fields") or summarize_engine_fields(results)
    local, server = _get_machine(results)
    sval = server.get("values") or {}
    if not sval and isinstance(server.get("fields"), dict):
        sval = {k: (v.get("value") if isinstance(v, dict) else v)
                for k, v in server["fields"].items()}
    missing_server = sorted(k for k, v in sval.items()
                            if v in (None, "", MISSING))
    if not sval:
        missing_server = ["host", "guest_vm", "guest_kernel", "gpu0", "gpu1",
                          "driver_cuda", "power_limit", "vfio", "egpu_link",
                          "pool_params", "binary_sha256", "pack_sha256"]
    out = ["## 6. Honesty box", "",
           "- Not proven / missing:"]
    out.append(f"  - Machine block is **client_local**; server-side setup "
               f"fields `{MISSING}`: {', '.join(missing_server)}.")
    out.append(f"  - Warm verification: **{(cw.get('warm_verification') or {}).get('status', MISSING)}** "
               f"(source: {(cw.get('warm_verification') or {}).get('source', MISSING)}); "
               "server ARC/pagecache warmth is not observable over HTTP.")
    if cw.get("cold_contaminated"):
        out.append(f"  - cold_contaminated: {'; '.join(cw.get('contaminated_reasons') or [])}")
    else:
        out.append("  - cold_contaminated: no contamination detected by "
                   "client-observable checks.")
    out.append(f"  - Engine fields `{MISSING}`: "
               f"{', '.join(eng.get('missing') or []) or 'none'} "
               "(client cannot derive Expert-VRAM-Hit or PLE-RC values).")
    out.append(f"  - PCIe tx/rx: {MISSING} (nvidia-smi query-gpu has no "
               "throughput counter).")
    out.append("  - Stufe A fields (p95, TPOT, ms/window, passes/s, ABBA) are "
               "merged and rendered here when present; missing values stay "
               f"`{MISSING}`.")
    if system.get("missing"):
        out.append(f"  - Sampler missing: "
                   f"{'; '.join(f'{k}: {v}' for k, v in system['missing'].items())}.")
    out.append("- Confounders:")
    out.append(f"  - unique_nonce={cfg.get('unique_nonce', MISSING)} · "
               f"prefill_cacheable={cfg.get('prefill_cacheable', MISSING)} · "
               f"concurrency_multiturn={cfg.get('concurrency_multiturn', MISSING)}")
    out.append("  - eGPU Thunderbolt vs PCIe and pool parameters are "
               "server-adapter fields; without them cross-cell comparison is "
               "confounded.")
    if system.get("warnings"):
        out.append(f"  - sampler overhead: {'; '.join(system['warnings'])}")
    out.append(f"- Raw data: `{source_path or 'results.json'}` · corpus hash "
               f"`{env.get('corpus_hash', MISSING)}` · revision "
               f"`{env.get('revision', MISSING)}`")
    out.append("")
    return out


def render_hardening_markdown(results: dict, detail: str = "full",
                                source_path: str | None = None) -> str:
    detail = normalize_detail(detail)
    if detail == "compact":
        out = _core_section(results)
        out.append(f"ℹ Full report: {source_path or 'results.json'}")
        return "\n".join(out) + "\n"
    if detail == "standard":
        out = []
        out += _cold_warm_section(results)
        out += _core_section(results)
        out += _honesty_section(results, source_path)
        return "\n".join(out) + "\n"
    out = []
    out += _setup_section(results)
    out += _system_section(results)
    out += _cold_warm_section(results)
    out += _core_section(results)
    out += _details_section(results)
    out += _honesty_section(results, source_path)
    return "\n".join(out) + "\n"

"""Server adapter schema ``server-adapter/1`` and community-row mapping.

The server adapter runs on the guest/server side and emits one JSON file per
cell (see the Stufe-B design, section 1.2).  BetterBench only validates and
maps that file; it never probes the server itself (client != server).

Honesty rules enforced here:

* A missing value is ``null`` plus an entry in ``missing[]``; it is never an
  empty string and never zero.
* Values that no adapter query can supply (PCIe tx/rx, RAM MT/s, link-probe
  H2D bandwidth) stay out of the community row and are reported as
  ``not supplied``.
* Per-phase PLE row-cache metrics are rejected in ``engine_fields`` until a
  Basalt serve change emits them; they stay in ``missing[]``.
* Community mapping never falls back to client-side proxies (``pp_tps``,
  ``decode_wall_ms`` or BetterBench's own ``revision``).
"""
from __future__ import annotations

import datetime as _dt
import json
import math
import re
from pathlib import Path
from typing import Any

from .engine_fields import ALIASES as ENGINE_FIELD_ALIASES, MISSING

SCHEMA_ID = "server-adapter/1"

# Mirror of tools/check_benchmarks.py in basalt-gu96-bench.  The community
# validator remains authoritative; kept here so mapping can refuse early.
MODELS = (
    "Qwen3.8-Flash-Next", "Qwen3.8-27B", "Qwen3.6-35B-A3B", "Qwen4-35B-A3B",
    "DeepSeek-V4.1-Flash", "Hy4-flash", "Inkling-2-Mini", "ERNIE-5.5-Flash",
    "Gemma-4-26B-A4B", "Gemma-4-31B", "Gemma-4-12B", "GLM-5.3-Flash",
    "Mistral-5-Nano", "Muse-Glimmer-1.5-30B", "Hy4.1-flash",
)
KV_FORMATS = (
    "fp16", "int8", "nvfp4", "q4_0", "k8v4", "k8v5", "fp8+fp4", "fp8", "f32",
)
SYSTEMS = ("Linux", "Windows", "WSL2")

# BetterBench/endpoint model id -> Basalt registry name.  Exact registry names
# and case-insensitive matches resolve without an entry; add explicit aliases
# when an endpoint exposes a different id.
MODEL_ALIASES: dict[str, str] = {}

REQUIRED_COMMUNITY = {
    "submitter", "date", "commit", "preset", "model", "gpus", "ram_gib",
    "os", "quant", "kv", "prefill_16k_tps", "prefill_64k_tps", "decode_tps",
}
TEST_FIXTURES = ("conv", "struct", "prose")
TEST_TPS = tuple(f"decode_{t}_tps" for t in TEST_FIXTURES)
TEST_ACCEPT = tuple(f"accept_{t}_pct" for t in TEST_FIXTURES)
TEST_DRAFT = tuple(f"draft_len_{t}" for t in TEST_FIXTURES)
OPTIONAL_COMMUNITY = {
    "notes", "cpu", "ram_gbps", "engine_args", "engine_version",
    *TEST_TPS, *TEST_ACCEPT, *TEST_DRAFT,
}
ROW_ORDER = (
    "submitter", "date", "commit", "engine_version", "preset", "model",
    "gpus", "ram_gib", "cpu", "ram_gbps", "os", "quant", "kv",
    "prefill_16k_tps", "prefill_64k_tps", "decode_tps", *TEST_TPS,
    *TEST_ACCEPT, *TEST_DRAFT, "engine_args", "notes",
)
GPU_ORDER = (
    "name", "vram_gib", "power_w", "pcie", "h2d_gbps", "sm_mhz", "mem_mhz",
)

SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
COMMIT_RE = re.compile(r"^[0-9a-fA-F]{7,40}$")
BDF_RE = re.compile(r"^[0-9a-fA-F]{4}:[0-9a-fA-F]{2}:[0-9a-fA-F]{2}\.[0-7]$")
PCIE_RE = re.compile(r"[1-9](\.0)? x(1|2|4|8|16|32)")
CONTROL_RE = re.compile(r"[\x00-\x1f\x7f-\x9f\u2028\u2029]")
DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
PLACEHOLDER = "YOUR_NAME"


class AdapterError(ValueError):
    """Raised when a server-adapter/1 document fails validation."""

    def __init__(self, issues: list[str]):
        self.issues = list(issues)
        super().__init__("invalid server-adapter/1: " + "; ".join(self.issues))


def _reject_constant(token: str):
    raise ValueError(f"non-finite JSON constant {token!r}")


def _loads_strict(text: str):
    return json.loads(text, parse_constant=_reject_constant)


def _is_num(v: Any) -> bool:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return False
    try:
        return math.isfinite(v)
    except OverflowError:
        return False


def _is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _is_text(v: Any) -> bool:
    return isinstance(v, str) and v.strip() != ""


def _is_sha(v: Any) -> bool:
    return isinstance(v, str) and bool(SHA256_RE.fullmatch(v))


def _is_commit(v: Any) -> bool:
    return isinstance(v, str) and bool(COMMIT_RE.fullmatch(v))


def _is_bdf(v: Any) -> bool:
    return isinstance(v, str) and bool(BDF_RE.fullmatch(v))


def _is_pcie(v: Any) -> bool:
    return isinstance(v, str) and bool(PCIE_RE.fullmatch(v))


def _valid_pct(v: Any) -> bool:
    return _is_num(v) and 0.0 <= float(v) <= 100.0


def _valid_iso_ts(v: Any) -> bool:
    if not _is_text(v):
        return False
    try:
        parsed = _dt.datetime.fromisoformat(v.replace("Z", "+00:00"))
    except ValueError:
        return False
    return parsed.tzinfo is not None


def _listed_missing(missing: set[str], key: str, path: str) -> bool:
    return key in missing or path in missing


def _check_text(v: Any) -> str | None:
    return None if _is_text(v) else "must be a non-empty string"


def _check_pos_num(v: Any) -> str | None:
    return None if _is_num(v) and float(v) > 0 else "must be a number > 0"


def _check_ge0_num(v: Any) -> str | None:
    return None if _is_num(v) and float(v) >= 0 else "must be a number >= 0"


def _check_pos_int(v: Any) -> str | None:
    return None if _is_int(v) and v > 0 else "must be an integer > 0"


def _check_ge0_int(v: Any) -> str | None:
    return None if _is_int(v) and v >= 0 else "must be an integer >= 0"


def _check_bool(v: Any) -> str | None:
    return None if isinstance(v, bool) else "must be a boolean"


def _check_sha(v: Any) -> str | None:
    return None if _is_sha(v) else "must be 64 lowercase hex characters"


def _check_commit(v: Any) -> str | None:
    return None if _is_commit(v) else "must be 7-40 hex characters"


def _check_bdf(v: Any) -> str | None:
    return None if _is_bdf(v) else "must be a PCI BDF like 0000:01:00.0"


def _check_pcie(v: Any) -> str | None:
    return None if _is_pcie(v) else "must look like '5.0 x16'"


def validate_server_adapter(data: Any) -> list[str]:
    """Return schema issues for a ``server-adapter/1`` object ([] = valid)."""
    issues: list[str] = []
    if not isinstance(data, dict):
        return [f"adapter is {type(data).__name__}, expected object"]
    if data.get("schema") != SCHEMA_ID:
        issues.append(f"schema must be {SCHEMA_ID!r}, got {data.get('schema')!r}")

    raw_missing = data.get("missing")
    missing: set[str] = set()
    if not isinstance(raw_missing, list):
        issues.append("missing must be a list of field names")
    else:
        for item in raw_missing:
            if not _is_text(item):
                issues.append("missing[] entries must be non-empty strings")
            elif item in missing:
                issues.append(f"missing[] repeats {item!r}")
            else:
                missing.add(item)

    if not _valid_iso_ts(data.get("captured_at")):
        issues.append("captured_at must be an ISO-8601 timestamp with timezone")

    def field(obj: dict, key: str, label: str, check, *,
              allow_missing: bool = True) -> None:
        path = f"{label}.{key}" if label else key
        if key not in obj:
            issues.append(f"{path}: missing key (use null plus a missing[] entry)")
            return
        value = obj[key]
        if value is None:
            if not allow_missing or not _listed_missing(missing, key, path):
                issues.append(f"{path}: null value must be listed in missing[]")
            return
        if _listed_missing(missing, key, path):
            issues.append(f"{path}: value supplied but listed in missing[]")
        msg = check(value)
        if msg:
            issues.append(f"{path}: {msg}")

    def section(key: str) -> dict | None:
        value = data.get(key)
        if not isinstance(value, dict):
            issues.append(f"{key} must be an object")
            return None
        return value

    cell = section("cell")
    if cell is not None:
        field(cell, "id", "cell", _check_text, allow_missing=False)
        field(cell, "arm", "cell", _check_text, allow_missing=False)
        if "tool" not in cell or cell.get("tool") not in ("betterbench", "basalt-bench"):
            issues.append("cell.tool must be 'betterbench' or 'basalt-bench'")

    host = section("host")
    if host is not None:
        field(host, "name", "host", _check_text, allow_missing=False)
        bdf_host = host.get("bdf_host")
        if bdf_host is None:
            if not _listed_missing(missing, "bdf_host", "host.bdf_host"):
                issues.append("host.bdf_host: null value must be listed in missing[]")
        elif not (isinstance(bdf_host, list) and bdf_host
                  and all(_is_bdf(x) for x in bdf_host)):
            issues.append("host.bdf_host must be a non-empty list of PCI BDFs")
        if "egpu_link" in host:
            field(host, "egpu_link", "host", _check_text)

    guest = section("guest")
    if guest is not None:
        os_val = guest.get("os")
        if os_val is None:
            if "os" not in guest or not _listed_missing(missing, "os", "guest.os"):
                issues.append("guest.os: null value must be listed in missing[]")
        elif os_val not in SYSTEMS:
            issues.append("guest.os must be one of " + ", ".join(SYSTEMS))
        field(guest, "kernel", "guest", _check_text)
        field(guest, "cpu", "guest", _check_text)
        field(guest, "ram_gib", "guest", _check_pos_num)

    gpus = data.get("gpus")
    if not isinstance(gpus, list) or not gpus:
        issues.append("gpus must be a non-empty list")
    else:
        seen_indices: set[int] = set()
        for i, gpu in enumerate(gpus):
            label = f"gpus[{i}]"
            if not isinstance(gpu, dict):
                issues.append(f"{label} must be an object")
                continue

            def gfield(key: str, check, *, allow_missing: bool = True) -> None:
                field(gpu, key, label, check, allow_missing=allow_missing)

            gfield("index", _check_ge0_int, allow_missing=False)
            idx = gpu.get("index")
            if _is_int(idx):
                if idx in seen_indices:
                    issues.append(f"{label}.index: duplicate GPU index {idx}")
                seen_indices.add(idx)
            gfield("name", _check_text)
            gfield("uuid", _check_text)
            gfield("bdf_guest", _check_bdf)
            gfield("bdf_host", _check_bdf)
            gfield("vram_gib", _check_pos_num)
            gfield("driver", _check_text)
            gfield("cuda", _check_text)
            gfield("power_limit_w", _check_pos_num)
            power = gpu.get("power_limit_w")
            if power is not None and "power_limit_w" not in missing:
                if gpu.get("power_limit_source") != "nvidia-smi":
                    issues.append(
                        f"{label}.power_limit_source must be 'nvidia-smi' "
                        "when power_limit_w is supplied")
            if "power_limit_source" in gpu and gpu.get("power_limit_source") is not None:
                msg = _check_text(gpu.get("power_limit_source"))
                if msg:
                    issues.append(f"{label}.power_limit_source: {msg}")

            pcie = gpu.get("pcie")
            if pcie is None:
                if "pcie" not in gpu:
                    issues.append(f"{label}.pcie: missing key (use null plus a "
                                  "missing[] entry)")
                elif not _listed_missing(missing, "pcie", f"{label}.pcie"):
                    issues.append(f"{label}.pcie: null value must be listed "
                                  "in missing[]")
            elif not isinstance(pcie, dict):
                issues.append(f"{label}.pcie must be an object")
            else:
                field(pcie, "current", f"{label}.pcie", _check_pcie)
                field(pcie, "max", f"{label}.pcie", _check_pcie)

            sampler = gpu.get("sampler")
            if sampler is None:
                if "sampler" not in gpu:
                    issues.append(f"{label}.sampler: missing key (omit it and "
                                  "list 'sampler' in missing[] when n < 1)")
                elif not _listed_missing(missing, "sampler", f"{label}.sampler"):
                    issues.append(f"{label}.sampler: null value must be listed "
                                  "in missing[]")
            elif not isinstance(sampler, dict):
                issues.append(f"{label}.sampler must be an object or null")
            else:
                n = sampler.get("n")
                if not (_is_int(n) and n >= 1):
                    issues.append(f"{label}.sampler.n must be an integer >= 1 "
                                  "(omit sampler and list it in missing[] "
                                  "when n == 0)")
                for name in ("power_draw_w", "sm_mhz", "mem_mhz"):
                    sub = sampler.get(name)
                    if not isinstance(sub, dict):
                        issues.append(f"{label}.sampler.{name} must be an object")
                        continue
                    if name == "power_draw_w":
                        mean, peak = sub.get("mean"), sub.get("max")
                        if not (_is_num(mean) and float(mean) >= 0):
                            issues.append(f"{label}.sampler.{name}.mean must "
                                          "be a number >= 0")
                        if not (_is_num(peak) and float(peak) >= 0):
                            issues.append(f"{label}.sampler.{name}.max must "
                                          "be a number >= 0")
                        if (_is_num(mean) and _is_num(peak)
                                and float(mean) > float(peak)):
                            issues.append(f"{label}.sampler.{name}.mean must "
                                          "not exceed max")
                    else:
                        mean, peak = sub.get("mean"), sub.get("peak")
                        if not (_is_int(mean) and mean > 0):
                            issues.append(f"{label}.sampler.{name}.mean must "
                                          "be an integer > 0 MHz")
                        if not (_is_int(peak) and peak > 0):
                            issues.append(f"{label}.sampler.{name}.peak "
                                          "must be an integer > 0 MHz")
                        if (_is_int(mean) and _is_int(peak) and mean > peak):
                            issues.append(f"{label}.sampler.{name}.mean must "
                                          "not exceed peak")

    warm = section("warm")
    if warm is not None:
        field(warm, "verified", "warm", _check_bool, allow_missing=False)
        for grp in ("arc_gib", "pagecache_gib"):
            sub = warm.get(grp)
            if sub is None:
                if not _listed_missing(missing, grp, f"warm.{grp}"):
                    issues.append(f"warm.{grp}: null value must be listed in "
                                  "missing[]")
            elif not isinstance(sub, dict):
                issues.append(f"warm.{grp} must be an object")
            else:
                field(sub, "pre", f"warm.{grp}", _check_ge0_num)
                field(sub, "post_warmup", f"warm.{grp}", _check_ge0_num)
        field(warm, "predicate", "warm", _check_text, allow_missing=False)

    engine = section("engine")
    if engine is not None:
        field(engine, "binary_path", "engine", _check_text)
        field(engine, "binary_sha256", "engine", _check_sha)
        field(engine, "binary_version", "engine", _check_text)
        field(engine, "build_commit", "engine", _check_commit)
        field(engine, "pack_path", "engine", _check_text)
        field(engine, "pack_sha256", "engine", _check_sha)
        field(engine, "quant", "engine", _check_text)
        field(engine, "kv", "engine", _check_text)
        field(engine, "load_s", "engine", _check_ge0_num)
        if "engine_args" in engine and engine.get("engine_args") is not None:
            msg = _check_text(engine.get("engine_args"))
            if msg:
                issues.append(f"engine.engine_args: {msg}")
            elif (len(engine["engine_args"]) > 300
                  or CONTROL_RE.search(engine["engine_args"])):
                issues.append("engine.engine_args must be <= 300 characters "
                              "without control characters")
        placement = engine.get("placement")
        if placement is None:
            if not _listed_missing(missing, "placement", "engine.placement"):
                issues.append("engine.placement: null value must be listed "
                              "in missing[]")
        elif not isinstance(placement, dict):
            issues.append("engine.placement must be an object")
        else:
            for key in ("gpu0_gib", "ram_gib", "file_gib"):
                field(placement, key, "engine.placement", _check_ge0_num)
            field(placement, "source", "engine.placement", _check_text)

    engine_fields = data.get("engine_fields")
    if engine_fields is not None:
        if not isinstance(engine_fields, dict):
            issues.append("engine_fields must be an object")
        else:
            for name, entries in engine_fields.items():
                if name not in ENGINE_FIELD_ALIASES:
                    issues.append(f"engine_fields.{name}: unknown engine field")
                    continue
                if name in ("ple_rc_hit_pct", "ple_rc_fill_pct"):
                    issues.append(
                        f"engine_fields.{name}: per-phase PLE row-cache values "
                        "are not available from a Basalt serve log; keep them "
                        "in missing[] until the Basalt serve change")
                entries = entries if isinstance(entries, list) else [entries]
                if not entries:
                    issues.append(f"engine_fields.{name} must not be empty")
                for j, entry in enumerate(entries):
                    label = f"engine_fields.{name}[{j}]"
                    if not isinstance(entry, dict):
                        issues.append(f"{label} must be an object")
                        continue
                    if not _is_text(entry.get("phase")):
                        issues.append(f"{label}.phase must be a non-empty string")
                    if not _valid_pct(entry.get("value")):
                        issues.append(f"{label}.value must be a number 0-100")
                    if not _is_text(entry.get("source")):
                        issues.append(f"{label}.source must be a non-empty string")
                    if "n" in entry and not (_is_int(entry["n"]) and entry["n"] >= 1):
                        issues.append(f"{label}.n must be an integer >= 1")
                    for key in ("hits", "lookups"):
                        if key in entry and not (_is_int(entry[key])
                                                 and entry[key] >= 0):
                            issues.append(f"{label}.{key} must be an integer >= 0")
    return issues


def load_server_adapter(path: str | Path) -> dict:
    """Read, parse and strictly validate one ``server-adapter/1`` JSON file."""
    try:
        text = Path(path).read_text(encoding="utf-8")
    except OSError as exc:
        raise AdapterError([f"cannot read {path}: {exc}"]) from exc
    try:
        data = _loads_strict(text)
    except ValueError as exc:
        raise AdapterError([f"JSON parse error: {exc}"]) from exc
    issues = validate_server_adapter(data)
    if issues:
        raise AdapterError(issues)
    return data


def resolve_model_name(name: Any, model_map: dict[str, str] | None = None) -> str | None:
    """Map an endpoint/BetterBench model name to the Basalt registry name."""
    if not isinstance(name, str) or not name.strip():
        return None
    if name in MODELS:
        return name
    table = dict(MODEL_ALIASES)
    if model_map:
        table.update(model_map)
    if name in table:
        candidate = table[name]
        return candidate if candidate in MODELS else None
    low = name.lower()
    for key, candidate in table.items():
        if str(key).lower() == low:
            return candidate if candidate in MODELS else None
    matches = [m for m in MODELS if m.lower() == low]
    return matches[0] if len(matches) == 1 else None


def _ordered(d: dict, order: tuple[str, ...]) -> dict:
    return {**{k: d[k] for k in order if k in d},
            **{k: v for k, v in d.items() if k not in order}}


def _strip_model_arg(args: str) -> str:
    """Drop ``--model <path>`` (or ``--model=<path>``) from engine argv."""
    tokens = args.split()
    out: list[str] = []
    skip_next = False
    for token in tokens:
        if skip_next:
            skip_next = False
            continue
        if token == "--model":
            skip_next = True
            continue
        if token.startswith("--model="):
            continue
        out.append(token)
    return " ".join(out)


def _cold_prefill_tps(results: dict, depth: int) -> tuple[float | None, str | None]:
    rows = results.get("prefill") or []
    for row in rows:
        if not isinstance(row, dict) or row.get("skipped"):
            continue
        if row.get("target_depth") != depth:
            continue
        if not row.get("cold_first"):
            return None, "cold_first missing"
        if row.get("cacheable") is True:
            return None, "prefill was cacheable (warm)"
        timings = row.get("timings")
        if not isinstance(timings, dict):
            cf = row.get("cold_first")
            timings = cf.get("timings") if isinstance(cf, dict) else None
        if not isinstance(timings, dict):
            return None, "engine timings not recorded"
        if timings.get("cache_n") != 0:
            return None, "timings cache_n is not 0"
        value = timings.get("prompt_per_second")
        if not (_is_num(value) and float(value) > 0):
            return None, "timings.prompt_per_second missing"
        return float(value), None
    return None, f"no prefill row for depth {depth}"


def _fixture_engine_stats(results: dict, fixture: str) -> dict:
    """Sum engine timings for one decode fixture; never uses client clocks."""
    stats = {
        "predicted_n": 0.0, "predicted_ms": 0.0, "records": 0,
        "draft_n": 0.0, "draft_accepted": 0.0, "draft_windows": 0.0,
        "draft_n_reported": False, "draft_accepted_reported": False,
        "draft_windows_reported": False,
    }
    records = (results.get("single_stream") or {}).get(fixture) or []
    for rec in records:
        if not isinstance(rec, dict) or not rec.get("ok"):
            continue
        timings = rec.get("timings")
        if not isinstance(timings, dict):
            continue
        pn, pm = timings.get("predicted_n"), timings.get("predicted_ms")
        if (_is_num(pn) and float(pn) > 0
                and _is_num(pm) and float(pm) > 0):
            stats["predicted_n"] += float(pn)
            stats["predicted_ms"] += float(pm)
            stats["records"] += 1
        dn = timings.get("draft_n")
        acc = timings.get("draft_n_accepted")
        win = timings.get("decode_windows")
        if _is_num(dn) and float(dn) >= 0:
            stats["draft_n_reported"] = True
            stats["draft_n"] += float(dn)
        if _is_num(acc) and float(acc) >= 0:
            stats["draft_accepted_reported"] = True
            stats["draft_accepted"] += float(acc)
        if _is_num(win) and float(win) > 0:
            stats["draft_windows_reported"] = True
            stats["draft_windows"] += float(win)
    return stats


def map_community_row(results: dict, adapter: dict, *, submitter: str,
                      notes: str | None = None,
                      model_map: dict[str, str] | None = None) -> dict:
    """Map Results Schema 3 + adapter to a community row without invention.

    Returns ``row`` (only supplied fields, canonical key order),
    ``missing_required`` / ``missing_optional`` (community columns that could
    not be supplied), ``not_supplied`` (column -> literal ``not supplied``),
    ``refusals`` (explicit refusal reasons) and ``can_export`` (True only when
    nothing required is missing and no rule refused the export).
    """
    issues = validate_server_adapter(adapter)
    if issues:
        raise AdapterError(issues)
    if not isinstance(results, dict):
        raise ValueError("results must be a JSON object")

    env = results.get("env") if isinstance(results.get("env"), dict) else {}
    missing_set = set(adapter.get("missing") or [])
    row: dict[str, Any] = {}
    missing_required: list[str] = []
    missing_optional: list[str] = []
    not_supplied: dict[str, str] = {}
    refusals: list[str] = []

    def unsupplied(column: str, required: bool = False) -> None:
        target = missing_required if required else missing_optional
        if column not in target:
            target.append(column)
        not_supplied[column] = MISSING

    def adapter_value(section: dict, key: str, column: str,
                      required: bool) -> Any:
        value = section.get(key)
        if value is None or key in missing_set:
            unsupplied(column, required)
            return None
        return value

    # submitter / date / preset
    if (not _is_text(submitter) or len(submitter) > 40
            or re.search(r"\s", submitter) or CONTROL_RE.search(submitter)
            or submitter == PLACEHOLDER):
        refusals.append("submitter must be one name, <= 40 characters, "
                        "without whitespace or control characters")
        unsupplied("submitter", True)
    else:
        row["submitter"] = submitter

    raw_ts = env.get("timestamp")
    date_str = raw_ts[:10] if isinstance(raw_ts, str) else None
    date_ok = False
    if isinstance(date_str, str) and DATE_RE.fullmatch(date_str):
        try:
            _dt.date.fromisoformat(date_str)
            date_ok = True
        except ValueError:
            date_ok = False
    if date_ok:
        row["date"] = date_str
    else:
        refusals.append("env.timestamp does not yield a valid YYYY-MM-DD date")
        unsupplied("date", True)

    row["preset"] = "community-1"

    # model
    registry_name = resolve_model_name(env.get("model"), model_map)
    if registry_name is None:
        refusals.append(
            f"model {env.get('model')!r} is not in the Basalt MODELS allowlist; "
            "export refused")
        unsupplied("model", True)
    else:
        row["model"] = registry_name

    # adapter engine / guest fields
    eng = adapter["engine"]
    guest = adapter["guest"]

    commit = adapter_value(eng, "build_commit", "commit", True)
    if commit is not None:
        row["commit"] = commit
    version = adapter_value(eng, "binary_version", "engine_version", False)
    if version is not None:
        row["engine_version"] = version
    quant = adapter_value(eng, "quant", "quant", True)
    if quant is not None:
        row["quant"] = quant
    kv = adapter_value(eng, "kv", "kv", True)
    if kv is not None:
        if kv not in KV_FORMATS:
            refusals.append(f"kv {kv!r} is not in KV_FORMATS; export refused")
            unsupplied("kv", True)
        else:
            row["kv"] = kv

    os_name = adapter_value(guest, "os", "os", True)
    if os_name is not None:
        if os_name not in SYSTEMS:
            refusals.append(f"os {os_name!r} is not one of {SYSTEMS}; "
                            "export refused")
            unsupplied("os", True)
        else:
            row["os"] = os_name
    ram_gib = adapter_value(guest, "ram_gib", "ram_gib", True)
    if ram_gib is not None:
        row["ram_gib"] = ram_gib
    cpu = adapter_value(guest, "cpu", "cpu", False)
    if cpu is not None:
        if len(cpu) > 80 or CONTROL_RE.search(cpu):
            refusals.append("cpu must be <= 80 characters without control "
                            "characters")
            unsupplied("cpu", False)
        else:
            row["cpu"] = cpu

    # GPUs
    row_gpus: list[dict[str, Any]] = []
    out_of_machine = {
        "ram_gbps": "no adapter query; left out",
        "gpus[].h2d_gbps": "no nvidia-smi query (native link probe only); "
                           "left out",
    }
    for column, _reason in out_of_machine.items():
        unsupplied(column, False)

    for i, gpu in enumerate(adapter["gpus"]):
        og: dict[str, Any] = {}
        for column, src_key, required in (
                ("name", "name", True),
                ("vram_gib", "vram_gib", True),
                ("power_w", "power_limit_w", True)):
            value = adapter_value(gpu, src_key, f"gpus[{i}].{column}", required)
            if value is not None:
                og[column] = value
        pcie = gpu.get("pcie")
        if isinstance(pcie, dict) and "pcie" not in missing_set:
            link = adapter_value(pcie, "max", f"gpus[{i}].pcie", False)
            if link is not None:
                og["pcie"] = link
        else:
            unsupplied(f"gpus[{i}].pcie", False)
        sampler = gpu.get("sampler")
        if isinstance(sampler, dict) and "sampler" not in missing_set:
            for column in ("sm_mhz", "mem_mhz"):
                metric = sampler.get(column)
                peak = metric.get("peak") if isinstance(metric, dict) else None
                if peak is None or column in missing_set:
                    unsupplied(f"gpus[{i}].{column}", False)
                else:
                    og[column] = peak
        else:
            for column in ("sm_mhz", "mem_mhz"):
                unsupplied(f"gpus[{i}].{column}", False)
        row_gpus.append(_ordered(og, GPU_ORDER))
    row["gpus"] = row_gpus

    # Prefill at 16k and 64k from cold engine timings only.
    for depth, column in ((16000, "prefill_16k_tps"),
                          (64000, "prefill_64k_tps")):
        tps, reason = _cold_prefill_tps(results, depth)
        if tps is None:
            refusals.append(
                f"{column}: {reason}; engine timings.prompt_per_second "
                "(cold_first, cache_n == 0) missing, client pp_tps is not "
                "substitutable; export refused")
            unsupplied(column, True)
        else:
            row[column] = tps

    # Decode fixtures and optional draft fields from engine timings only.
    fixture_rates: dict[str, float] = {}
    total_n = 0.0
    total_ms = 0.0
    for fixture in TEST_FIXTURES:
        stats = _fixture_engine_stats(results, fixture)
        if stats["records"] > 0 and stats["predicted_ms"] > 0:
            rate = 1000.0 * stats["predicted_n"] / stats["predicted_ms"]
            fixture_rates[fixture] = rate
            row[f"decode_{fixture}_tps"] = rate
            total_n += stats["predicted_n"]
            total_ms += stats["predicted_ms"]
        else:
            unsupplied(f"decode_{fixture}_tps", False)
            refusals.append(
                f"decode_{fixture}_tps: engine timings.predicted_n/"
                "predicted_ms missing; client clocks are not substitutable; "
                "export refused")
        if stats["draft_n_reported"] and stats["draft_n"] > 0:
            if stats["draft_accepted_reported"]:
                row[f"accept_{fixture}_pct"] = (
                    100.0 * stats["draft_accepted"] / stats["draft_n"])
            else:
                unsupplied(f"accept_{fixture}_pct", False)
            if stats["draft_windows_reported"] and stats["draft_windows"] > 0:
                row[f"draft_len_{fixture}"] = (
                    stats["draft_n"] / stats["draft_windows"])
            else:
                unsupplied(f"draft_len_{fixture}", False)
        else:
            unsupplied(f"accept_{fixture}_pct", False)
            unsupplied(f"draft_len_{fixture}", False)

    if len(fixture_rates) == len(TEST_FIXTURES) and total_ms > 0:
        rate = 1000.0 * total_n / total_ms
        lo, hi = min(fixture_rates.values()), max(fixture_rates.values())
        row["decode_tps"] = min(max(rate, lo), hi)
    else:
        unsupplied("decode_tps", True)

    # engine_args from the adapter only (never BetterBench argv), no --model.
    engine_args = adapter_value(eng, "engine_args", "engine_args", False)
    if engine_args is not None:
        cleaned = _strip_model_arg(engine_args)
        if not cleaned or len(cleaned) > 300 or CONTROL_RE.search(cleaned):
            refusals.append("engine_args is empty, > 300 characters or has "
                            "control characters after removing --model")
            unsupplied("engine_args", False)
        else:
            row["engine_args"] = cleaned

    if notes is not None:
        if (not isinstance(notes, str) or len(notes) > 200
                or CONTROL_RE.search(notes)):
            refusals.append("notes must be a string of at most 200 characters "
                            "without control characters")
        else:
            row["notes"] = notes

    # Safety net: every community REQUIRED column is either mapped or listed.
    for column in sorted(REQUIRED_COMMUNITY):
        if column not in row and column not in missing_required:
            unsupplied(column, True)

    row = _ordered(row, ROW_ORDER)
    return {
        "row": row,
        "missing_required": missing_required,
        "missing_optional": missing_optional,
        "not_supplied": not_supplied,
        "refusals": refusals,
        "adapter_missing": sorted(missing_set),
        "can_export": not missing_required and not refusals,
    }

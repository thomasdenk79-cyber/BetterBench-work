"""Server KV/expert/PLE telemetry collector (P0-4 S-step, stdlib only).

Polls a Basalt-compatible engine at 1 Hz: ``GET /metrics`` JSON first
(``?format=prometheus`` as the fallback when JSON is unavailable or not JSON)
plus ``GET /health`` and ``GET /v1/status`` at run start/end and on a detected
context/ceiling change.  It also plugs into the B3 ``telemetry_provider`` seam
(:func:`betterbench.trajectory._observe_telemetry`) and exports the complete
sample/probe series for the runner document (``doc["telemetry"]``).

Honesty rules (contract P0-4):

* Missing fields are ``None`` with an explicit reason in ``missing[]``.  In
  particular ``kv_capacity_tokens`` is only filled when the engine actually
  emits it; an absent capacity is reported as ``engine does not implement
  kv_ceiling()`` and is never proxied from ``max_context``/``max_positions``.
* ``kv_used_tokens / kv_capacity_tokens > 1`` is preserved as an ``anomaly``
  and never clamped.
* ``kv_free_tokens`` is derived only when unit and scope match and the
  capacity is positive; it is marked ``kv_free_derived: true`` and is never
  claimed to be a physically measured KV-free figure.
* Endpoint errors/timeouts never crash the run: the sample is ``unknown`` with
  the error as its reason, and the trajectory finishes normally.
"""
from __future__ import annotations

import json
import re
import threading
import time
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit, urlunsplit
from urllib.request import Request, urlopen

SCHEMA = "server-kv-telemetry/1"
PROVIDER_VERSION = "basalt-telemetry/1"
DEFAULT_POLL_INTERVAL_S = 1.0
DEFAULT_TIMEOUT_S = 2.0
UNIT_TOKENS = "tokens"
CAPACITY_MISSING_REASON = "engine does not implement kv_ceiling()"
SOURCE_JSON = "metrics-json:/metrics"
SOURCE_PROM = "prometheus:/metrics?format=prometheus"
SOURCE_HEALTH = "health:/health"
SOURCE_STATUS = "v1-status:/v1/status"

TRACKED_FIELDS = (
    "kv_used_tokens", "kv_capacity_tokens", "kv_refused", "preempted",
    "preemptions", "expert_total", "vram_parts", "context_limited",
    "elastic_kv_ceiling",
)


class CollectorError(RuntimeError):
    """One HTTP endpoint could not be read/parsed."""


def _num(value: Any) -> float | int | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if value != value or value in (float("inf"), float("-inf")):
        return None
    return value


def _int(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value


def resolve_base(endpoint: str) -> str:
    """Resolve the origin base of an engine endpoint explicitly.

    ``http://host:port/v1`` and ``http://host:port`` both map to
    ``http://host:port``; no ``/v1`` prefix is assumed or appended for
    ``/metrics``, ``/health`` or ``/v1/status``.
    """
    parts = urlsplit(str(endpoint).strip())
    if parts.scheme not in ("http", "https") or not parts.netloc:
        raise ValueError(f"unsupported engine endpoint: {endpoint!r}")
    path = parts.path.rstrip("/")
    if path.endswith("/v1"):
        path = path[:-3]
    path = path.rstrip("/")
    return urlunsplit((parts.scheme, parts.netloc, path, "", ""))


def _http_get(url: str, timeout: float, *, accept: str | None = None,
              api_key: str | None = None) -> tuple[str, str]:
    """GET one URL; returns (text, content_type) or raises CollectorError."""
    headers = {}
    if accept:
        headers["Accept"] = accept
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = Request(url, headers=headers, method="GET")
    try:
        with urlopen(req, timeout=timeout) as resp:
            status = getattr(resp, "status", 200)
            if status != 200:
                raise CollectorError(f"HTTP {status} from {url}")
            ctype = resp.headers.get("Content-Type", "")
            body = resp.read()
    except HTTPError as exc:
        raise CollectorError(f"HTTP {exc.code} from {url}") from exc
    except (URLError, TimeoutError, OSError, ValueError) as exc:
        reason = getattr(exc, "reason", exc)
        raise CollectorError(f"GET {url} failed: {reason}") from exc
    try:
        return body.decode("utf-8", "replace"), ctype
    except Exception as exc:  # pragma: no cover - decode with replace cannot fail
        raise CollectorError(f"GET {url} decode failed: {exc}") from exc


def _get_json(url: str, timeout: float, *, api_key: str | None = None) -> dict:
    text, _ = _http_get(url, timeout, accept="application/json", api_key=api_key)
    try:
        doc = json.loads(text)
    except ValueError as exc:
        raise CollectorError(f"GET {url} returned invalid JSON: {exc}") from exc
    if not isinstance(doc, dict):
        raise CollectorError(f"GET {url} returned JSON {type(doc).__name__}, expected object")
    return doc


# --------------------------------------------------------------------------- #
# Parsers (raw field extraction only; normalization happens separately)
# --------------------------------------------------------------------------- #
def _refused_parts(value: Any) -> tuple[int | None, dict | None]:
    if isinstance(value, dict):
        by_reason: dict[str, int | float] = {}
        for key, val in value.items():
            v = _num(val)
            if v is not None:
                by_reason[str(key)] = v
        if not by_reason:
            return None, None
        return sum(by_reason.values()), by_reason
    v = _num(value)
    return (v, None) if v is not None else (None, None)


def _first_number(*values: Any) -> int | float | None:
    for value in values:
        v = _num(value)
        if v is not None:
            return v
    return None


def _lookup_nested(doc: dict, names: tuple[str, ...]) -> Any:
    """First present non-None value among top-level/counters/engine/live paths."""
    for container_name in ("", "counters", "engine", "live"):
        container = doc if not container_name else doc.get(container_name)
        if not isinstance(container, dict):
            continue
        for name in names:
            if name in container and container[name] is not None:
                return container[name]
    return None


def parse_metrics_json(doc: dict) -> dict:
    """Map one ``GET /metrics`` JSON document to raw collector fields."""
    if not isinstance(doc, dict):
        raise CollectorError("metrics JSON is not an object")
    engine = doc.get("engine") if isinstance(doc.get("engine"), dict) else {}
    live = doc.get("live") if isinstance(doc.get("live"), dict) else {}
    kv = live.get("kv") if isinstance(live.get("kv"), dict) else {}
    counters = doc.get("counters") if isinstance(doc.get("counters"), dict) else {}

    used = _num(kv.get("used_tokens"))
    capacity = _num(kv.get("capacity_tokens"))
    elastic = _first_number(engine.get("elastic_kv_ceiling"),
                            doc.get("elastic_kv_ceiling"))
    context_limited = doc.get("context_limited")
    if not isinstance(context_limited, bool):
        context_limited = None

    refused_raw = _lookup_nested(doc, ("kv_refused", "kv_refused_total"))
    # live.kv.refused is also accepted when present
    if refused_raw is None:
        refused_raw = kv.get("refused")
    kv_refused, by_reason = _refused_parts(refused_raw)

    preempted = _first_number(live.get("preempted"), engine.get("preempted"),
                              counters.get("preempted"))
    preemptions_raw = _first_number(engine.get("preemptions"),
                                    live.get("preemptions"),
                                    counters.get("preemptions_total"),
                                    doc.get("preemptions"))
    if preemptions_raw is None and isinstance(engine.get("preemptions"), dict):
        preemptions_raw = _num(engine["preemptions"].get("count"))
    if preemptions_raw is None and isinstance(counters.get("preemptions"), dict):
        preemptions_raw = _num(counters["preemptions"].get("count"))

    expert_total = _first_number(engine.get("expert_total"),
                                 counters.get("experts"))
    spill = engine.get("spill")
    experts_spilled = None
    if isinstance(spill, dict):
        experts_spilled = _num(spill.get("experts"))
    elif _num(spill) is not None:
        experts_spilled = _num(spill)
    if experts_spilled is None:
        experts_spilled = _first_number(engine.get("experts_spilled"),
                                        counters.get("experts_spilled"))
    resident_bytes = _first_number(
        (engine.get("ram_experts_mib") << 20)
        if isinstance(engine.get("ram_experts_mib"), int)
        and not isinstance(engine.get("ram_experts_mib"), bool)
        and engine.get("ram_experts_mib") >= 0 else None,
        engine.get("expert_resident_bytes"),
        counters.get("expert_resident_bytes"))
    lookups_raw = _lookup_nested(doc, ("expert_lookups", "expert_lookups_total"))
    lookups = None
    if isinstance(lookups_raw, dict):
        lookups = {str(k): v for k, v in lookups_raw.items()
                   if _num(v) is not None}

    gpus_raw = ((doc.get("hardware") or {}).get("gpus")
                if isinstance(doc.get("hardware"), dict) else None)
    gpus: list[dict] = []
    if isinstance(gpus_raw, list):
        for i, g in enumerate(gpus_raw):
            if not isinstance(g, dict):
                continue
            parts = g.get("vram_parts")
            parts_clean = None
            if isinstance(parts, dict):
                parts_clean = {str(k): v for k, v in parts.items()
                               if _num(v) is not None}
            entry = {"gpu": i, "name": g.get("name")}
            if parts_clean:
                entry["vram_parts"] = parts_clean
            if _num(g.get("expert_slots")) is not None:
                entry["expert_slots"] = _num(g.get("expert_slots"))
            if "peer_slots" in g:
                entry["peer_slots"] = g.get("peer_slots")
            if len(entry) > 2 or entry.get("name") is not None:
                gpus.append(entry)
    vram_parts = gpus or None

    return {
        "source": SOURCE_JSON,
        "model": engine.get("model") or doc.get("model"),
        "max_context": _first_number(engine.get("max_context"),
                                     doc.get("max_context")),
        "kv_used_tokens": used,
        "kv_capacity_tokens": capacity,
        "kv_refused": kv_refused,
        "kv_refused_by_reason": by_reason,
        "preempted": preempted,
        "preemptions": preemptions_raw,
        "expert_total": expert_total,
        "experts_spilled": experts_spilled,
        "expert_resident_bytes": resident_bytes,
        "expert_lookups": lookups,
        "vram_parts": vram_parts,
        "experts_map": doc.get("experts_map"),
        "elastic_kv_ceiling": elastic,
        "context_limited": context_limited,
    }


_PROM_LINE = re.compile(
    r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{([^}]*)\})?\s+([^\s]+)(?:\s+.*)?$")
_PROM_LABEL = re.compile(
    r'([a-zA-Z_][a-zA-Z0-9_]*)\s*=\s*"((?:\\.|[^"\\])*)"')


def _parse_labels(raw: str | None) -> dict[str, str]:
    labels: dict[str, str] = {}
    if not raw:
        return labels
    for match in _PROM_LABEL.finditer(raw):
        val = match.group(2)
        val = (val.replace('\\"', '"').replace("\\n", "\n")
               .replace("\\\\", "\\"))
        labels[match.group(1)] = val
    return labels


def parse_prometheus_text(text: str, *, model: str | None = None) -> dict:
    """Map Prometheus text exposition from ``/metrics`` to raw fields.

    Model scope is never mixed: when ``model`` is given only series whose
    ``model_name`` matches (or series without the label) are used.  Multiple
    distinct ``model_name`` labels without a model filter raise an ambiguous
    scope error instead of summing unrelated models.
    """
    series: dict[str, list[tuple[dict[str, str], float]]] = {}
    for raw_line in (text or "").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        m = _PROM_LINE.match(line)
        if not m:
            continue
        name, labels_raw, value_raw = m.group(1), m.group(2), m.group(3)
        try:
            value = float(value_raw)
        except ValueError:
            continue
        if value != value or value in (float("inf"), float("-inf")):
            continue
        series.setdefault(name, []).append((_parse_labels(labels_raw), value))

    def rows(metric: str) -> list[tuple[dict[str, str], float]]:
        items = series.get(metric, [])
        if not items:
            return []
        if model is not None:
            matched = [it for it in items
                       if it[0].get("model_name") in (None, model)]
            return matched
        names = {it[0].get("model_name") for it in items
                 if it[0].get("model_name") is not None}
        if len(names) > 1:
            raise CollectorError(
                "ambiguous model scope in Prometheus metrics: "
                + ", ".join(sorted(names)))
        return items

    used_rows = rows("basalt_kv_cache_used_tokens")
    cap_rows = rows("basalt_kv_cache_capacity_tokens")
    used = sum(v for _, v in used_rows) if used_rows else None
    capacity = sum(v for _, v in cap_rows) if cap_rows else None

    refused_rows = rows("basalt_kv_refused_total")
    kv_refused = None
    by_reason = None
    if refused_rows:
        by_reason = {}
        for labels, value in refused_rows:
            reason = labels.get("reason") or "unknown"
            by_reason[reason] = by_reason.get(reason, 0) + value
        kv_refused = sum(by_reason.values())

    def total(metric: str) -> float | None:
        rs = rows(metric)
        return sum(v for _, v in rs) if rs else None

    preempted = total("basalt_requests_preempted")
    preemptions = total("basalt_preemptions_total")
    expert_total = total("basalt_experts")
    experts_spilled = total("basalt_experts_spilled")
    resident_bytes = total("basalt_ram_experts_bytes")

    lookups = None
    lookup_rows = rows("basalt_expert_lookups_total")
    if lookup_rows:
        lookups = {}
        for labels, value in lookup_rows:
            tier = labels.get("tier") or "unknown"
            lookups[tier] = lookups.get(tier, 0) + value

    gpu_entries: dict[str, dict] = {}

    def gpu_entry(labels: dict[str, str]) -> dict:
        gid = labels.get("gpu") or "0"
        entry = gpu_entries.setdefault(gid, {
            "gpu": int(gid) if str(gid).isdigit() else gid,
            "name": labels.get("name"),
        })
        if entry.get("name") is None and labels.get("name"):
            entry["name"] = labels["name"]
        return entry

    for labels, value in rows("basalt_gpu_memory_part_bytes"):
        part = labels.get("part")
        if not part:
            continue
        entry = gpu_entry(labels)
        entry.setdefault("vram_parts", {})[part] = value
    for labels, value in rows("basalt_gpu_expert_slots"):
        gpu_entry(labels)["expert_slots"] = value
    vram_parts = [gpu_entries[k] for k in sorted(gpu_entries)] or None

    detected_model = None
    for items in series.values():
        names = {it[0].get("model_name") for it in items
                 if it[0].get("model_name") is not None}
        if len(names) == 1:
            detected_model = next(iter(names))
            break
    if model is not None:
        detected_model = model

    return {
        "source": SOURCE_PROM,
        "model": detected_model,
        "max_context": None,
        "kv_used_tokens": used,
        "kv_capacity_tokens": capacity,
        "kv_refused": kv_refused,
        "kv_refused_by_reason": by_reason,
        "preempted": preempted,
        "preemptions": preemptions,
        "expert_total": expert_total,
        "experts_spilled": experts_spilled,
        "expert_resident_bytes": resident_bytes,
        "expert_lookups": lookups,
        "vram_parts": vram_parts,
        "experts_map": None,
        "elastic_kv_ceiling": None,
        "context_limited": None,
    }


def parse_health(doc: dict) -> dict:
    if not isinstance(doc, dict):
        raise CollectorError("health JSON is not an object")
    ctx = doc.get("context_limited")
    return {
        "source": SOURCE_HEALTH,
        "status": doc.get("status"),
        "model": doc.get("model"),
        "max_context": _num(doc.get("max_context")),
        "loaded": doc.get("loaded"),
        "loading": doc.get("loading"),
        "context_limited": ctx if isinstance(ctx, bool) else None,
    }


def parse_v1_status(doc: dict) -> dict:
    if not isinstance(doc, dict):
        raise CollectorError("v1-status JSON is not an object")
    context = doc.get("context") if isinstance(doc.get("context"), dict) else {}
    conc = (doc.get("concurrency")
            if isinstance(doc.get("concurrency"), dict) else {})
    return {
        "source": SOURCE_STATUS,
        "model": doc.get("model"),
        "loaded": doc.get("loaded"),
        "started": _num(doc.get("started")),
        "context_native": _num(context.get("native")),
        "max_positions": _num(context.get("max_positions")),
        "elastic_kv_ceiling": _num(context.get("elastic_kv_ceiling")),
        "concurrency": {
            "serving": _num(conc.get("serving")),
            "requested": _num(conc.get("requested")),
            "running": _num(conc.get("running")),
            "queued": _num(conc.get("queued")),
            "preempted": _num(conc.get("preempted")),
            "preemptions": _num(conc.get("preemptions")),
        },
    }


# --------------------------------------------------------------------------- #
# Normalization
# --------------------------------------------------------------------------- #
def _missing(missing: list[dict], field: str, reason: str) -> None:
    if not any(entry.get("field") == field for entry in missing):
        missing.append({"field": field, "reason": reason})


def normalize_sample(metrics: dict | None, *, t_ns: int, model: str | None = None,
                     health: dict | None = None, status: dict | None = None,
                     source: str | None = None, error: str | None = None,
                     unit: str = UNIT_TOKENS,
                     expected_unit: str = UNIT_TOKENS,
                     expected_scope: str | None = None,
                     interval_ns: int | None = None,
                     capacity_missing_reason: str = CAPACITY_MISSING_REASON
                     ) -> dict:
    """Normalize parsed metrics/probes into one honest provenance sample."""
    missing: list[dict] = []
    metrics = metrics or {}
    source = (metrics.get("source") or source
              or SOURCE_JSON)
    model_name = metrics.get("model") or (health or {}).get("model") \
        or (status or {}).get("model") or model
    scope = f"model:{model_name}" if model_name else "model:unknown"

    if error:
        reason = error
        for field in TRACKED_FIELDS + ("kv_free_tokens",):
            _missing(missing, field, error)
        return {
            "t_ns": int(t_ns), "source": source, "unit": unit, "scope": scope,
            "interval_ns": interval_ns, "provider_version": PROVIDER_VERSION,
            "status": "unknown", "validity": "unknown", "reason": reason,
            "available": False, "endpoint_error": error,
            "kv_used_tokens": None, "kv_capacity_tokens": None,
            "kv_free_tokens": None, "kv_free_derived": False,
            "kv_free_reason": error, "ratio": None,
            "kv_refused": None, "kv_refused_by_reason": None,
            "preempted": None, "preemptions": None,
            "expert_total": None, "experts_spilled": None,
            "expert_resident_bytes": None, "expert_lookups": None,
            "expert_counts": None, "vram_parts": None, "experts_map": None,
            "context_limited": None, "elastic_kv_ceiling": None,
            "max_context": None, "model": model_name,
            "missing": missing,
        }

    used = _num(metrics.get("kv_used_tokens"))
    capacity = _num(metrics.get("kv_capacity_tokens"))
    elastic = _num(metrics.get("elastic_kv_ceiling"))
    elastic_source = None
    if elastic is None and isinstance(status, dict):
        elastic = _num(status.get("elastic_kv_ceiling"))
        if elastic is not None:
            elastic_source = SOURCE_STATUS
    elif elastic is not None:
        elastic_source = source

    context_limited = metrics.get("context_limited")
    ctx_source = None
    if isinstance(context_limited, bool):
        ctx_source = source
    elif isinstance(health, dict) and isinstance(health.get("context_limited"), bool):
        context_limited = health["context_limited"]
        ctx_source = SOURCE_HEALTH
    else:
        context_limited = None

    max_context = _num(metrics.get("max_context"))
    if max_context is None and isinstance(health, dict):
        max_context = _num(health.get("max_context"))

    scope_actual_ok = expected_scope is None or expected_scope == scope
    unit_ok = (unit == expected_unit)

    if used is None:
        _missing(missing, "kv_used_tokens",
                 f"not emitted in {source} (no used-tokens series/counter)")
    if capacity is None:
        _missing(missing, "kv_capacity_tokens", capacity_missing_reason)
    if elastic is None:
        _missing(missing, "elastic_kv_ceiling",
                 capacity_missing_reason if capacity is None else
                 "not emitted by /v1/status.context or /metrics engine")
    if context_limited is None:
        _missing(missing, "context_limited",
                 "not reported by /health (context_limited absent)")
    if metrics.get("kv_refused") is None:
        _missing(missing, "kv_refused",
                 f"not emitted in {source} (basalt_kv_refused_total / "
                 "counters.kv_refused absent)")
    if metrics.get("preempted") is None:
        _missing(missing, "preempted",
                 f"not emitted in {source} (basalt_requests_preempted / "
                 "live.preempted absent)")
    if metrics.get("preemptions") is None:
        _missing(missing, "preemptions",
                 f"not emitted in {source} (basalt_preemptions_total / "
                 "engine.preemptions absent)")
    if metrics.get("expert_total") is None:
        _missing(missing, "expert_total",
                 f"not emitted in {source} (basalt_experts / "
                 "engine.expert_total absent)")
    if metrics.get("vram_parts") is None:
        _missing(missing, "vram_parts",
                 f"not emitted in {source} (basalt_gpu_memory_part_bytes / "
                 "hardware.gpus[].vram_parts absent)")

    ratio = None
    free = None
    free_reason = None
    if used is not None and capacity is not None and capacity > 0:
        ratio = used / capacity  # anomalies (>1) preserved, never clamped
        if unit_ok and scope_actual_ok:
            free = capacity - used
        else:
            free_reason = ("unit/scope mismatch: free not derived "
                           f"(unit={unit}, scope={scope})")
    elif capacity is not None and capacity <= 0:
        free_reason = "non-positive KV capacity: free not derived"
    elif capacity is None:
        free_reason = capacity_missing_reason
    elif used is None:
        free_reason = f"kv_used_tokens missing in {source}"

    if free is not None:
        free_derived = True
        free_missing_reason = None
    else:
        free_derived = False
        free_missing_reason = free_reason or "derived free unavailable"
        _missing(missing, "kv_free_tokens", free_missing_reason)

    reason = None
    status_label = "ok"
    if not scope_actual_ok:
        status_label = "unknown"
        reason = (f"unit/scope mismatch: expected scope {expected_scope!r}, "
                  f"got {scope!r}")
        _missing(missing, "scope", reason)
    elif not unit_ok:
        status_label = "unknown"
        reason = f"unit mismatch: expected {expected_unit!r}, got {unit!r}"
        _missing(missing, "unit", reason)
    elif used is None:
        status_label = "unknown"
        reason = next(e["reason"] for e in missing
                      if e["field"] == "kv_used_tokens")
    elif capacity is None:
        status_label = "unknown"
        reason = capacity_missing_reason
    elif capacity <= 0:
        status_label = "unknown"
        reason = "non-positive KV capacity (capacity_tokens <= 0)"
    elif ratio is not None and ratio > 1:
        status_label = "anomaly"
        reason = ("kv_used_tokens > kv_capacity_tokens: anomaly preserved, "
                  "not clamped")

    sample = {
        "t_ns": int(t_ns), "source": source, "unit": unit, "scope": scope,
        "interval_ns": interval_ns, "provider_version": PROVIDER_VERSION,
        "status": status_label, "validity": status_label, "reason": reason,
        "available": True,
        "kv_used_tokens": used,
        "kv_capacity_tokens": capacity,
        "kv_free_tokens": free,
        "kv_free_derived": free_derived,
        "kv_free_reason": free_reason,
        "kv_free_source": ("derived: kv_capacity_tokens - kv_used_tokens "
                           "(matched unit and scope)" if free_derived else None),
        "ratio": ratio,
        "kv_refused": metrics.get("kv_refused"),
        "kv_refused_by_reason": metrics.get("kv_refused_by_reason"),
        "preempted": metrics.get("preempted"),
        "preemptions": metrics.get("preemptions"),
        "expert_total": metrics.get("expert_total"),
        "experts_spilled": metrics.get("experts_spilled"),
        "expert_resident_bytes": metrics.get("expert_resident_bytes"),
        "expert_lookups": metrics.get("expert_lookups"),
        "expert_counts": ({
            "total": metrics.get("expert_total"),
            "spilled": metrics.get("experts_spilled"),
            "resident_bytes": metrics.get("expert_resident_bytes"),
            "lookups": metrics.get("expert_lookups"),
        } if any(metrics.get(k) is not None for k in (
            "expert_total", "experts_spilled", "expert_resident_bytes",
            "expert_lookups")) else None),
        "vram_parts": metrics.get("vram_parts"),
        "experts_map": metrics.get("experts_map"),
        "context_limited": context_limited,
        "context_limited_source": ctx_source,
        "elastic_kv_ceiling": elastic,
        "elastic_kv_ceiling_source": elastic_source,
        "max_context": max_context,
        "model": model_name,
        "missing": missing,
    }
    return sample


# --------------------------------------------------------------------------- #
# Provider (trajectory telemetry_provider seam + 1-Hz poller)
# --------------------------------------------------------------------------- #
class BasaltTelemetryProvider:
    """1-Hz engine telemetry sampler usable as ``trajectory.telemetry_provider``."""

    def __init__(self, endpoint: str, model: str | None = None, *,
                 timeout_s: float = DEFAULT_TIMEOUT_S,
                 poll_interval_s: float = DEFAULT_POLL_INTERVAL_S,
                 clock_ns=None, expected_unit: str = UNIT_TOKENS,
                 expected_scope: str | None = None,
                 api_key: str | None = None,
                 capacity_missing_reason: str = CAPACITY_MISSING_REASON):
        self.endpoint = endpoint
        self.base_url = resolve_base(endpoint)
        self.model = model
        self.timeout_s = max(0.05, float(timeout_s))
        self.poll_interval_s = max(0.01, float(poll_interval_s))
        self._clock_ns = clock_ns or time.time_ns
        self.expected_unit = expected_unit
        self.expected_scope = expected_scope
        self.api_key = api_key
        self.capacity_missing_reason = capacity_missing_reason
        self._samples: list[dict] = []
        self._probes: list[dict] = []
        self._latest_health: dict | None = None
        self._latest_status: dict | None = None
        self._probe_signature = None
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._active = False

    # -- description ------------------------------------------------------- #
    def describe(self) -> dict:
        return {
            "provider": "basalt-server-kv",
            "version": PROVIDER_VERSION,
            "endpoint_base": self.base_url,
            "model": self.model,
            "timeout_s": self.timeout_s,
            "poll_interval_s": self.poll_interval_s,
            "metrics": "/metrics JSON first, /metrics?format=prometheus fallback",
            "probes": [SOURCE_HEALTH, SOURCE_STATUS],
            "probe_policy": ("/health + /v1/status at start/end and when "
                             "model/max_context/elastic_kv_ceiling changes"),
            "units": "tokens / bytes / counters as reported by engine",
            "schema": SCHEMA,
        }

    # -- URLs -------------------------------------------------------------- #
    def _url(self, path: str) -> str:
        return self.base_url + path

    # -- endpoint reads ---------------------------------------------------- #
    def _fetch_metrics(self) -> tuple[dict | None, str | None, str]:
        json_url = self._url("/metrics")
        json_err = None
        try:
            doc = _get_json(json_url, self.timeout_s, api_key=self.api_key)
            if (isinstance(doc.get("error"), (dict, str))
                    and not any(k in doc for k in ("engine", "live",
                                                   "hardware"))):
                raise CollectorError(
                    f"GET {json_url} returned error object: {doc.get('error')}")
            return parse_metrics_json(doc), None, SOURCE_JSON
        except CollectorError as exc:
            json_err = str(exc)
        prom_url = self._url("/metrics?format=prometheus")
        try:
            text, _ = _http_get(prom_url, self.timeout_s,
                                accept="text/plain", api_key=self.api_key)
            return (parse_prometheus_text(text, model=self.model), None,
                    SOURCE_PROM)
        except (CollectorError, ValueError) as exc:
            prom_err = str(exc)
        error = (f"metrics scrape failed: JSON ({json_err}); "
                 f"Prometheus ({prom_err})")
        return None, error, SOURCE_JSON

    def _probe_control(self, now_ns: int) -> dict:
        """Read /health and /v1/status (start/end/change) without raising."""
        health_entry: dict
        try:
            doc = _get_json(self._url("/health"), self.timeout_s,
                            api_key=self.api_key)
            health_entry = parse_health(doc)
            health_entry["t_ns"] = int(now_ns)
            health_entry["available"] = True
            with self._lock:
                self._latest_health = health_entry
        except (CollectorError, ValueError) as exc:
            health_entry = {"source": SOURCE_HEALTH, "t_ns": int(now_ns),
                            "available": False, "status": "unknown",
                            "reason": f"health probe failed: {exc}",
                            "context_limited": None}
            with self._lock:
                self._latest_health = None
        status_entry: dict
        try:
            doc = _get_json(self._url("/v1/status"), self.timeout_s,
                            api_key=self.api_key)
            status_entry = parse_v1_status(doc)
            status_entry["t_ns"] = int(now_ns)
            status_entry["available"] = True
            with self._lock:
                self._latest_status = status_entry
        except (CollectorError, ValueError) as exc:
            status_entry = {"source": SOURCE_STATUS, "t_ns": int(now_ns),
                            "available": False, "status": "unknown",
                            "reason": f"v1-status probe failed: {exc}",
                            "elastic_kv_ceiling": None}
            with self._lock:
                self._latest_status = None
        event = {"t_ns": int(now_ns), "health": health_entry,
                 "status": status_entry}
        with self._lock:
            self._probes.append(event)
        return event

    def probe_control(self, now_ns: int | None = None) -> dict:
        """Explicit start/end control probe (also updates change signature)."""
        return self._probe_control(int(now_ns if now_ns is not None
                                       else self._clock_ns()))

    def _maybe_probe(self, metrics: dict | None, *, force: bool = False,
                     now_ns: int) -> None:
        sig = None
        if isinstance(metrics, dict):
            sig = (metrics.get("model"), metrics.get("max_context"),
                   metrics.get("elastic_kv_ceiling"))
        need = force or not self._probes
        if not need and sig is not None and sig != self._probe_signature:
            need = True
        if not need:
            return
        self._probe_control(now_ns)
        if sig is not None:
            self._probe_signature = sig

    # -- sampling ---------------------------------------------------------- #
    def poll_once(self, now_ns: int | None = None) -> dict:
        t_ns = int(now_ns if now_ns is not None else self._clock_ns())
        metrics, error, attempted_source = self._fetch_metrics()
        self._maybe_probe(metrics, force=False, now_ns=t_ns)
        with self._lock:
            health = dict(self._latest_health) if self._latest_health else None
            status = dict(self._latest_status) if self._latest_status else None
        sample = normalize_sample(
            metrics, t_ns=t_ns, model=self.model, health=health, status=status,
            source=attempted_source if metrics is None else None, error=error,
            unit=UNIT_TOKENS, expected_unit=self.expected_unit,
            expected_scope=self.expected_scope,
            interval_ns=int(self.poll_interval_s * 1e9),
            capacity_missing_reason=self.capacity_missing_reason)
        sample["endpoint"] = self.base_url
        with self._lock:
            self._samples.append(sample)
        return sample

    def _provider_payload(self, sample: dict) -> dict:
        payload = {
            "kv_used_tokens": sample["kv_used_tokens"],
            "kv_capacity_tokens": sample["kv_capacity_tokens"],
            "kv_used": sample["kv_used_tokens"],
            "kv_capacity": sample["kv_capacity_tokens"],
            "source": sample["source"],
            "unit": sample["unit"],
            "scope": sample["scope"],
            "t_ns": sample["t_ns"],
            "ratio": sample["ratio"],
            "expert_resident_bytes": sample["expert_resident_bytes"],
            "demand_hit_rate": None,
            "reason": sample["reason"],
            "expected_unit": sample["unit"],
            "expected_scope": sample["scope"],
            "kv_refused": sample["kv_refused"],
            "kv_refused_by_reason": sample["kv_refused_by_reason"],
            "preempted": sample["preempted"],
            "preemptions": sample["preemptions"],
            "expert_total": sample["expert_total"],
            "expert_counts": sample["expert_counts"],
            "expert_lookups": sample["expert_lookups"],
            "vram_parts": sample["vram_parts"],
            "context_limited": sample["context_limited"],
            "elastic_kv_ceiling": sample["elastic_kv_ceiling"],
            "missing": sample["missing"],
            "telemetry_status": sample["status"],
        }
        if sample["status"] == "unknown":
            payload["available"] = False
        return payload

    def sample(self, now_ns: int | None = None) -> dict:
        """Return one telemetry_provider sample for the trajectory seam.

        With a running 1-Hz background poller the latest sample is reused (no
        extra request per turn); without one a synchronous poll is performed
        so direct trajectory tests and single calls get a fresh sample.
        """
        if self._active:
            with self._lock:
                latest = self._samples[-1] if self._samples else None
            if latest is None:
                latest = self.poll_once(now_ns)
        else:
            latest = self.poll_once(now_ns)
        return self._provider_payload(latest)

    # -- background 1-Hz poller ------------------------------------------- #
    def start(self, now_ns: int | None = None) -> "BasaltTelemetryProvider":
        if self._active:
            return self
        t_ns = int(now_ns if now_ns is not None else self._clock_ns())
        self._active = True
        self._stop.clear()
        self.poll_once(t_ns)  # first poll performs the start /health+/v1/status probe

        def _loop() -> None:
            while not self._stop.wait(self.poll_interval_s):
                try:
                    self.poll_once(self._clock_ns())
                except Exception:
                    # poll_once already converts endpoint failures to unknown
                    # samples; never let the background thread die the run.
                    continue

        self._thread = threading.Thread(target=_loop, name="bb-server-kv",
                                        daemon=True)
        self._thread.start()
        return self

    def stop(self, now_ns: int | None = None) -> None:
        was_active = self._active
        self._stop.set()
        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=max(1.0, self.timeout_s * 2))
        self._thread = None
        self._active = False
        if was_active:
            self.probe_control(now_ns)

    def export_document(self) -> dict:
        """Export the collected series (timestamp + source per sample/probe)."""
        with self._lock:
            samples = [dict(s) for s in self._samples]
            probes = [json.loads(json.dumps(p, default=str)) for p in self._probes]
        status_counts = {"ok": 0, "anomaly": 0, "unknown": 0}
        sources: dict[str, int] = {}
        missing_counts: dict[str, int] = {}
        anomaly_samples: list[int] = []
        for sample in samples:
            st = sample.get("status") or "unknown"
            status_counts[st] = status_counts.get(st, 0) + 1
            src = sample.get("source") or "unknown"
            sources[src] = sources.get(src, 0) + 1
            if st == "anomaly":
                anomaly_samples.append(sample.get("t_ns"))
            for entry in sample.get("missing") or []:
                field = entry.get("field") or "unknown"
                missing_counts[field] = missing_counts.get(field, 0) + 1
        usable = [s for s in samples
                  if s.get("kv_used_tokens") is not None
                  or s.get("kv_capacity_tokens") is not None]
        available = bool(usable)
        last_reason = samples[-1].get("reason") if samples else None
        return {
            "schema": SCHEMA,
            "available": available,
            "reason": None if available else (
                last_reason or ("no telemetry samples collected"
                                if not samples else "no KV telemetry values")),
            "provider": self.describe(),
            "samples": samples,
            "probes": probes,
            "summary": {
                "sample_count": len(samples),
                "status": status_counts,
                "sources": sources,
                "missing_fields": missing_counts,
                "anomaly_samples": anomaly_samples,
                "probe_count": len(probes),
                "last_reason": last_reason,
            },
        }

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

import hashlib
import json
import re
import threading
import time
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit, urlunsplit
from urllib.request import Request, urlopen

SCHEMA = "server-kv-telemetry/1"
PROVIDER_VERSION = "basalt-telemetry/1"
DEFAULT_POLL_INTERVAL_S = 1.0
DEFAULT_TIMEOUT_S = 2.0
DEFAULT_STALE_AFTER_S = 3.0
DEFAULT_CLOCK_ID = "unix_epoch_ns:client"
UNIT_TOKENS = "tokens"
CAPACITY_MISSING_REASON = "engine does not implement kv_ceiling()"
REPLICA_REASON = "replica cannot speak for whole pool"
REPLICA_MARKER_ABSENT_REASON = (
    "replica marker absent: capacity cannot be verified as primary over HTTP")
EPOCH_DOMAIN = "server_unix_epoch_s"
T_NS_DOMAIN_NOTE = (
    "t_ns is in the clock_id domain with measured_gap_ns; epoch/process_start "
    "are server Unix epoch seconds from /v1/status.started and are a separate "
    "domain (never subtract t_ns from epoch)")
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


def _bool_or_none(value: Any) -> bool | None:
    return value if isinstance(value, bool) else None


def _replica_marker(doc: Any) -> bool | None:
    """Explicit replica/pool marker: True/False when present, None when absent.

    Never guessed from slot counts; an absent marker is reported honestly as
    ``replica_marker="absent"`` and capacity is not silently trusted.
    """
    if not isinstance(doc, dict):
        return None
    for key in ("replica", "replica_pool", "replica_service"):
        if key in doc and isinstance(doc.get(key), bool):
            return bool(doc[key])
    if "replicas" in doc and isinstance(doc.get("replicas"), list):
        return len(doc["replicas"]) > 1
    return None


def _replica_flag(doc: Any) -> bool:
    return _replica_marker(doc) is True


def _first_bool_marker(*markers: bool | None) -> bool | None:
    """True if any explicit marker says replica, False if any says not, else None."""
    known = [m for m in markers if isinstance(m, bool)]
    if not known:
        return None
    return True if any(known) else False


def _time_domain(clock_id: str | None) -> str:
    cid = (clock_id or "").lower()
    if "monotonic" in cid:
        return "monotonic"
    if "unix" in cid or "epoch" in cid:
        return "unix_epoch"
    return "custom"


def _server_id_from(doc: Any) -> str | None:
    if not isinstance(doc, dict):
        return None
    for key in ("server_id", "instance_id", "engine_instance_id"):
        val = doc.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return None


def _engine_state(metrics: dict | None, health: dict | None,
                  status: dict | None) -> str | None:
    def b(doc, key):
        return (doc.get(key) if isinstance(doc, dict)
                and isinstance(doc.get(key), bool) else None)
    loading = b(health, "loading")
    asleep = b(health, "asleep")
    loaded = b(health, "loaded")
    for src in (status, metrics):
        if loading is None:
            loading = b(src, "loading")
        if asleep is None:
            asleep = b(src, "asleep")
        if loaded is None:
            loaded = b(src, "loaded")
    mstate = (metrics.get("state") if isinstance(metrics, dict) else None)
    if loading is True:
        return "loading"
    if asleep is True:
        return "asleep"
    if loaded is False:
        return "unloaded"
    if mstate in ("loading", "asleep", "unloaded"):
        return mstate
    if loaded is True:
        return "ready"
    return None


def _state_gate_reason(state: str | None) -> str | None:
    return {
        "loading": "engine is loading: KV/expert telemetry not valid yet",
        "asleep": "engine is asleep: KV/expert telemetry unavailable",
        "unloaded": "engine is not loaded: KV/expert telemetry unavailable",
    }.get(state)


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


# Nullable taxonomy/residency/PLE fields that only exist when the engine
# actually emits them (CONTRACT-INTERFACE §4.1/§4.3).  Absent => null with a
# missing[] reason; never invented.
TAXONOMY_FIELDS = (
    "kv_allocated_tokens", "kv_reserved_tokens",
    "kv_active_tokens", "kv_retained_tokens", "kv_pinned_tokens",
    "kv_reclaimable_tokens",
    "kv_active_blocks", "kv_retained_blocks", "kv_pinned_blocks",
    "kv_reclaimable_blocks",
    "expert_resident_gpu_bytes", "expert_resident_peer_bytes",
    "expert_resident_ram_bytes", "expert_resident_ssd_bytes",
    "ple_logical_bytes", "ple_allocated_bytes", "ple_mapped_bytes",
    "ple_resident_unique_bytes", "ple_ssd_only_bytes",
)


def _taxonomy_pick(containers: list[dict | None], field: str) -> float | int | None:
    """First numeric value for one taxonomy field across candidate containers.

    Accepts the exact field name everywhere plus the unprefixed alias inside
    the ``live.kv`` container (``allocated_tokens`` etc.).  Never invented.
    """
    alias = field[3:] if field.startswith("kv_") else None
    for container in containers:
        if not isinstance(container, dict):
            continue
        v = _num(container.get(field))
        if v is None and alias is not None:
            v = _num(container.get(alias))
        if v is not None:
            return v
    return None


def _events_from(doc: dict, engine: dict, live: dict) -> list | None:
    """Lifecycle events pass-through; only lists the server actually emitted."""
    for container in (doc, engine, live):
        events = container.get("events") if isinstance(container, dict) else None
        if isinstance(events, list):
            return [dict(e) for e in events if isinstance(e, dict)]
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

    taxonomy_containers = [kv, engine, counters, doc]
    taxonomy = {field: _taxonomy_pick(taxonomy_containers, field)
                for field in TAXONOMY_FIELDS}
    events = _events_from(doc, engine, live)

    return {
        "source": SOURCE_JSON,
        "model": engine.get("model") or doc.get("model"),
        "state": (live.get("state")
                  if isinstance(live.get("state"), str) else None),
        "replica": (_replica_marker(doc) is True
                    or _replica_marker(live) is True
                    or _replica_marker(engine) is True),
        "replica_marker": _first_bool_marker(
            _replica_marker(doc), _replica_marker(live),
            _replica_marker(engine)),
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
        **taxonomy,
        "events": events,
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

    # Nullable taxonomy/residency/PLE fields: only series that actually
    # exist are summed; absent series stay None (never invented).
    def gauge(*metric_names: str) -> float | None:
        for name in metric_names:
            rs = rows(name)
            if rs:
                return sum(v for _, v in rs)
        return None

    taxonomy = {
        "kv_allocated_tokens": gauge("basalt_kv_allocated_tokens",
                                     "basalt_kv_cache_allocated_tokens"),
        "kv_reserved_tokens": gauge("basalt_kv_reserved_tokens",
                                    "basalt_kv_cache_reserved_tokens"),
        "kv_active_tokens": gauge("basalt_kv_active_tokens",
                                  "basalt_kv_cache_active_tokens"),
        "kv_retained_tokens": gauge("basalt_kv_retained_tokens",
                                    "basalt_kv_cache_retained_tokens"),
        "kv_pinned_tokens": gauge("basalt_kv_pinned_tokens",
                                  "basalt_kv_cache_pinned_tokens"),
        "kv_reclaimable_tokens": gauge("basalt_kv_reclaimable_tokens",
                                       "basalt_kv_cache_reclaimable_tokens"),
        "kv_active_blocks": gauge("basalt_kv_active_blocks",
                                  "basalt_kv_cache_active_blocks"),
        "kv_retained_blocks": gauge("basalt_kv_retained_blocks",
                                    "basalt_kv_cache_retained_blocks"),
        "kv_pinned_blocks": gauge("basalt_kv_pinned_blocks",
                                  "basalt_kv_cache_pinned_blocks"),
        "kv_reclaimable_blocks": gauge("basalt_kv_reclaimable_blocks",
                                       "basalt_kv_cache_reclaimable_blocks"),
        "expert_resident_gpu_bytes": gauge("basalt_expert_resident_gpu_bytes"),
        "expert_resident_peer_bytes": gauge("basalt_expert_resident_peer_bytes"),
        "expert_resident_ram_bytes": gauge("basalt_expert_resident_ram_bytes"),
        "expert_resident_ssd_bytes": gauge("basalt_expert_resident_ssd_bytes"),
        "ple_logical_bytes": gauge("basalt_ple_logical_bytes"),
        "ple_allocated_bytes": gauge("basalt_ple_allocated_bytes"),
        "ple_mapped_bytes": gauge("basalt_ple_mapped_bytes"),
        "ple_resident_unique_bytes": gauge("basalt_ple_resident_unique_bytes"),
        "ple_ssd_only_bytes": gauge("basalt_ple_ssd_only_bytes"),
    }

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
        "state": None,
        "replica": False,
        "replica_marker": None,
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
        **taxonomy,
        # Lifecycle events are not representable in Prometheus text.
        "events": None,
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
        "loaded": _bool_or_none(doc.get("loaded")),
        "loading": _bool_or_none(doc.get("loading")),
        "asleep": _bool_or_none(doc.get("asleep")),
        "replica": _replica_marker(doc) is True,
        "replica_marker": _replica_marker(doc),
        "server_id": _server_id_from(doc),
        "context_limited": ctx if isinstance(ctx, bool) else None,
    }


def parse_v1_status(doc: dict) -> dict:
    if not isinstance(doc, dict):
        raise CollectorError("v1-status JSON is not an object")
    context = doc.get("context") if isinstance(doc.get("context"), dict) else {}
    conc = (doc.get("concurrency")
            if isinstance(doc.get("concurrency"), dict) else {})
    started = _num(doc.get("started"))
    process_start = (int(started) if isinstance(started, (int, float))
                     and not isinstance(started, bool) and started >= 0
                     else None)
    return {
        "source": SOURCE_STATUS,
        "model": doc.get("model"),
        "loaded": _bool_or_none(doc.get("loaded")),
        "loading": _bool_or_none(doc.get("loading")),
        "asleep": _bool_or_none(doc.get("asleep")),
        "replica": _replica_marker(doc) is True,
        "replica_marker": _replica_marker(doc),
        "server_id": _server_id_from(doc),
        "process_start": process_start,
        "started": started,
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


def _identity_from_probes(base_url: str | None, status: dict | None,
                          health: dict | None) -> dict:
    """Server identity/epoch fields as far as /v1/status or /health prove."""
    explicit = None
    source = None
    for doc, src in ((status, SOURCE_STATUS), (health, SOURCE_HEALTH)):
        sid = _server_id_from(doc)
        if sid:
            explicit, source = sid, src
            break
    started = None
    for doc in (status, health):
        if not isinstance(doc, dict):
            continue
        ps = doc.get("process_start")
        if ps is None:
            ps = doc.get("started")
        if isinstance(ps, (int, float)) and not isinstance(ps, bool) \
                and ps >= 0:
            started = int(ps)
            break
    if explicit:
        server_id, server_id_source, server_id_reason = explicit, source, None
    elif started is not None and base_url:
        server_id = f"{base_url}#started={started}"
        server_id_source = "derived: endpoint_base + v1-status.started"
        server_id_reason = None
    else:
        server_id, server_id_source = None, None
        server_id_reason = "server_id not reported by /v1/status or /health"
    epoch = started
    epoch_reason = (None if epoch is not None else
                    "process_start not reported by /v1/status.started")
    return {
        "server_id": server_id,
        "server_id_source": server_id_source,
        "server_id_reason": server_id_reason,
        "epoch": epoch,
        "process_start": started,
        "epoch_reason": epoch_reason,
    }


def normalize_sample(metrics: dict | None, *, t_ns: int, model: str | None = None,
                     health: dict | None = None, status: dict | None = None,
                     source: str | None = None, error: str | None = None,
                     unit: str = UNIT_TOKENS,
                     expected_unit: str = UNIT_TOKENS,
                     expected_scope: str | None = None,
                     interval_ns: int | None = None,
                     capacity_missing_reason: str = CAPACITY_MISSING_REASON,
                     clock_id: str = DEFAULT_CLOCK_ID,
                     server_id: str | None = None,
                     server_id_source: str | None = None,
                     server_id_reason: str | None = None,
                     epoch: int | None = None,
                     epoch_reason: str | None = None,
                     process_start: int | None = None) -> dict:
    """Normalize parsed metrics/probes into one honest provenance sample."""
    missing: list[dict] = []
    metrics = metrics or {}
    source = (metrics.get("source") or source or SOURCE_JSON)
    model_name = (metrics.get("model") or (health or {}).get("model")
                  or (status or {}).get("model") or model)
    scope = f"model:{model_name}" if model_name else "model:unknown"
    if process_start is None and isinstance(epoch, int) and not isinstance(epoch, bool):
        process_start = epoch
    if epoch is None and process_start is not None:
        epoch = process_start
    if epoch is None and epoch_reason is None:
        epoch_reason = "process_start not reported by /v1/status.started"
    if server_id is None:
        explicit = None
        for doc, src in ((status, SOURCE_STATUS), (health, SOURCE_HEALTH)):
            sid = _server_id_from(doc)
            if sid:
                explicit, server_id_source = sid, src
                break
        if explicit:
            server_id = explicit
            server_id_reason = None
        elif server_id_reason is None:
            server_id_reason = "server_id not reported by /v1/status or /health"

    if error:
        reason = error
        for field in TRACKED_FIELDS + ("kv_free_tokens",):
            _missing(missing, field, error)
        for field in TAXONOMY_FIELDS:
            _missing(missing, field, error)
        return {
            "t_ns": int(t_ns), "source": source, "unit": unit, "scope": scope,
            "interval_ns": interval_ns, "provider_version": PROVIDER_VERSION,
            "clock_id": clock_id,
            "t_ns_domain": _time_domain(clock_id),
            "interval_ns_kind": "configured",
            "measured_gap_ns": None,
            "server_id": server_id,
            "server_id_source": server_id_source,
            "server_id_reason": server_id_reason,
            "epoch": epoch, "process_start": process_start,
            "epoch_reason": epoch_reason,
            "epoch_domain": EPOCH_DOMAIN,
            "replica_marker": "unknown",
            "capacity_trust": None,
            "status": "unknown", "validity": "unknown", "reason": reason,
            "available": False, "endpoint_error": error,
            "stale": False, "stale_age_s": None, "stale_reason": None,
            "source_t_ns": None,
            "engine_state": None, "engine_state_reason": None,
            "replica": False,
            "kv_used_tokens": None, "kv_capacity_tokens": None,
            "reported_kv_capacity_tokens": None,
            "reported_elastic_kv_ceiling": None,
            "kv_free_tokens": None, "kv_free_derived": False,
            "kv_free_reason": error, "ratio": None,
            "kv_allocated_tokens": None, "kv_reserved_tokens": None,
            "kv_active_tokens": None, "kv_retained_tokens": None,
            "kv_pinned_tokens": None, "kv_reclaimable_tokens": None,
            "kv_active_blocks": None, "kv_retained_blocks": None,
            "kv_pinned_blocks": None, "kv_reclaimable_blocks": None,
            "expert_resident_gpu_bytes": None, "expert_resident_peer_bytes": None,
            "expert_resident_ram_bytes": None, "expert_resident_ssd_bytes": None,
            "ple_logical_bytes": None, "ple_allocated_bytes": None,
            "ple_mapped_bytes": None, "ple_resident_unique_bytes": None,
            "ple_ssd_only_bytes": None,
            "expert_lookups_total": None, "expert_lookups_delta": None,
            "expert_eligible_lookups_delta": None, "expert_demand_hit_rate": None,
            "expert_demand_n_known": 0, "expert_demand_n_unknown": 0,
            "expert_demand_n_eligible": 0,
            "expert_demand_reason": error,
            "events": [], "events_reason": error,
            "kv_refused": None, "kv_refused_by_reason": None,
            "preempted": None, "preemptions": None,
            "expert_total": None, "experts_spilled": None,
            "expert_resident_bytes": None, "expert_lookups": None,
            "expert_counts": None, "vram_parts": None, "experts_map": None,
            "context_limited": None, "context_limited_source": None,
            "elastic_kv_ceiling": None,
            "elastic_kv_ceiling_source": None,
            "max_context": None, "model": model_name,
            "missing": missing,
        }

    used_raw = _num(metrics.get("kv_used_tokens"))
    raw_capacity = _num(metrics.get("kv_capacity_tokens"))
    raw_elastic = _num(metrics.get("elastic_kv_ceiling"))
    elastic_source = source if raw_elastic is not None else None
    if raw_elastic is None and isinstance(status, dict):
        raw_elastic = _num(status.get("elastic_kv_ceiling"))
        if raw_elastic is not None:
            elastic_source = SOURCE_STATUS

    def _marker_of(doc: Any) -> bool | None:
        # Parsed probe docs carry replica_marker explicitly (None when the
        # HTTP source had no marker); only raw dicts fall back to scanning.
        if not isinstance(doc, dict):
            return None
        if "replica_marker" in doc:
            val = doc.get("replica_marker")
            return val if isinstance(val, bool) else None
        return _replica_marker(doc)

    marker_values = [
        _marker_of(metrics),
        _marker_of(health),
        _marker_of(status),
    ]
    marker_bool = _first_bool_marker(*marker_values)
    if marker_bool is True:
        replica, replica_marker = True, "present_true"
    elif marker_bool is False:
        replica, replica_marker = False, "present_false"
    else:
        replica, replica_marker = False, "absent"
    engine_state = _engine_state(metrics, health, status)
    gated_reason = _state_gate_reason(engine_state)

    context_limited = metrics.get("context_limited")
    ctx_source = None
    if isinstance(context_limited, bool):
        ctx_source = source
    elif isinstance(health, dict) and isinstance(health.get("context_limited"), bool):
        context_limited = health["context_limited"]
        ctx_source = SOURCE_HEALTH
    else:
        context_limited = None
    if replica:
        context_limited = None
        ctx_source = None

    max_context = _num(metrics.get("max_context"))
    if max_context is None and isinstance(health, dict):
        max_context = _num(health.get("max_context"))
    scope_actual_ok = expected_scope is None or expected_scope == scope
    unit_ok = (unit == expected_unit)

    reported_capacity = None
    reported_elastic = None
    capacity_trust = None
    if gated_reason:
        used_eff, cap_eff, elastic_eff, ctx_eff = None, None, None, None
        used_reason = cap_reason = elastic_reason = ctx_reason = gated_reason
        capacity_trust = f"state_gated:{engine_state}"
    elif replica:
        used_eff = used_raw
        cap_eff, elastic_eff, ctx_eff = None, None, None
        used_reason = None
        cap_reason = elastic_reason = ctx_reason = REPLICA_REASON
        capacity_trust = "replica_pool_unknown"
        if raw_capacity is not None:
            reported_capacity = raw_capacity
        if raw_elastic is not None:
            reported_elastic = raw_elastic
    elif replica_marker == "absent" and (
            raw_capacity is not None or raw_elastic is not None):
        # No HTTP replica marker: do not silently trust capacity as a primary
        # pool reading.  Keep the reported numbers as reported_* evidence and
        # return unknown + explicit reason (no free derivation).
        used_eff = used_raw
        used_reason = None
        cap_eff, elastic_eff, ctx_eff = None, None, None
        cap_reason = elastic_reason = ctx_reason = REPLICA_MARKER_ABSENT_REASON
        capacity_trust = "marker_absent_unknown"
        if raw_capacity is not None:
            reported_capacity = raw_capacity
        if raw_elastic is not None:
            reported_elastic = raw_elastic
    else:
        capacity_trust = ("verified_primary_marker"
                          if replica_marker == "present_false"
                          else "marker_absent_unknown")
        used_eff = used_raw
        used_reason = (None if used_eff is not None else
                       f"not emitted in {source} (no used-tokens series/counter)")
        cap_eff = raw_capacity
        if cap_eff is not None and cap_eff <= 0:
            reported_capacity = cap_eff
            cap_eff = None
            cap_reason = (f"non-positive KV capacity "
                          f"(reported {reported_capacity})")
        else:
            cap_reason = (capacity_missing_reason if cap_eff is None else None)
        elastic_eff = raw_elastic
        if elastic_eff is not None and elastic_eff <= 0:
            reported_elastic = elastic_eff
            elastic_eff = None
            elastic_reason = (f"non-positive elastic KV ceiling "
                              f"(reported {reported_elastic})")
        elif elastic_eff is None:
            elastic_reason = (capacity_missing_reason
                              if raw_capacity is None else
                              "not emitted by /v1/status.context or /metrics engine")
        else:
            elastic_reason = None
        ctx_eff = context_limited
        ctx_reason = (None if ctx_eff is not None else
                      "not reported by /health (context_limited absent)")

    if used_eff is None:
        _missing(missing, "kv_used_tokens", used_reason or "used tokens unknown")
    if cap_eff is None:
        _missing(missing, "kv_capacity_tokens", cap_reason or capacity_missing_reason)
    if elastic_eff is None:
        _missing(missing, "elastic_kv_ceiling", elastic_reason or capacity_missing_reason)
    if ctx_eff is None:
        _missing(missing, "context_limited", ctx_reason or "context_limited unknown")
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
    if (used_eff is not None and cap_eff is not None and cap_eff > 0):
        ratio = used_eff / cap_eff  # anomalies (>1) preserved, never clamped
        if unit_ok and scope_actual_ok:
            free = cap_eff - used_eff
        else:
            free_reason = ("unit/scope mismatch: free not derived "
                           f"(unit={unit}, scope={scope})")
    elif cap_eff is None:
        free_reason = cap_reason or capacity_missing_reason
    elif used_eff is None:
        free_reason = used_reason or f"kv_used_tokens missing in {source}"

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
    elif replica:
        status_label = "unknown"
        reason = REPLICA_REASON
    elif (replica_marker == "absent"
          and (raw_capacity is not None or raw_elastic is not None)):
        status_label = "unknown"
        reason = REPLICA_MARKER_ABSENT_REASON
    elif gated_reason:
        status_label = "unknown"
        reason = gated_reason
    elif used_eff is None:
        status_label = "unknown"
        reason = used_reason
    elif cap_eff is None:
        status_label = "unknown"
        reason = cap_reason or capacity_missing_reason
    elif ratio is not None and ratio > 1:
        status_label = "anomaly"
        reason = ("kv_used_tokens > kv_capacity_tokens: anomaly preserved, "
                  "not clamped")

    sample = {
        "t_ns": int(t_ns), "source": source, "unit": unit, "scope": scope,
        "interval_ns": interval_ns, "interval_ns_kind": "configured",
        "measured_gap_ns": None,
        "provider_version": PROVIDER_VERSION,
        "clock_id": clock_id,
        "t_ns_domain": _time_domain(clock_id),
        "server_id": server_id,
        "server_id_source": server_id_source,
        "server_id_reason": server_id_reason,
        "epoch": epoch, "process_start": process_start,
        "epoch_reason": epoch_reason,
        "epoch_domain": EPOCH_DOMAIN,
        "status": status_label, "validity": status_label, "reason": reason,
        "available": True,
        "stale": False, "stale_age_s": None, "stale_reason": None,
        "source_t_ns": None,
        "engine_state": engine_state,
        "engine_state_reason": gated_reason,
        "replica": replica,
        "replica_marker": replica_marker,
        "capacity_trust": capacity_trust,
        "kv_used_tokens": used_eff,
        "kv_capacity_tokens": cap_eff,
        "reported_kv_capacity_tokens": reported_capacity,
        "reported_elastic_kv_ceiling": reported_elastic,
        "kv_free_tokens": free,
        "kv_free_derived": free_derived,
        "kv_free_reason": free_reason,
        "kv_free_source": ("derived: kv_capacity_tokens - kv_used_tokens "
                           "(matched unit and scope)" if free_derived else None),
        "ratio": ratio,
        "kv_allocated_tokens": _num(metrics.get("kv_allocated_tokens")),
        "kv_reserved_tokens": _num(metrics.get("kv_reserved_tokens")),
        "kv_active_tokens": _num(metrics.get("kv_active_tokens")),
        "kv_retained_tokens": _num(metrics.get("kv_retained_tokens")),
        "kv_pinned_tokens": _num(metrics.get("kv_pinned_tokens")),
        "kv_reclaimable_tokens": _num(metrics.get("kv_reclaimable_tokens")),
        "kv_active_blocks": _num(metrics.get("kv_active_blocks")),
        "kv_retained_blocks": _num(metrics.get("kv_retained_blocks")),
        "kv_pinned_blocks": _num(metrics.get("kv_pinned_blocks")),
        "kv_reclaimable_blocks": _num(metrics.get("kv_reclaimable_blocks")),
        "expert_resident_gpu_bytes": _num(metrics.get("expert_resident_gpu_bytes")),
        "expert_resident_peer_bytes": _num(metrics.get("expert_resident_peer_bytes")),
        # No fallback from generic expert_resident_bytes: a tier proxy is
        # forbidden (CONTRACT-INTERFACE §4.3); absent tier stays null.
        "expert_resident_ram_bytes": _num(metrics.get("expert_resident_ram_bytes")),
        "expert_resident_ssd_bytes": _num(metrics.get("expert_resident_ssd_bytes")),
        "ple_logical_bytes": _num(metrics.get("ple_logical_bytes")),
        "ple_allocated_bytes": _num(metrics.get("ple_allocated_bytes")),
        "ple_mapped_bytes": _num(metrics.get("ple_mapped_bytes")),
        "ple_resident_unique_bytes": _num(metrics.get("ple_resident_unique_bytes")),
        "ple_ssd_only_bytes": _num(metrics.get("ple_ssd_only_bytes")),
        "expert_lookups_total": (
            metrics.get("expert_lookups_total", metrics.get("expert_lookups"))),
        "kv_refused": metrics.get("kv_refused"),
        "kv_refused_by_reason": metrics.get("kv_refused_by_reason"),
        "preempted": metrics.get("preempted"),
        "preemptions": metrics.get("preemptions"),
        "expert_total": metrics.get("expert_total"),
        "experts_spilled": metrics.get("experts_spilled"),
        "expert_resident_bytes": metrics.get("expert_resident_bytes"),
        "expert_lookups": metrics.get("expert_lookups"),
        "expert_lookups_delta": None,
        "expert_eligible_lookups_delta": None,
        "expert_demand_hit_rate": None,
        "expert_demand_n_known": 0,
        "expert_demand_n_unknown": 0,
        "expert_demand_n_eligible": 0,
        "expert_demand_reason": None,
        "events": (metrics.get("events") if isinstance(metrics.get("events"), list)
                   else []),
        "events_reason": None,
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
        "context_limited": ctx_eff,
        "context_limited_source": ctx_source if ctx_eff is not None else None,
        "elastic_kv_ceiling": elastic_eff,
        "elastic_kv_ceiling_source": (elastic_source
                                      if elastic_eff is not None else None),
        "max_context": max_context,
        "model": model_name,
        "missing": missing,
    }
    # Nullable taxonomy/residency/PLE fields: honest null + reason when the
    # engine did not emit them (CONTRACT-INTERFACE §0/§4).
    for field in TAXONOMY_FIELDS:
        if sample.get(field) is None:
            _missing(missing, field, f"not emitted in {source}")
    if not sample.get("events"):
        sample["events_reason"] = f"events not emitted in {source}"
    return sample


# --------------------------------------------------------------------------- #
# Provider (trajectory telemetry_provider seam + 1-Hz poller)
# --------------------------------------------------------------------------- #
class BasaltTelemetryProvider:
    """1-Hz engine telemetry sampler usable as ``trajectory.telemetry_provider``."""

    accepts_clock_id = True

    def __init__(self, endpoint: str, model: str | None = None, *,
                 timeout_s: float = DEFAULT_TIMEOUT_S,
                 poll_interval_s: float = DEFAULT_POLL_INTERVAL_S,
                 clock_ns=None, clock_id: str | None = None,
                 expected_unit: str = UNIT_TOKENS,
                 expected_scope: str | None = None,
                 api_key: str | None = None,
                 capacity_missing_reason: str = CAPACITY_MISSING_REASON,
                 stale_after_s: float = DEFAULT_STALE_AFTER_S):
        self.endpoint = endpoint
        self.base_url = resolve_base(endpoint)
        self.model = model
        self.timeout_s = max(0.05, float(timeout_s))
        self.poll_interval_s = max(0.01, float(poll_interval_s))
        self._clock_ns = clock_ns or time.time_ns
        self.clock_id = clock_id or (
            DEFAULT_CLOCK_ID if clock_ns is None else "custom_clock_ns:client")
        self.expected_unit = expected_unit
        self.expected_scope = (expected_scope
                               or (f"model:{model}" if model else None))
        self.api_key = api_key
        self.capacity_missing_reason = capacity_missing_reason
        self.stale_after_s = max(0.0, float(stale_after_s))
        self._samples: list[dict] = []
        self._probes: list[dict] = []
        self._latest_health: dict | None = None
        self._latest_status: dict | None = None
        self._probe_signature = None
        self._last_fresh: dict | None = None
        self._events: list[dict] = []
        self._last_expert_lookups: dict | None = None
        self._last_identity: tuple | None = None
        self._stale_logged_for: int | None = None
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
            "stale_after_s": self.stale_after_s,
            "clock_id": self.clock_id,
            "clock_domains": {
                "t_ns": T_NS_DOMAIN_NOTE,
                "epoch_process_start": EPOCH_DOMAIN,
            },
            "field_notes": {
                "interval_ns": "configured poll interval echo (interval_ns_kind=configured)",
                "measured_gap_ns": "measured t_ns difference to previous poll sample in the same clock_id domain",
                "replica_marker": "present_true | present_false | absent (absent => capacity not trusted as primary)",
            },
            "expected_unit": self.expected_unit,
            "expected_scope": self.expected_scope,
            "metrics": "/metrics JSON first, /metrics?format=prometheus fallback",
            "probes": [SOURCE_HEALTH, SOURCE_STATUS],
            "probe_policy": ("/health + /v1/status at start/end and when "
                             "model/max_context/elastic_kv_ceiling/state changes"),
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

    def _identity(self, status: dict | None, health: dict | None) -> dict:
        return _identity_from_probes(self.base_url, status, health)

    def _probe_control(self, now_ns: int, clock_id: str | None = None) -> dict:
        """Read /health and /v1/status (start/end/change) without raising."""
        cid = clock_id or self.clock_id
        health_entry: dict
        try:
            doc = _get_json(self._url("/health"), self.timeout_s,
                            api_key=self.api_key)
            health_entry = parse_health(doc)
            health_entry["t_ns"] = int(now_ns)
            health_entry["available"] = True
            with self._lock:
                self._latest_health = dict(health_entry)
        except (CollectorError, ValueError) as exc:
            health_entry = {"source": SOURCE_HEALTH, "t_ns": int(now_ns),
                            "available": False, "status": "unknown",
                            "reason": f"health probe failed: {exc}",
                            "context_limited": None,
                            "loaded": None, "loading": None, "asleep": None,
                            "replica": False, "server_id": None}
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
                self._latest_status = dict(status_entry)
        except (CollectorError, ValueError) as exc:
            status_entry = {"source": SOURCE_STATUS, "t_ns": int(now_ns),
                            "available": False, "status": "unknown",
                            "reason": f"v1-status probe failed: {exc}",
                            "elastic_kv_ceiling": None,
                            "loaded": None, "loading": None, "asleep": None,
                            "replica": False, "server_id": None,
                            "process_start": None, "started": None}
            with self._lock:
                self._latest_status = None
        identity = self._identity(
            status_entry if status_entry.get("available") else None,
            health_entry if health_entry.get("available") else None)
        for entry in (health_entry, status_entry):
            entry["clock_id"] = cid
            entry.update({k: identity[k] for k in (
                "server_id", "server_id_source", "server_id_reason",
                "epoch", "process_start", "epoch_reason")})
        event = {"t_ns": int(now_ns), "clock_id": cid,
                 "epoch": identity["epoch"],
                 "server_id": identity["server_id"],
                 "health": health_entry, "status": status_entry}
        with self._lock:
            self._probes.append(event)
        return event

    def probe_control(self, now_ns: int | None = None,
                      clock_id: str | None = None) -> dict:
        """Explicit start/end control probe (also updates change signature)."""
        return self._probe_control(
            int(now_ns if now_ns is not None else self._clock_ns()),
            clock_id=clock_id)

    def _maybe_probe(self, metrics: dict | None, *, force: bool = False,
                     now_ns: int, clock_id: str | None = None) -> None:
        sig = None
        if isinstance(metrics, dict):
            sig = (metrics.get("model"), metrics.get("max_context"),
                   metrics.get("elastic_kv_ceiling"), metrics.get("state"))
        need = force or not self._probes
        if not need and sig is not None and sig != self._probe_signature:
            need = True
        if not need:
            return
        self._probe_control(now_ns, clock_id=clock_id)
        if sig is not None:
            self._probe_signature = sig

    # -- sampling ---------------------------------------------------------- #
    def _expert_demand(self, metrics, prev_lookups, sample, clock_id):
        """Counter-delta flow for expert demand hit rate.

        Only an ``ok`` sample with a verified scope may yield a hit rate and
        advance the counter baseline; unknown status (replica, missing
        marker, state gate, scope mismatch) produces null + reason.
        """
        out = {
            "expert_lookups_delta": None,
            "expert_eligible_lookups_delta": None,
            "expert_demand_hit_rate": None,
            "expert_demand_n_known": 0,
            "expert_demand_n_unknown": 0,
            "expert_demand_n_eligible": 0,
            "expert_demand_reason": None,
        }
        if not isinstance(metrics, dict):
            out["expert_demand_reason"] = "metrics unavailable"
            return out
        if sample.get("status") != "ok":
            out["expert_demand_reason"] = (
                sample.get("reason")
                or f"sample status {sample.get('status')!r}, not ok")
            return out
        cur = metrics.get("expert_lookups_total", metrics.get("expert_lookups"))
        if not isinstance(cur, dict):
            out["expert_demand_reason"] = "expert_lookups_total not emitted"
            return out
        if not isinstance(prev_lookups, dict):
            out["expert_demand_reason"] = "no previous counter sample"
            return out

        def _norm_tier(tier) -> str:
            # "vram" is an alias of "gpu"; normalizing keeps the hit rate
            # from exceeding 1.0 when a producer switches tier spelling.
            return "gpu" if str(tier).strip().lower() == "vram" \
                else str(tier)

        def _merge_tiers(src: dict) -> dict:
            merged: dict[str, float] = {}
            for tier, val in src.items():
                v = _num(val)
                if v is None:
                    continue
                key = _norm_tier(tier)
                merged[key] = merged.get(key, 0.0) + v
            return merged

        cur_n = _merge_tiers(cur)
        prev_n = _merge_tiers(prev_lookups)
        known_tiers = {"gpu", "peer", "ram", "ssd"}
        deltas = {}
        reset = False
        for tier, v in cur_n.items():
            pval = prev_n.get(tier)
            if pval is None:
                continue
            d = v - pval
            if d < 0:
                reset = True
            deltas[tier] = d
        if reset:
            out["expert_demand_reason"] = "counter reset/wrap (delta<0)"
            return out
        # tiers present in prev but missing now -> 0? keep only current tiers
        n_known = 0
        n_unknown = 0
        for tier, d in deltas.items():
            if tier in known_tiers:
                n_known += d
            else:
                n_unknown += d
        eligible = n_known
        gpu_delta = deltas.get("gpu", 0)
        out["expert_lookups_delta"] = deltas if deltas else None
        out["expert_demand_n_known"] = int(n_known)
        out["expert_demand_n_unknown"] = int(n_unknown)
        out["expert_demand_n_eligible"] = int(eligible)
        if eligible <= 0:
            out["expert_demand_reason"] = "zero eligible delta"
            out["expert_eligible_lookups_delta"] = eligible
            return out
        if sample.get("stale") is True:
            out["expert_demand_reason"] = "stale sample"
            return out
        out["expert_eligible_lookups_delta"] = int(eligible)
        out["expert_demand_hit_rate"] = gpu_delta / eligible
        return out

    def poll_once(self, now_ns: int | None = None,
                  clock_id: str | None = None) -> dict:
        t_ns = int(now_ns if now_ns is not None else self._clock_ns())
        cid = clock_id or self.clock_id
        metrics, error, attempted_source = self._fetch_metrics()
        self._maybe_probe(metrics, force=False, now_ns=t_ns, clock_id=cid)
        with self._lock:
            health = dict(self._latest_health) if self._latest_health else None
            status = dict(self._latest_status) if self._latest_status else None
        identity = self._identity(status, health)
        sample = normalize_sample(
            metrics, t_ns=t_ns, model=self.model, health=health, status=status,
            source=attempted_source if metrics is None else None, error=error,
            unit=UNIT_TOKENS, expected_unit=self.expected_unit,
            expected_scope=self.expected_scope,
            interval_ns=int(self.poll_interval_s * 1e9),
            capacity_missing_reason=self.capacity_missing_reason,
            clock_id=cid, **identity)
        sample["endpoint"] = self.base_url
        # Reset the counter baseline when server identity/epoch changes BEFORE
        # computing the flow, so a delta never spans a restart/replacement.
        ident = (sample.get("server_id"), sample.get("epoch"))
        if self._last_identity is not None and ident != self._last_identity:
            self._last_expert_lookups = None
        self._last_identity = ident
        # Expert demand hit rate as a FLOW over consecutive counter polls.
        demand = self._expert_demand(metrics, self._last_expert_lookups, sample, cid)
        sample.update(demand)
        # Advance the baseline only when the flow is actually valid (status
        # ok), so deltas never span unknown samples.
        if isinstance(metrics, dict):
            evs = metrics.get("events")
            if isinstance(evs, list):
                for ev in evs:
                    if isinstance(ev, dict) and ev not in self._events:
                        self._events.append(dict(ev))
            if sample.get("status") == "ok":
                lookups = metrics.get("expert_lookups_total",
                                      metrics.get("expert_lookups"))
                if isinstance(lookups, dict):
                    self._last_expert_lookups = dict(lookups)
        with self._lock:
            prev = self._last_fresh
            gap_ns = None
            if (isinstance(prev, dict)
                    and prev.get("clock_id") == cid
                    and isinstance(prev.get("t_ns"), int)
                    and int(t_ns) >= int(prev["t_ns"])):
                gap_ns = int(t_ns) - int(prev["t_ns"])
            sample["measured_gap_ns"] = gap_ns
            sample["interval_ns_kind"] = "configured"
            self._samples.append(sample)
            self._last_fresh = sample
            self._stale_logged_for = None
        return sample

    def _stale_view(self, fresh: dict, t_ns: int,
                    clock_id: str | None) -> dict | None:
        age_s = max(0.0, (int(t_ns) - int(fresh.get("t_ns") or 0)) / 1e9)
        if age_s <= self.stale_after_s:
            return None
        reason = (f"stale telemetry sample: age {age_s:.3f}s > "
                  f"{self.stale_after_s:g}s without a fresh 1-Hz poll")
        stale = dict(fresh)
        stale.update({
            "t_ns": int(t_ns),
            "source_t_ns": fresh.get("t_ns"),
            "stale": True,
            "stale_age_s": round(age_s, 6),
            "stale_reason": reason,
            "status": "unknown",
            "validity": "unknown",
            "reason": reason,
            "available": False,
        })
        if clock_id:
            stale["clock_id"] = clock_id
        missing = [dict(m) for m in (fresh.get("missing") or [])]
        for field in ("kv_used_tokens", "kv_capacity_tokens",
                      "kv_free_tokens"):
            _missing(missing, field, reason)
        stale["missing"] = missing
        stale["expert_demand_hit_rate"] = None
        stale["expert_lookups_delta"] = None
        stale["expert_eligible_lookups_delta"] = None
        stale["expert_demand_reason"] = reason
        # Stale view carries no live counter flow: zero the demand counts so
        # a stale sample never reports a nonzero known/eligible delta.
        stale["expert_demand_n_known"] = 0
        stale["expert_demand_n_eligible"] = 0
        return stale

    def _provider_payload(self, sample: dict) -> dict:
        stale = bool(sample.get("stale"))
        payload = {
            "kv_used_tokens": sample["kv_used_tokens"],
            "kv_capacity_tokens": sample["kv_capacity_tokens"],
            "kv_free_tokens": sample.get("kv_free_tokens"),
            "kv_free": sample.get("kv_free_tokens"),
            "kv_free_derived": sample.get("kv_free_derived"),
            "kv_free_reason": sample.get("kv_free_reason"),
            "kv_free_source": sample.get("kv_free_source"),
            "kv_used": sample["kv_used_tokens"],
            "kv_capacity": sample["kv_capacity_tokens"],
            "kv_allocated_tokens": sample.get("kv_allocated_tokens"),
            "kv_reserved_tokens": sample.get("kv_reserved_tokens"),
            "kv_active_tokens": sample.get("kv_active_tokens"),
            "kv_retained_tokens": sample.get("kv_retained_tokens"),
            "kv_pinned_tokens": sample.get("kv_pinned_tokens"),
            "kv_reclaimable_tokens": sample.get("kv_reclaimable_tokens"),
            "kv_active_blocks": sample.get("kv_active_blocks"),
            "kv_retained_blocks": sample.get("kv_retained_blocks"),
            "kv_pinned_blocks": sample.get("kv_pinned_blocks"),
            "kv_reclaimable_blocks": sample.get("kv_reclaimable_blocks"),
            "source": sample["source"],
            "unit": sample["unit"],
            "scope": sample["scope"],
            "t_ns": sample["t_ns"],
            "clock_id": sample.get("clock_id"),
            "t_ns_domain": sample.get("t_ns_domain"),
            "interval_ns_kind": sample.get("interval_ns_kind"),
            "measured_gap_ns": sample.get("measured_gap_ns"),
            "server_id": sample.get("server_id"),
            "epoch": sample.get("epoch"),
            "process_start": sample.get("process_start"),
            "ratio": sample["ratio"],
            "expert_resident_bytes": sample["expert_resident_bytes"],
            "expert_resident_gpu_bytes": sample.get("expert_resident_gpu_bytes"),
            "expert_resident_peer_bytes": sample.get("expert_resident_peer_bytes"),
            "expert_resident_ram_bytes": sample.get("expert_resident_ram_bytes"),
            "expert_resident_ssd_bytes": sample.get("expert_resident_ssd_bytes"),
            "ple_logical_bytes": sample.get("ple_logical_bytes"),
            "ple_allocated_bytes": sample.get("ple_allocated_bytes"),
            "ple_mapped_bytes": sample.get("ple_mapped_bytes"),
            "ple_resident_unique_bytes": sample.get("ple_resident_unique_bytes"),
            "ple_ssd_only_bytes": sample.get("ple_ssd_only_bytes"),
            "expert_lookups_total": sample.get("expert_lookups_total"),
            "expert_lookups_delta": sample.get("expert_lookups_delta"),
            "expert_eligible_lookups_delta": sample.get("expert_eligible_lookups_delta"),
            "expert_demand_hit_rate": sample.get("expert_demand_hit_rate"),
            "expert_demand_n_known": sample.get("expert_demand_n_known", 0),
            "expert_demand_n_unknown": sample.get("expert_demand_n_unknown", 0),
            "expert_demand_n_eligible": sample.get("expert_demand_n_eligible", 0),
            "expert_demand_reason": sample.get("expert_demand_reason"),
            "events": list(sample.get("events") or []),
            # OC-T-01: the expert demand hit rate propagates to measurement
            # telemetry under the neutral key; reason and denominators
            # (expert_demand_n_known/n_eligible) travel with it so a None
            # rate stays honestly explained.
            "demand_hit_rate": sample.get("expert_demand_hit_rate"),
            "demand_hit_rate_reason": sample.get("expert_demand_reason"),
            "reason": sample["reason"],
            "expected_unit": self.expected_unit,
            "expected_scope": self.expected_scope,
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
            "engine_state": sample.get("engine_state"),
            "replica": sample.get("replica"),
            "replica_marker": sample.get("replica_marker"),
            "capacity_trust": sample.get("capacity_trust"),
            "stale": stale,
            "stale_reason": sample.get("stale_reason"),
            "stale_age_s": sample.get("stale_age_s"),
            "source_t_ns": sample.get("source_t_ns"),
            "missing": sample["missing"],
            "telemetry_status": sample["status"],
        }
        if sample["status"] == "unknown" or stale:
            payload["available"] = False
        return payload

    def sample(self, now_ns: int | None = None,
               clock_id: str | None = None) -> dict:
        """Return one telemetry_provider sample for the trajectory seam.

        With a running 1-Hz background poller the latest fresh sample is reused
        only until ``stale_after_s``; older data is returned as ``unknown`` +
        ``stale`` reason (never recycled indefinitely as fresh).  Without a
        poller a synchronous poll gives a fresh sample.
        """
        t_ns = int(now_ns if now_ns is not None else self._clock_ns())
        cid = clock_id or self.clock_id
        if self._active:
            with self._lock:
                fresh = self._last_fresh
            if fresh is None:
                latest = self.poll_once(t_ns, clock_id=cid)
            elif (clock_id is not None and fresh.get("clock_id") not in (None, cid)):
                # Never compute age/staleness across clock domains.
                latest = dict(fresh)
                reason = (f"clock domain mismatch: cached sample "
                          f"clock_id={fresh.get('clock_id')!r}, caller "
                          f"clock_id={cid!r}; age cannot be computed across "
                          "domains")
                latest.update({
                    "t_ns": t_ns, "clock_id": cid,
                    "t_ns_domain": _time_domain(cid),
                    "status": "unknown", "validity": "unknown",
                    "reason": reason, "available": False, "stale": False,
                    "stale_reason": None, "measured_gap_ns": None})
                missing = [dict(m) for m in (fresh.get("missing") or [])]
                for field in ("kv_used_tokens", "kv_capacity_tokens",
                              "kv_free_tokens"):
                    _missing(missing, field, reason)
                latest["missing"] = missing
            else:
                stale = self._stale_view(fresh, t_ns, cid)
                if stale is not None:
                    latest = stale
                    with self._lock:
                        if self._stale_logged_for != fresh.get("t_ns"):
                            self._samples.append(dict(stale))
                            self._stale_logged_for = fresh.get("t_ns")
                else:
                    latest = dict(fresh)
                    if clock_id:
                        latest["clock_id"] = clock_id
                        latest["t_ns_domain"] = _time_domain(clock_id)
        else:
            latest = self.poll_once(t_ns, clock_id=cid)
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

    def stop(self, now_ns: int | None = None,
             clock_id: str | None = None) -> None:
        was_active = self._active
        self._stop.set()
        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=max(1.0, self.timeout_s * 2))
        self._thread = None
        self._active = False
        if was_active:
            self._probe_control(
                int(now_ns if now_ns is not None else self._clock_ns()),
                clock_id=clock_id)

    def export_document(self) -> dict:
        """Export the collected series (timestamp + source per sample/probe)."""
        with self._lock:
            samples = [dict(s) for s in self._samples]
            probes = [json.loads(json.dumps(p, default=str)) for p in self._probes]
        status_counts = {"ok": 0, "anomaly": 0, "unknown": 0}
        sources: dict[str, int] = {}
        missing_counts: dict[str, int] = {}
        anomaly_samples: list[int] = []
        stale_samples: list[int] = []
        epochs = set()
        spacing_gaps: dict[str, list[int]] = {}
        for sample in samples:
            st = sample.get("status") or "unknown"
            status_counts[st] = status_counts.get(st, 0) + 1
            src = sample.get("source") or "unknown"
            sources[src] = sources.get(src, 0) + 1
            if st == "anomaly":
                anomaly_samples.append(sample.get("t_ns"))
            if sample.get("stale"):
                stale_samples.append(sample.get("t_ns"))
            if isinstance(sample.get("epoch"), int) and not isinstance(sample.get("epoch"), bool):
                epochs.add(sample["epoch"])
            gap = sample.get("measured_gap_ns")
            cid = sample.get("clock_id") or "unknown"
            if isinstance(gap, (int, float)) and not isinstance(gap, bool) and gap >= 0:
                spacing_gaps.setdefault(str(cid), []).append(int(gap))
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
            "events": [dict(e) for e in self._events],
            "summary": {
                "sample_count": len(samples),
                "status": status_counts,
                "sources": sources,
                "missing_fields": missing_counts,
                "anomaly_samples": anomaly_samples,
                "stale_samples": stale_samples,
                "stale_count": len(stale_samples),
                "epochs": sorted(epochs),
                "measured_spacing_by_clock_id": {
                    cid: {
                        "count": len(gaps),
                        "mean_ns": sum(gaps) / len(gaps),
                        "median_ns": sorted(gaps)[len(gaps) // 2] if len(gaps) % 2
                        else (sorted(gaps)[len(gaps) // 2 - 1]
                              + sorted(gaps)[len(gaps) // 2]) / 2.0,
                        "min_ns": min(gaps),
                        "max_ns": max(gaps),
                        "basis": ("measured t_ns differences of consecutive "
                                  "poll samples in this clock_id domain"),
                    } for cid, gaps in spacing_gaps.items() if gaps
                },
                "probe_count": len(probes),
                "last_reason": last_reason,
            },
        }


def append_telemetry_jsonl(path: str | Path, telemetry_doc: dict, *,
                           file_label: str | None = None) -> dict:
    """Append the collected series to a run-local JSONL file and hash it.

    Every line is one JSON object with ``t_ns``, ``source``, ``clock_id``,
    ``epoch`` and ``server_id`` (samples and /health, /v1/status probes).
    The file is append-only; the returned reference carries SHA-256 and byte
    size for ``report.json`` and ``provenance.json``.
    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    records: list[dict] = []
    for sample in telemetry_doc.get("samples") or []:
        rec = dict(sample)
        rec.setdefault("record", "sample")
        records.append(rec)
    for probe in telemetry_doc.get("probes") or []:
        for side in ("health", "status"):
            entry = probe.get(side)
            if not isinstance(entry, dict):
                continue
            rec = dict(entry)
            rec["record"] = f"probe:{side}"
            rec.setdefault("t_ns", probe.get("t_ns"))
            rec.setdefault("clock_id", probe.get("clock_id"))
            rec.setdefault("epoch", probe.get("epoch"))
            rec.setdefault("server_id", probe.get("server_id"))
            records.append(rec)
    with target.open("a", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False, sort_keys=True,
                                default=str) + "\n")
        fh.flush()
    data = target.read_bytes()
    return {
        "file": file_label or target.name,
        "format": "jsonl",
        "schema": telemetry_doc.get("schema"),
        "sha256": hashlib.sha256(data).hexdigest(),
        "bytes": len(data),
        "lines": len(records),
        "total_lines": len(data.splitlines()),
        "append_only": True,
    }

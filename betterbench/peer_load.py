"""Peer load driver for the peer test plan (BBA-11, ``peer-load/1``).

The test plan itself lives in ``peer-testplan-ds.md``; this module only makes
its arms measurable.  It runs ``client_count`` closed-loop clients against a
weighted list of targets, releases every client from one barrier, and keeps
the aggregate honest:

* ``summary.agg_output_tps`` is **sum(completion_tokens) / common wall time**
  from the first request start to the last request end.
* ``summary.engine_mean_single_request_rate_tps`` is the engine-timing ratio
  ``1000 * sum(predicted_n) / sum(predicted_ms)``.  It is a mean single-request
  rate, not aggregate throughput, and is labelled as such.
* p95 is only supplied under the existing sample rule (``n >= 100`` for p95);
  otherwise the literal ``not_supplied`` is emitted.

Assumptions where the audit leaves the input format open:

* A target's ``slots`` is its concurrent running capacity (``max-running``);
  an optional ``queue_slots`` models ``max-queue``.  If ``client_count``
  exceeds the summed capacity, ``queueing_expected`` is set and no scaling
  statement is emitted.
* A target's ``weight`` is a relative request-share weight.  The schedule is a
  deterministic smooth weighted round-robin over all requests; equal weights
  alternate between targets.
* Server adapter files use the existing ``server-adapter/1`` schema
  (``betterbench.server_adapter.load_server_adapter``).  Two hosts are two
  files (``--server-adapter`` repeatable); missing files or missing fields
  leave the per-GPU values empty (``None``) instead of inventing numbers.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import math
import random
import time
from pathlib import Path
from typing import Any

from .client import stream_chat
from .corpus import nonce as make_nonce
from .growing import parse_stage_tokens, stage_label
from .metrics import enough_samples_for_percentile
from .prefill import _filler, format_nonce_tag
from .server_adapter import AdapterError, load_server_adapter

SCHEMA_ID = "peer-load/1"
NOT_SUPPLIED = "not_supplied"
AGG_DEFINITION = (
    "sum(completion_tokens) / common wall seconds "
    "(first request start to last request end)"
)
ENGINE_RATE_DEFINITION = (
    "1000 * sum(timings.predicted_n) / sum(timings.predicted_ms); "
    "mean single-request rate, NOT aggregate throughput"
)
SUMMARY_SCALING_DEFINITION = (
    "coarse queueing screen only: summary.scaling.allowed is true when "
    "client_count <= summed running slots (and queueing_expected is false); "
    "it is NOT the authoritative scaling gate. Authoritative scaling is "
    "assess_scaling() with the same pair_id, stage, valid cells, template_sha256 "
    "and parameters"
)
P95_RULE = "n >= 100 (metrics.enough_samples_for_percentile(n, 95))"
_PROMPT_TASK = "Continue this passage with two plain sentences."
_CHARS_PER_TOKEN = 4


def _is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _is_num(v: Any) -> bool:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return False
    try:
        return math.isfinite(float(v))
    except OverflowError:
        return False


def _valid_int(v: Any) -> int | None:
    return int(v) if _is_int(v) and v >= 0 else None


def _valid_num(v: Any) -> float | None:
    if not _is_num(v):
        return None
    f = float(v)
    return f if f >= 0.0 else None


def normalize_targets(raw_targets: Any) -> list[dict]:
    """Validate and normalise the target list from CLI/JSON input."""
    if isinstance(raw_targets, dict) and "targets" in raw_targets:
        raw_targets = raw_targets["targets"]
    if not isinstance(raw_targets, list) or not raw_targets:
        raise ValueError("targets must be a non-empty list")
    out: list[dict] = []
    seen_ids: set[str] = set()
    for i, raw in enumerate(raw_targets):
        if not isinstance(raw, dict):
            raise ValueError(f"targets[{i}] must be an object")
        endpoint = raw.get("endpoint")
        model = raw.get("model")
        if not isinstance(endpoint, str) or not endpoint.strip():
            raise ValueError(f"targets[{i}].endpoint must be a non-empty string")
        if not isinstance(model, str) or not model.strip():
            raise ValueError(f"targets[{i}].model must be a non-empty string")
        gpu_uuids = raw.get("gpu_uuids", [])
        if not isinstance(gpu_uuids, list) or not all(
                isinstance(u, str) and u.strip() for u in gpu_uuids):
            raise ValueError(
                f"targets[{i}].gpu_uuids must be a list of non-empty strings")
        slots = raw.get("slots", 1)
        if not _is_int(slots) or slots < 1:
            raise ValueError(f"targets[{i}].slots must be an integer >= 1")
        queue_slots = raw.get("queue_slots", 0)
        if not _is_int(queue_slots) or queue_slots < 0:
            raise ValueError(
                f"targets[{i}].queue_slots must be an integer >= 0")
        weight = raw.get("weight", 1.0)
        if not _is_num(weight) or float(weight) <= 0:
            raise ValueError(f"targets[{i}].weight must be a number > 0")
        tid = raw.get("id") or raw.get("name") or f"target-{i}"
        if not isinstance(tid, str) or not tid.strip():
            raise ValueError(f"targets[{i}].id must be a non-empty string")
        tid = tid.strip()
        if tid in seen_ids:
            raise ValueError(f"duplicate target id {tid!r}")
        seen_ids.add(tid)
        out.append({
            "id": tid,
            "endpoint": endpoint.strip(),
            "model": model.strip(),
            "gpu_uuids": [u.strip() for u in gpu_uuids],
            "slots": slots,
            "queue_slots": queue_slots,
            "weight": float(weight),
        })
    return out


def build_target_schedule(targets: list[dict], total_requests: int) -> list[int]:
    """Deterministic smooth weighted round-robin target index sequence."""
    if total_requests <= 0:
        return []
    weights = [float(t["weight"]) for t in targets]
    total_weight = sum(weights)
    current = [0.0] * len(targets)
    schedule: list[int] = []
    for _ in range(total_requests):
        for i, w in enumerate(weights):
            current[i] += w
        pick = max(range(len(targets)), key=lambda i: (current[i], -i))
        current[pick] -= total_weight
        schedule.append(pick)
    return schedule


def _percentile(values: list[float], pct: float) -> float:
    """Linear-interpolated percentile (numpy's default linear method)."""
    ordered = sorted(float(v) for v in values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (len(ordered) - 1) * (pct / 100.0)
    lo = int(math.floor(rank))
    hi = int(math.ceil(rank))
    if lo == hi:
        return ordered[lo]
    frac = rank - lo
    return ordered[lo] + (ordered[hi] - ordered[lo]) * frac


def _ttft_summary(values: list[float]) -> dict:
    n = len(values)
    p50: Any
    if n == 0:
        p50 = NOT_SUPPLIED
    else:
        p50 = _percentile(values, 50.0)
    if n > 0 and enough_samples_for_percentile(n, 95):
        p95: Any = _percentile(values, 95.0)
    else:
        p95 = NOT_SUPPLIED
    return {"n": n, "p50": p50, "p95": p95, "p95_rule": P95_RULE}


def _prompt_template(context_tokens: int, pair_id: str, stage: str,
                     client_index: int, request_index: int) -> str:
    """Paired prompt body without the arm nonce (same in paired arms)."""
    approx_chars = max(64, int(context_tokens * _CHARS_PER_TOKEN))
    seed = f"{pair_id}:{stage}:c{client_index}:r{request_index}"
    filler = _filler(approx_chars, seed)
    return f"{filler}\n\n{_PROMPT_TASK}"


def _template_hash(templates: list[str], parameters: dict) -> str:
    payload = {"templates": templates, "parameters": parameters}
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()


def _empty_gpu_row(target_ids: list[str], source: str = NOT_SUPPLIED,
                   adapter_file: str | None = None) -> dict:
    return {
        "target_ids": list(target_ids),
        "adapter_file": adapter_file,
        "source": source,
        "index": None,
        "gpu_uuid": None,
        "bdf_guest": None,
        "bdf_host": None,
        "vram_gib": None,
        "power_limit_w": None,
        "power_draw_w_mean": None,
        "power_draw_w_max": None,
        "sm_mhz_mean": None,
        "sm_mhz_peak": None,
        "mem_mhz_mean": None,
        "mem_mhz_peak": None,
    }


def collect_gpu_rows(targets: list[dict],
                     adapter_paths: list[str | Path] | None = None
                     ) -> tuple[list[dict], list[dict]]:
    """Per-GPU rows from server-adapter/1 files; missing values stay None."""
    declared: dict[str, list[str]] = {}
    for t in targets:
        for uuid in t.get("gpu_uuids", []):
            declared.setdefault(uuid, []).append(t["id"])

    rows: list[dict] = []
    adapter_info: list[dict] = []
    covered: set[str] = set()
    for raw_path in adapter_paths or []:
        path = Path(raw_path)
        if not path.exists():
            adapter_info.append({
                "path": str(path), "loaded": False,
                "status": NOT_SUPPLIED,
                "reason": "adapter file missing; GPU values left empty",
            })
            continue
        try:
            adapter = load_server_adapter(path)
        except AdapterError as exc:
            raise ValueError(f"invalid server adapter {path}: {exc}") from exc
        adapter_info.append({
            "path": str(path), "loaded": True, "status": "ok",
            "reason": None,
        })
        for gpu in adapter.get("gpus", []):
            uuid = gpu.get("uuid")
            if not isinstance(uuid, str) or not uuid.strip():
                uuid = None
            if uuid is not None:
                covered.add(uuid)
            sampler = gpu.get("sampler") if isinstance(gpu.get("sampler"), dict) else {}
            power = sampler.get("power_draw_w") if isinstance(
                sampler.get("power_draw_w"), dict) else {}
            sm = sampler.get("sm_mhz") if isinstance(
                sampler.get("sm_mhz"), dict) else {}
            mem = sampler.get("mem_mhz") if isinstance(
                sampler.get("mem_mhz"), dict) else {}
            row = _empty_gpu_row(declared.get(uuid, []), source="server-adapter/1",
                                 adapter_file=str(path))
            row.update({
                "index": gpu.get("index") if _is_int(gpu.get("index")) else None,
                "gpu_uuid": uuid,
                "bdf_guest": gpu.get("bdf_guest"),
                "bdf_host": gpu.get("bdf_host"),
                "vram_gib": gpu.get("vram_gib"),
                "power_limit_w": gpu.get("power_limit_w"),
                "power_draw_w_mean": power.get("mean"),
                "power_draw_w_max": power.get("max"),
                "sm_mhz_mean": sm.get("mean"),
                "sm_mhz_peak": sm.get("peak"),
                "mem_mhz_mean": mem.get("mean"),
                "mem_mhz_peak": mem.get("peak"),
            })
            rows.append(row)

    for uuid, target_ids in declared.items():
        if uuid in covered:
            continue
        row = _empty_gpu_row(target_ids, source=NOT_SUPPLIED)
        row["gpu_uuid"] = uuid
        rows.append(row)
    return rows, adapter_info


def _extract_request(result: Any, *, client: int, request_index: int,
                     target: dict) -> dict:
    ok = bool(getattr(result, "ok", False))
    error = None if ok else (getattr(result, "error", None) or "request_failed")
    completion_tokens = _valid_int(getattr(result, "completion_tokens", None))
    prompt_tokens = _valid_int(getattr(result, "prompt_tokens", None))
    ttft_ms = _valid_num(getattr(result, "ttft_ms", None))
    wall_ms = _valid_num(getattr(result, "wall_ms", None))
    decode_tps = _valid_num(getattr(result, "decode_tps", None)) if ok else None
    decode_wall_ms = _valid_num(getattr(result, "decode_wall_ms", None)) if ok else None
    timings_raw = getattr(result, "timings", None)
    timings = dict(timings_raw) if isinstance(timings_raw, dict) else None
    predicted_n = None
    predicted_ms = None
    engine_rate = None
    if timings is not None:
        pn = timings.get("predicted_n")
        pm = timings.get("predicted_ms")
        if _is_num(pn) and float(pn) >= 0:
            predicted_n = float(pn)
        if _is_num(pm) and float(pm) >= 0:
            predicted_ms = float(pm)
        if predicted_n and predicted_ms and predicted_ms > 0 and ok:
            engine_rate = 1000.0 * predicted_n / predicted_ms
    finish_reason = getattr(result, "finish_reason", None)
    if not isinstance(finish_reason, str) or not finish_reason.strip():
        finish_reason = None
    return {
        "client": client,
        "request_index": request_index,
        "target_id": target["id"],
        "endpoint": target["endpoint"],
        "model": target["model"],
        "ok": ok,
        "error": error,
        "completion_tokens": completion_tokens,
        "prompt_tokens": prompt_tokens,
        "ttft_ms": ttft_ms,
        "wall_ms": wall_ms,
        "decode_tps": decode_tps,
        "decode_wall_ms": decode_wall_ms,
        "finish_reason": finish_reason,
        "timings": timings,
        "predicted_n": predicted_n,
        "predicted_ms": predicted_ms,
        "engine_single_request_rate_tps": engine_rate,
        "start_monotonic_ms": None,
        "end_monotonic_ms": None,
    }


def _summarize(doc: dict) -> None:
    requests = doc["requests"]
    targets = doc["targets"]
    run = doc["run"]
    starts = [r["start_monotonic_ms"] for r in requests
              if r.get("start_monotonic_ms") is not None]
    ends = [r["end_monotonic_ms"] for r in requests
            if r.get("end_monotonic_ms") is not None]
    first_start = min(starts) if starts else None
    last_end = max(ends) if ends else None
    wall_ms = (max(0.0, last_end - first_start)
               if first_start is not None and last_end is not None else None)
    wall_s = wall_ms / 1000.0 if wall_ms is not None else 0.0

    ok_requests = [r for r in requests if r["ok"]]
    total_tokens = sum(r["completion_tokens"] or 0 for r in ok_requests)
    agg_output_tps = (total_tokens / wall_s
                      if wall_s > 0 and total_tokens >= 0 else None)
    error_count = sum(1 for r in requests if not r["ok"])
    total_count = len(requests)
    error_rate = (error_count / total_count) if total_count else None

    ttft_values = [r["ttft_ms"] for r in ok_requests
                   if r["ttft_ms"] is not None]
    decode_values = [r["decode_tps"] for r in ok_requests
                     if r["decode_tps"] is not None]
    mean_decode = sum(decode_values) / len(decode_values) if decode_values else None
    total_pn = sum(r["predicted_n"] or 0.0 for r in ok_requests)
    total_pm = sum(r["predicted_ms"] or 0.0 for r in ok_requests)
    engine_rate = (1000.0 * total_pn / total_pm
                   if total_pm > 0 and total_pn > 0 else None)

    target_summaries = []
    for target in targets:
        group = [r for r in requests if r["target_id"] == target["id"]]
        ok_group = [r for r in group if r["ok"]]
        err_group = [r for r in group if not r["ok"]]
        tokens = sum(r["completion_tokens"] or 0 for r in ok_group)
        if err_group and ok_group:
            status = "degraded"
        elif group and not ok_group:
            status = "failed"
        elif not group:
            status = "unused"
        else:
            status = "ok"
        group_ttft = [r["ttft_ms"] for r in ok_group
                      if r["ttft_ms"] is not None]
        group_decode = [r["decode_tps"] for r in ok_group
                        if r["decode_tps"] is not None]
        group_pn = sum(r["predicted_n"] or 0.0 for r in ok_group)
        group_pm = sum(r["predicted_ms"] or 0.0 for r in ok_group)
        target_summaries.append({
            "id": target["id"],
            "endpoint": target["endpoint"],
            "model": target["model"],
            "weight": target["weight"],
            "slots": target["slots"],
            "queue_slots": target["queue_slots"],
            "request_count": len(group),
            "ok_count": len(ok_group),
            "error_count": len(err_group),
            "error_rate": (len(err_group) / len(group)) if group else None,
            "status": status,
            "completion_tokens": tokens,
            "output_tps_common_wall": (tokens / wall_s if wall_s > 0 else None),
            "output_token_share": (tokens / total_tokens
                                   if total_tokens > 0 else None),
            "mean_request_decode_tps": (sum(group_decode) / len(group_decode)
                                        if group_decode else None),
            "engine_mean_single_request_rate_tps": (
                1000.0 * group_pn / group_pm
                if group_pm > 0 and group_pn > 0 else None),
            "ttft_ms": _ttft_summary(group_ttft),
            "errors": [r["error"] for r in err_group if r.get("error")][:5],
        })

    total_slots = sum(t["slots"] + t["queue_slots"] for t in targets)
    queueing_expected = run["client_count"] > total_slots
    summary = {
        "agg_output_tps": agg_output_tps,
        "agg_output_tps_definition": AGG_DEFINITION,
        "total_completion_tokens": total_tokens,
        "common_wall_ms": wall_ms,
        "request_count": total_count,
        "ok_count": len(ok_requests),
        "error_count": error_count,
        "error_rate": error_rate,
        "ttft_ms": _ttft_summary(ttft_values),
        "mean_request_decode_tps": mean_decode,
        "mean_request_decode_tps_definition": (
            "arithmetic mean of per-request decode_tps; "
            "mean single-request rate, NOT aggregate throughput"),
        "engine_mean_single_request_rate_tps": engine_rate,
        "engine_mean_single_request_rate_definition": ENGINE_RATE_DEFINITION,
        "total_slots": total_slots,
        "queueing_expected": queueing_expected,
        "scaling": {
            "allowed": not queueing_expected,
            "reason": "queueing_expected" if queueing_expected else None,
            "statement": ("queueing_expected: no scaling statement"
                          if queueing_expected else
                          "coarse queueing screen passed; NOT an authoritative "
                          "scaling statement (see assess_scaling)"),
            "definition": SUMMARY_SCALING_DEFINITION,
        },
        "scaling_definition": SUMMARY_SCALING_DEFINITION,
        "target_contributions": target_summaries,
    }
    doc["summary"] = summary
    doc["run"]["common_wall_ms"] = wall_ms
    doc["run"]["first_start_monotonic_ms"] = first_start
    doc["run"]["last_end_monotonic_ms"] = last_end
    doc["run"]["total_slots"] = total_slots
    doc["run"]["queueing_expected"] = queueing_expected
    doc["run"]["scaling_allowed"] = not queueing_expected
    doc["run"]["scaling_definition"] = SUMMARY_SCALING_DEFINITION


async def run_peer_load(
    targets: list[dict] | dict,
    *,
    peer_group: str = "solo",
    arm: str,
    client_count: int = 1,
    context: str | int = "1k",
    output_tokens: int = 256,
    requests_per_client: int = 1,
    pair_id: str,
    temperature: float = 0.0,
    top_p: float = 0.95,
    top_k: int | None = 20,
    seed: int | None = None,
    timeout: float = 600.0,
    api_key: str | None = None,
    extra_body: dict | None = None,
    server_adapters: list[str | Path] | None = None,
    nonce: str | None = None,
    rng: random.Random | None = None,
    stream_fn=None,
    log=None,
) -> dict:
    """Run the barrier + closed-loop peer load and return a peer-load/1 doc."""
    norm_targets = normalize_targets(targets)
    if not isinstance(peer_group, str) or not peer_group.strip():
        raise ValueError("peer_group must be a non-empty string")
    if not isinstance(arm, str) or not arm.strip():
        raise ValueError("arm must be a non-empty string")
    if not isinstance(pair_id, str) or not pair_id.strip():
        raise ValueError("pair_id must be a non-empty string")
    if not _is_int(client_count) or client_count < 1:
        raise ValueError("client_count must be an integer >= 1")
    if not _is_int(requests_per_client) or requests_per_client < 1:
        raise ValueError("requests_per_client must be an integer >= 1")
    if not _is_int(output_tokens) or output_tokens < 1:
        raise ValueError("output_tokens must be an integer >= 1")
    context_tokens = parse_stage_tokens(context)
    stage = stage_label(context_tokens)
    total_requests = client_count * requests_per_client

    # New nonce per arm; same prompt template/parameters across paired arms.
    rng = rng or random.SystemRandom()
    run_nonce = nonce if isinstance(nonce, str) and nonce.strip() else make_nonce(rng)
    parameters = {
        "temperature": float(temperature),
        "top_p": float(top_p),
        "top_k": top_k,
        "seed": seed,
        "max_tokens": int(output_tokens),
    }
    templates: list[str] = []
    nonce_tag = format_nonce_tag(run_nonce)
    for client_index in range(client_count):
        for request_index in range(requests_per_client):
            templates.append(_prompt_template(
                context_tokens, pair_id, stage, client_index, request_index))
    template_sha = _template_hash(templates, parameters)

    schedule = build_target_schedule(norm_targets, total_requests)
    gpu_rows, adapter_info = collect_gpu_rows(norm_targets, server_adapters)

    stream = stream_fn or stream_chat
    records: list[dict | None] = [None] * total_requests
    ready = {"count": 0}
    barrier_event = asyncio.Event()
    barrier_release = {"ms": None}

    async def worker(client_index: int) -> None:
        ready["count"] += 1
        if ready["count"] == client_count:
            barrier_release["ms"] = time.monotonic() * 1000.0
            barrier_event.set()
        await barrier_event.wait()
        for request_index in range(requests_per_client):
            slot = client_index * requests_per_client + request_index
            target = norm_targets[schedule[slot]]
            content = f"{nonce_tag}{templates[slot]}"
            messages = [{"role": "user", "content": content}]
            start_ms = time.monotonic() * 1000.0
            try:
                result = await stream(
                    target["endpoint"], target["model"], messages,
                    max_tokens=output_tokens,
                    temperature=temperature, top_p=top_p, top_k=top_k,
                    seed=seed, category="peer", prompt_id=f"{arm}-c{client_index}-r{request_index}",
                    extra_body=extra_body, timeout=timeout, api_key=api_key,
                )
                record = _extract_request(
                    result, client=client_index,
                    request_index=request_index, target=target)
            except Exception as exc:  # visible error, closed loop continues
                record = {
                    "client": client_index,
                    "request_index": request_index,
                    "target_id": target["id"],
                    "endpoint": target["endpoint"],
                    "model": target["model"],
                    "ok": False,
                    "error": f"{type(exc).__name__}: {exc}",
                    "completion_tokens": None,
                    "prompt_tokens": None,
                    "ttft_ms": None,
                    "wall_ms": None,
                    "decode_tps": None,
                    "decode_wall_ms": None,
                    "finish_reason": None,
                    "timings": None,
                    "predicted_n": None,
                    "predicted_ms": None,
                    "engine_single_request_rate_tps": None,
                }
            end_ms = time.monotonic() * 1000.0
            record["start_monotonic_ms"] = start_ms
            record["end_monotonic_ms"] = max(start_ms, end_ms)
            if record.get("wall_ms") is None:
                record["wall_ms"] = max(0.0, end_ms - start_ms)
            records[slot] = record

    await asyncio.gather(*(worker(c) for c in range(client_count)))
    requests = [r for r in records if r is not None]

    doc: dict[str, Any] = {
        "schema": SCHEMA_ID,
        "run": {
            "peer_group": peer_group,
            "arm": arm,
            "pair_id": pair_id,
            "stage": stage,
            "context_tokens": context_tokens,
            "output_tokens": int(output_tokens),
            "requests_per_client": int(requests_per_client),
            "client_count": int(client_count),
            "total_requests": total_requests,
            "nonce": run_nonce,
            "template_sha256": template_sha,
            "parameters": parameters,
            "barrier_release_monotonic_ms": barrier_release["ms"],
            "server_adapters": adapter_info,
        },
        "targets": [
            {**t, "request_count": sum(
                1 for r in requests if r["target_id"] == t["id"])}
            for t in norm_targets
        ],
        "gpus": gpu_rows,
        "requests": requests,
        "summary": {},
    }
    _summarize(doc)
    if log:
        s = doc["summary"]
        log(f"[peer-run] {arm} stage={stage} C={client_count} "
            f"agg_output_tps={s['agg_output_tps']} "
            f"errors={s['error_count']}/{s['request_count']}")
    return doc


# --- scaling assessment -----------------------------------------------------

def _doc_models(doc: dict) -> list[str]:
    models: list[str] = []
    for t in doc.get("targets", []):
        m = t.get("model")
        if isinstance(m, str) and m not in models:
            models.append(m)
    return models


def _doc_stage(doc: dict):
    run = doc.get("run", {})
    return run.get("stage"), run.get("context_tokens")


def _cell_valid(doc: dict) -> bool:
    summary = doc.get("summary", {})
    run = doc.get("run", {})
    total = run.get("total_requests")
    requests = doc.get("requests", [])
    return (isinstance(total, int) and len(requests) == total
            and summary.get("error_count") == 0)


def _mean_decode_for_model(doc: dict, model: str) -> float | None:
    vals = [r["decode_tps"] for r in doc.get("requests", [])
            if r.get("ok") and r.get("model") == model
            and isinstance(r.get("decode_tps"), (int, float))
            and not isinstance(r.get("decode_tps"), bool)]
    return sum(vals) / len(vals) if vals else None


def _compat_values(doc: dict) -> tuple[Any, Any]:
    run = doc.get("run", {})
    return run.get("template_sha256"), run.get("parameters")


def _template_parameters_compatible(candidate: dict, baseline: dict
                                    ) -> tuple[bool, list[str], list[str]]:
    """Compare prompt template hash and request parameters between two arms.

    Both fields are emitted per arm by ``run_peer_load``.  If either arm does
    not expose them, the comparison fails honestly instead of assuming equal
    defaults; a scaling statement needs proven-equal prompts and parameters.
    """
    c_tpl, c_params = _compat_values(candidate)
    b_tpl, b_params = _compat_values(baseline)
    mismatched: list[str] = []
    missing: list[str] = []
    if not (isinstance(c_tpl, str) and c_tpl.strip()
            and isinstance(b_tpl, str) and b_tpl.strip()):
        missing.append("template_sha256")
    elif c_tpl != b_tpl:
        mismatched.append("template_sha256")
    if not (isinstance(c_params, dict) and isinstance(b_params, dict)):
        missing.append("parameters")
    elif c_params != b_params:
        mismatched.append("parameters")
    return not mismatched and not missing, mismatched, missing


def assess_scaling(candidate: dict, baselines: list[dict] | dict) -> dict:
    """Assess scaling only for same pair_id + stage + template + parameters.

    Valid cells must also share the prompt template hash and request
    parameters, otherwise a plausible speedup would compare different work.
    Missing compatibility fields refuse scaling instead of guessing defaults.
    Task 107 mixes two different models in one arm: then no common speedup is
    emitted; instead per-model decode-rate loss against the matching solo arm
    is reported.  Single-model pools get a speedup only when pairing, stage,
    compatibility, validity and the slot rule all allow it.
    """
    if isinstance(baselines, dict):
        baselines = [baselines]
    cand_run = candidate.get("run", {})
    cand_pair = cand_run.get("pair_id")
    cand_stage, cand_ctx = _doc_stage(candidate)
    result: dict[str, Any] = {
        "pair_id": cand_pair,
        "stage": cand_stage,
        "candidate_arm": cand_run.get("arm"),
        "baseline_arm": None,
        "allowed": False,
        "scaling": "not_allowed",
        "reason": None,
        "mismatch_fields": [],
        "missing_fields": [],
        "speedup": None,
        "common_speedup": None,
        "per_model_loss": None,
        "baseline_arm_by_model": {},
    }
    if not _cell_valid(candidate):
        result["reason"] = "invalid_cell"
        return result
    if candidate.get("summary", {}).get("queueing_expected"):
        result["reason"] = "queueing_expected"
        return result

    c_tpl, c_params = _compat_values(candidate)
    cand_missing = []
    if not (isinstance(c_tpl, str) and c_tpl.strip()):
        cand_missing.append("template_sha256")
    if not isinstance(c_params, dict):
        cand_missing.append("parameters")
    if cand_missing:
        result["reason"] = "template_or_parameters_missing"
        result["missing_fields"] = sorted(cand_missing)
        return result

    cand_models = _doc_models(candidate)
    matched: list[tuple[dict, list[str]]] = []
    compatible: list[tuple[dict, list[str]]] = []
    any_mismatch: set[str] = set()
    any_missing: set[str] = set()
    for baseline in baselines:
        b_run = baseline.get("run", {})
        if b_run.get("pair_id") != cand_pair:
            continue
        if _doc_stage(baseline) != (cand_stage, cand_ctx):
            continue
        matched.append((baseline, _doc_models(baseline)))
        ok, mismatched, missing = _template_parameters_compatible(
            candidate, baseline)
        if ok:
            compatible.append((baseline, _doc_models(baseline)))
        else:
            any_mismatch.update(mismatched)
            any_missing.update(missing)
    if not matched:
        result["reason"] = "unpaired_cell"
        return result
    if not compatible:
        result["reason"] = ("template_or_parameters_mismatch"
                            if any_mismatch
                            else "template_or_parameters_missing")
        result["mismatch_fields"] = sorted(any_mismatch)
        result["missing_fields"] = sorted(any_missing)
        return result
    matched = compatible

    # Multi-model arm (Task 107): loss per model, never a common speedup.
    if len(cand_models) > 1:
        per_model: dict[str, dict] = {}
        for model in cand_models:
            base = None
            for baseline, b_models in matched:
                if b_models == [model] and _cell_valid(baseline) and not \
                        baseline.get("summary", {}).get("queueing_expected"):
                    if base is None or (
                            (baseline["summary"].get("agg_output_tps") or 0)
                            > (base["summary"].get("agg_output_tps") or 0)):
                        base = baseline
            peer_rate = _mean_decode_for_model(candidate, model)
            entry = {
                "peer_mean_request_decode_tps": peer_rate,
                "baseline_arm": base.get("run", {}).get("arm") if base else None,
                "baseline_mean_request_decode_tps": (
                    _mean_decode_for_model(base, model) if base else None),
                "loss_pct": None,
            }
            if base is not None:
                result["baseline_arm_by_model"][model] = base["run"].get("arm")
                b_rate = entry["baseline_mean_request_decode_tps"]
                if (b_rate is not None and b_rate > 0
                        and peer_rate is not None):
                    entry["loss_pct"] = 100.0 * (b_rate - peer_rate) / b_rate
            per_model[model] = entry
        result["per_model_loss"] = per_model
        result["reason"] = "multiple_models_no_common_speedup"
        return result

    # Single-model arm (e.g. same-model replica pool): pick the best valid
    # matching baseline.
    base = None
    for baseline, b_models in matched:
        if b_models != cand_models:
            continue
        if not _cell_valid(baseline):
            continue
        if baseline.get("summary", {}).get("queueing_expected"):
            continue
        if base is None or (
                (baseline["summary"].get("agg_output_tps") or 0)
                > (base["summary"].get("agg_output_tps") or 0)):
            base = baseline
    if base is None:
        result["reason"] = "no_valid_same_model_baseline"
        return result
    cand_tps = candidate.get("summary", {}).get("agg_output_tps")
    base_tps = base.get("summary", {}).get("agg_output_tps")
    result["baseline_arm"] = base.get("run", {}).get("arm")
    if not (_is_num(cand_tps) and _is_num(base_tps) and float(base_tps) > 0):
        result["reason"] = "throughput_not_supplied"
        return result
    speedup = float(cand_tps) / float(base_tps)
    result["allowed"] = True
    result["scaling"] = "allowed"
    result["speedup"] = speedup
    result["common_speedup"] = speedup
    return result


def validate_peer_load(doc: Any) -> list[str]:
    """Structural honesty checks for a ``peer-load/1`` document."""
    issues: list[str] = []
    if not isinstance(doc, dict):
        return ["document must be an object"]
    if doc.get("schema") != SCHEMA_ID:
        issues.append(f"schema must be {SCHEMA_ID!r}")
    summary = doc.get("summary")
    if not isinstance(summary, dict):
        return issues + ["summary must be an object"]
    ttft = summary.get("ttft_ms")
    if isinstance(ttft, dict):
        n = ttft.get("n")
        if not (_is_int(n) and n >= 100) and ttft.get("p95") != NOT_SUPPLIED:
            issues.append("ttft_ms.p95 must be 'not_supplied' when n < 100")
    if summary.get("agg_output_tps") is not None and not _is_num(
            summary.get("agg_output_tps")):
        issues.append("agg_output_tps must be a finite number or null")
    if summary.get("queueing_expected"):
        scaling = summary.get("scaling")
        if not isinstance(scaling, dict) or scaling.get("allowed") is not False:
            issues.append("queueing_expected must disable the scaling statement")
    return issues


# --- report rendering (peer-load/1: markdown + standalone HTML) ------------ #

def _peer_fmt_num(value, digits: int = 3) -> str:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return NOT_SUPPLIED if value is None else str(value)
    try:
        return f"{float(value):,.{digits}f}"
    except (TypeError, ValueError):
        return str(value)


def _peer_fairness_section(doc: dict) -> dict:
    from . import fairness
    fair = doc.get("fairness")
    if not isinstance(fair, dict):
        fair = fairness.peer_load_fairness(doc)
    return fair


def _peer_gpu_vram_rows(doc: dict) -> list[dict]:
    """Per-GPU VRAM/power rows from server_meta/server_adapter (never CSV)."""
    from . import b4_report
    values = b4_report.server_values(doc)
    gpus = b4_report._gpu_list(values)
    rows = []
    for idx, g in enumerate(gpus):
        rows.append({
            "index": g.get("index", idx),
            "name": g.get("name"),
            "vram_used_mib": g.get("vram_used_mib"),
            "vram_total_mib": g.get("vram_total_mib"),
            "power_limit_w": g.get("power_limit_w"),
        })
    return rows


_GPU_NOT_SUPPLIED = "not supplied"
_GPU_MISS_REASON = ("Feld fehlt in server_meta/server_adapter; nicht aus "
                    "targets oder Power-CSV abgeleitet")


def _peer_gpu_cell(value: Any) -> str:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return _GPU_NOT_SUPPLIED if value in (None, "") else str(value)
    return f"{float(value):,.0f}"


def _peer_gpu_missing_note(rows: list[dict]) -> str:
    """Reason text under the peer GPU/VRAM table (same wording as Haupt-B4)."""
    fields: list[str] = []
    if not rows:
        fields.append("GPU-Modell, GPU-VRAM belegt / gesamt, GPU-Wattlimit")
    else:
        if any(g.get("name") in (None, "") for g in rows):
            fields.append("GPU-Modell")
        if any(g.get("vram_used_mib") in (None, "")
               or g.get("vram_total_mib") in (None, "") for g in rows):
            fields.append("GPU-VRAM belegt / gesamt")
        if any(g.get("power_limit_w") in (None, "") for g in rows):
            fields.append("GPU-Wattlimit")
    if fields:
        return (f"Fehlende Metadaten bleiben `{_GPU_NOT_SUPPLIED}`: "
                + ", ".join(fields) + f" ({_GPU_MISS_REASON}).")
    return ("Quelle: server_meta/server_adapter; fehlende Metadaten bleiben "
            f"`{_GPU_NOT_SUPPLIED}` ({_GPU_MISS_REASON}).")


def render_peer_load_markdown(doc: dict) -> str:
    """Full Markdown report rendered from the ``peer-load/1`` document."""
    from .b4_report import _fairness_md
    doc = doc if isinstance(doc, dict) else {}
    run = doc.get("run") if isinstance(doc.get("run"), dict) else {}
    summary = doc.get("summary") if isinstance(doc.get("summary"), dict) else {}
    md: list[str] = ["# BetterBench peer-run report", ""]
    if doc.get("status") == "partial":
        reason = doc.get("partial_reason") or "reason not recorded"
        md += [f"> **⚠️ PARTIAL REPORT** — {reason}", ""]
    md += [
        f"- **schema**: `{doc.get('schema', SCHEMA_ID)}` · "
        f"**status**: {doc.get('status') or 'complete'}",
        f"- **arm**: `{run.get('arm', 'not_supplied')}` · "
        f"**peer group**: `{run.get('peer_group', 'not_supplied')}` · "
        f"**pair id**: `{run.get('pair_id', 'not_supplied')}`",
        f"- **stage**: `{run.get('stage', 'not_supplied')}` · "
        f"**client count**: {run.get('client_count', 'not_supplied')} · "
        f"**requests/client**: {run.get('requests_per_client', 'not_supplied')}",
        f"- **run_id**: `{doc.get('run_id', 'not_supplied')}` · "
        f"**comment**: {doc.get('comment') or 'kein Kommentar angegeben'}",
        "",
        "## Summary",
        "",
        "| Feld | Wert |",
        "|---|---:|",
        f"| request_count | {summary.get('request_count', 0)} |",
        f"| ok_count | {summary.get('ok_count', 0)} |",
        f"| error_count | {summary.get('error_count', 0)} |",
        f"| common_wall_ms | {_peer_fmt_num(summary.get('common_wall_ms'), 3)} |",
        f"| agg_output_tps | {_peer_fmt_num(summary.get('agg_output_tps'), 3)} |",
        f"| total_completion_tokens | {summary.get('total_completion_tokens', 0)} |",
        f"| engine_mean_single_request_rate_tps | "
        f"{_peer_fmt_num(summary.get('engine_mean_single_request_rate_tps'), 3)} |",
        f"| total_slots | {summary.get('total_slots', 'not_supplied')} |",
        f"| queueing_expected | {summary.get('queueing_expected', 'not_supplied')} |",
        "",
        f"- **agg_output_tps_definition**: {summary.get('agg_output_tps_definition', NOT_SUPPLIED)}",
        f"- **engine_mean_single_request_rate_definition**: "
        f"{summary.get('engine_mean_single_request_rate_definition', NOT_SUPPLIED)}",
        "",
    ]
    ttft = summary.get("ttft_ms")
    if isinstance(ttft, dict):
        md += ["### TTFT (ms)", "",
               f"- n={ttft.get('n')} · mean={_peer_fmt_num(ttft.get('mean'), 3)} · "
               f"median={_peer_fmt_num(ttft.get('median'), 3)} · "
               f"p95={ttft.get('p95')} (not supplied below n=100)", ""]
    contribs = summary.get("target_contributions") or []
    if contribs:
        md += ["### Target contributions", "",
               "| Target | Status | Req | OK | Err | Tokens | tok/s common wall | "
               "mean req decode tok/s | engine single-request rate tok/s |",
               "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
        for c in contribs:
            if not isinstance(c, dict):
                continue
            md.append(
                f"| {c.get('id')} | {c.get('status')} | {c.get('request_count')} | "
                f"{c.get('ok_count')} | {c.get('error_count')} | "
                f"{c.get('completion_tokens')} | "
                f"{_peer_fmt_num(c.get('output_tps_common_wall'), 3)} | "
                f"{_peer_fmt_num(c.get('mean_request_decode_tps'), 3)} | "
                f"{_peer_fmt_num(c.get('engine_mean_single_request_rate_tps'), 3)} |")
        md.append("")
    targets = doc.get("targets") if isinstance(doc.get("targets"), list) else []
    if targets:
        md += ["## Targets", "",
               "| id | endpoint | model | gpu_uuids | slots | queue_slots | weight | requests |",
               "|---|---|---|---|---:|---:|---:|---:|"]
        for t in targets:
            if not isinstance(t, dict):
                continue
            md.append(
                f"| {t.get('id')} | `{t.get('endpoint')}` | {t.get('model')} | "
                f"{', '.join(str(x) for x in (t.get('gpu_uuids') or []))} | "
                f"{t.get('slots')} | {t.get('queue_slots')} | {t.get('weight')} | "
                f"{t.get('request_count', NOT_SUPPLIED)} |")
        md.append("")
    requests = doc.get("requests") if isinstance(doc.get("requests"), list) else []
    if requests:
        md += ["## Requests", "",
               "| client | req | target | ok | error | prompt_tok | completion_tok | "
               "ttft_ms | wall_ms | decode_tps | finish_reason |",
               "|---:|---:|---|---|---|---:|---:|---:|---:|---:|---|"]
        for r in requests:
            if not isinstance(r, dict):
                continue
            md.append(
                f"| {r.get('client')} | {r.get('request_index')} | "
                f"{r.get('target_id')} | {r.get('ok')} | "
                f"{r.get('error') or ''} | {r.get('prompt_tokens')} | "
                f"{r.get('completion_tokens')} | {_peer_fmt_num(r.get('ttft_ms'), 3)} | "
                f"{_peer_fmt_num(r.get('wall_ms'), 3)} | "
                f"{_peer_fmt_num(r.get('decode_tps'), 3)} | "
                f"{r.get('finish_reason') or ''} |")
        md.append("")
    fair = _peer_fairness_section(doc)
    md.append(_fairness_md(fair))
    gpu_rows = _peer_gpu_vram_rows(doc)
    md += ["## Server GPU / VRAM (from server_meta/server_adapter)", "",
           "| GPU | Modell | VRAM belegt (MiB) | VRAM gesamt (MiB) | Wattlimit (W) |",
           "|---|---|---:|---:|---:|"]
    if gpu_rows:
        for g in gpu_rows:
            md.append(
                f"| GPU{g.get('index')} | {g.get('name') or _GPU_NOT_SUPPLIED} | "
                f"{_peer_gpu_cell(g.get('vram_used_mib'))} | "
                f"{_peer_gpu_cell(g.get('vram_total_mib'))} | "
                f"{_peer_gpu_cell(g.get('power_limit_w'))} |")
    else:
        md.append(f"| GPU0 | {_GPU_NOT_SUPPLIED} | {_GPU_NOT_SUPPLIED} | {_GPU_NOT_SUPPLIED} | {_GPU_NOT_SUPPLIED} |")
    md.append(f"- {_peer_gpu_missing_note(gpu_rows)}")
    md.append("")
    ps = doc.get("power_series") if isinstance(doc.get("power_series"), dict) else {}
    pe = doc.get("power_energy") if isinstance(doc.get("power_energy"), dict) else {}
    md += ["## Power / Energie", "",
           f"- **power_series**: available={ps.get('available', NOT_SUPPLIED)} · "
           f"gpu_count={ps.get('gpu_count', NOT_SUPPLIED)} · "
           f"n={ps.get('n', NOT_SUPPLIED)} · "
           f"rows_skipped={ps.get('rows_skipped', NOT_SUPPLIED)} · "
           f"invalid_power_gap_count={ps.get('invalid_power_gap_count', NOT_SUPPLIED)} · "
           f"duplicate_rows={ps.get('duplicate_rows', NOT_SUPPLIED)}"]
    if ps.get("reason"):
        md.append(f"- **power_series reason**: {ps.get('reason')}")
    if isinstance(ps.get("gpus"), dict) and ps.get("gpus"):
        md += ["", "| GPU-UUID | mean_w | min_w | max_w | n | missing_samples | sample_coverage |",
               "|---|---:|---:|---:|---:|---:|---:|"]
        for uuid, g in ps["gpus"].items():
            if not isinstance(g, dict):
                continue
            md.append(
                f"| {uuid} | {_peer_fmt_num(g.get('mean_w'), 3)} | "
                f"{_peer_fmt_num(g.get('min_w'), 3)} | "
                f"{_peer_fmt_num(g.get('max_w'), 3)} | {g.get('n')} | "
                f"{g.get('missing_samples')} | {_peer_fmt_num(g.get('sample_coverage'), 4)} |")
    if isinstance(pe.get("phases"), dict):
        md += ["", "| Phase | energy_j | covered_s | coverage_fraction | gap_detected | gap_s |",
               "|---|---:|---:|---:|---|---:|"]
        for phase, e in pe["phases"].items():
            if not isinstance(e, dict):
                continue
            md.append(
                f"| {phase} | {_peer_fmt_num(e.get('energy_j'), 4)} | "
                f"{_peer_fmt_num(e.get('covered_s'), 3)} | "
                f"{_peer_fmt_num(e.get('coverage_fraction'), 4)} | "
                f"{e.get('gap_detected', NOT_SUPPLIED)} | "
                f"{_peer_fmt_num(e.get('gap_s'), 3)} |")
    md.append("")
    tel = doc.get("telemetry") if isinstance(doc.get("telemetry"), dict) else {}
    art = doc.get("telemetry_artifact") if isinstance(
        doc.get("telemetry_artifact"), dict) else (tel.get("artifact") or {})
    md += ["## Telemetry", "",
           f"- **schema**: {tel.get('schema', NOT_SUPPLIED)} · "
           f"**available**: {tel.get('available', NOT_SUPPLIED)} · "
           f"**reason**: {tel.get('reason', NOT_SUPPLIED)}",
           f"- **artifact**: file={art.get('file', NOT_SUPPLIED)} · "
           f"sha256={art.get('sha256', NOT_SUPPLIED)} · "
           f"bytes={art.get('bytes', NOT_SUPPLIED)} · "
           f"lines={art.get('lines', NOT_SUPPLIED)} · append_only={art.get('append_only')}",
           ""]
    prov = tel.get("provider") if isinstance(tel.get("provider"), dict) else {}
    if prov:
        md.append(f"- **provider**: endpoint={prov.get('endpoint_base', NOT_SUPPLIED)} · "
                  f"model={prov.get('model', NOT_SUPPLIED)} · "
                  f"clock_id={prov.get('clock_id', NOT_SUPPLIED)}")
        md.append("")
    scope = tel.get("collector_scope") if isinstance(tel.get("collector_scope"), dict) else None
    if scope:
        md.append(f"- **collector_scope**: mode={scope.get('mode', NOT_SUPPLIED)} · "
                  f"target_id={scope.get('target_id', NOT_SUPPLIED)} · "
                  f"target_count={scope.get('target_count', NOT_SUPPLIED)} · "
                  f"covered={scope.get('covered_target_ids', [])} · "
                  f"uncovered={scope.get('uncovered_target_ids', [])}")
        if scope.get("warning"):
            md.append(f"- **collector_scope warning**: {scope['warning']}")
        md.append("")
    meta = doc.get("server_meta") if isinstance(doc.get("server_meta"), dict) else {}
    if meta:
        md += ["## Server metadata", "", "| Feld | Wert |", "|---|---|"]
        for key in sorted(meta):
            val = meta.get(key)
            if isinstance(val, (dict, list)):
                text = json.dumps(val, ensure_ascii=False, sort_keys=True)
            else:
                text = str(val)
            md.append(f"| {key} | {text.replace('|', '\\|')} |")
        md.append("")
    return "\n".join(md).rstrip() + "\n"


def render_peer_load_html(doc: dict) -> str:
    """Standalone HTML report (inline CSS, no external references)."""
    import html as _html
    from .b4_report import _fairness_html
    doc = doc if isinstance(doc, dict) else {}
    esc = lambda v: _html.escape("" if v is None else str(v))
    run = doc.get("run") if isinstance(doc.get("run"), dict) else {}
    summary = doc.get("summary") if isinstance(doc.get("summary"), dict) else {}
    parts: list[str] = []
    if doc.get("status") == "partial":
        parts.append('<p class="partial"><strong>⚠️ PARTIAL REPORT</strong> — '
                     + esc(doc.get("partial_reason") or "reason not recorded")
                     + "</p>")
    parts.append(
        "<ul class=\"meta\">"
        f"<li><b>schema</b>: <code>{esc(doc.get('schema', SCHEMA_ID))}</code> · "
        f"<b>status</b>: {esc(doc.get('status') or 'complete')}</li>"
        f"<li><b>arm</b>: <code>{esc(run.get('arm', NOT_SUPPLIED))}</code> · "
        f"<b>peer group</b>: <code>{esc(run.get('peer_group', NOT_SUPPLIED))}</code> · "
        f"<b>pair id</b>: <code>{esc(run.get('pair_id', NOT_SUPPLIED))}</code></li>"
        f"<li><b>stage</b>: <code>{esc(run.get('stage', NOT_SUPPLIED))}</code> · "
        f"<b>client count</b>: {esc(run.get('client_count', NOT_SUPPLIED))} · "
        f"<b>requests/client</b>: {esc(run.get('requests_per_client', NOT_SUPPLIED))}</li>"
        f"<li><b>run_id</b>: <code>{esc(doc.get('run_id', NOT_SUPPLIED))}</code> · "
        f"<b>comment</b>: {esc(doc.get('comment') or 'kein Kommentar angegeben')}</li>"
        "</ul>")
    rows = [
        ("request_count", summary.get("request_count", 0)),
        ("ok_count", summary.get("ok_count", 0)),
        ("error_count", summary.get("error_count", 0)),
        ("common_wall_ms", _peer_fmt_num(summary.get("common_wall_ms"), 3)),
        ("agg_output_tps", _peer_fmt_num(summary.get("agg_output_tps"), 3)),
        ("total_completion_tokens", summary.get("total_completion_tokens", 0)),
        ("engine_mean_single_request_rate_tps",
         _peer_fmt_num(summary.get("engine_mean_single_request_rate_tps"), 3)),
        ("total_slots", summary.get("total_slots", NOT_SUPPLIED)),
        ("queueing_expected", summary.get("queueing_expected", NOT_SUPPLIED)),
    ]
    parts.append('<section><h2>Summary</h2><table><tbody>'
                 + "".join(f"<tr><th>{esc(k)}</th><td>{esc(v)}</td></tr>"
                           for k, v in rows)
                 + "</tbody></table>"
                 + f'<p class="note">{esc(summary.get("agg_output_tps_definition", NOT_SUPPLIED))}</p>'
                 + f'<p class="note">{esc(summary.get("engine_mean_single_request_rate_definition", NOT_SUPPLIED))}</p>'
                 + "</section>")
    ttft = summary.get("ttft_ms")
    if isinstance(ttft, dict):
        parts.append(
            '<section><h3>TTFT (ms)</h3><p>'
            f"n={esc(ttft.get('n'))} · mean={esc(_peer_fmt_num(ttft.get('mean'), 3))} · "
            f"median={esc(_peer_fmt_num(ttft.get('median'), 3))} · "
            f"p95={esc(ttft.get('p95'))} (not supplied below n=100)</p></section>")
    contribs = summary.get("target_contributions") or []
    if contribs:
        body = "".join(
            "<tr>"
            f"<td>{esc(c.get('id'))}</td><td>{esc(c.get('status'))}</td>"
            f"<td>{esc(c.get('request_count'))}</td><td>{esc(c.get('ok_count'))}</td>"
            f"<td>{esc(c.get('error_count'))}</td><td>{esc(c.get('completion_tokens'))}</td>"
            f"<td>{esc(_peer_fmt_num(c.get('output_tps_common_wall'), 3))}</td>"
            f"<td>{esc(_peer_fmt_num(c.get('mean_request_decode_tps'), 3))}</td>"
            f"<td>{esc(_peer_fmt_num(c.get('engine_mean_single_request_rate_tps'), 3))}</td>"
            "</tr>"
            for c in contribs if isinstance(c, dict))
        parts.append(
            '<section><h3>Target contributions</h3><table><thead><tr>'
            "<th>Target</th><th>Status</th><th>Req</th><th>OK</th><th>Err</th>"
            "<th>Tokens</th><th>tok/s common wall</th><th>mean req decode tok/s</th>"
            "<th>engine single-request rate tok/s</th></tr></thead><tbody>"
            + body + "</tbody></table></section>")
    targets = doc.get("targets") if isinstance(doc.get("targets"), list) else []
    if targets:
        body = "".join(
            "<tr>"
            f"<td>{esc(t.get('id'))}</td><td><code>{esc(t.get('endpoint'))}</code></td>"
            f"<td>{esc(t.get('model'))}</td>"
            f"<td>{esc(', '.join(str(x) for x in (t.get('gpu_uuids') or [])))}</td>"
            f"<td>{esc(t.get('slots'))}</td><td>{esc(t.get('queue_slots'))}</td>"
            f"<td>{esc(t.get('weight'))}</td>"
            f"<td>{esc(t.get('request_count', NOT_SUPPLIED))}</td></tr>"
            for t in targets if isinstance(t, dict))
        parts.append(
            '<section><h2>Targets</h2><table><thead><tr><th>id</th><th>endpoint</th>'
            "<th>model</th><th>gpu_uuids</th><th>slots</th><th>queue_slots</th>"
            "<th>weight</th><th>requests</th></tr></thead><tbody>"
            + body + "</tbody></table></section>")
    requests = doc.get("requests") if isinstance(doc.get("requests"), list) else []
    if requests:
        body = "".join(
            "<tr>"
            f"<td>{esc(r.get('client'))}</td><td>{esc(r.get('request_index'))}</td>"
            f"<td>{esc(r.get('target_id'))}</td><td>{esc(r.get('ok'))}</td>"
            f"<td>{esc(r.get('error') or '')}</td><td>{esc(r.get('prompt_tokens'))}</td>"
            f"<td>{esc(r.get('completion_tokens'))}</td>"
            f"<td>{esc(_peer_fmt_num(r.get('ttft_ms'), 3))}</td>"
            f"<td>{esc(_peer_fmt_num(r.get('wall_ms'), 3))}</td>"
            f"<td>{esc(_peer_fmt_num(r.get('decode_tps'), 3))}</td>"
            f"<td>{esc(r.get('finish_reason') or '')}</td></tr>"
            for r in requests if isinstance(r, dict))
        parts.append(
            '<section><h2>Requests</h2><table><thead><tr><th>client</th><th>req</th>'
            "<th>target</th><th>ok</th><th>error</th><th>prompt_tok</th>"
            "<th>completion_tok</th><th>ttft_ms</th><th>wall_ms</th>"
            "<th>decode_tps</th><th>finish_reason</th></tr></thead><tbody>"
            + body + "</tbody></table></section>")
    fair = _peer_fairness_section(doc)
    parts.append(_fairness_html(fair))
    gpu_rows = _peer_gpu_vram_rows(doc)
    if gpu_rows:
        gbody = "".join(
            "<tr>"
            f"<td>GPU{esc(g.get('index'))}</td><td>{esc(g.get('name') or _GPU_NOT_SUPPLIED)}</td>"
            f"<td>{esc(_peer_gpu_cell(g.get('vram_used_mib')))}</td>"
            f"<td>{esc(_peer_gpu_cell(g.get('vram_total_mib')))}</td>"
            f"<td>{esc(_peer_gpu_cell(g.get('power_limit_w')))}</td></tr>"
            for g in gpu_rows)
    else:
        gbody = (f"<tr><td>GPU0</td><td>{_GPU_NOT_SUPPLIED}</td><td>{_GPU_NOT_SUPPLIED}</td>"
                 f"<td>{_GPU_NOT_SUPPLIED}</td><td>{_GPU_NOT_SUPPLIED}</td></tr>")
    parts.append(
        "<section><h2>Server GPU / VRAM (from server_meta/server_adapter)</h2>"
        "<table><thead><tr><th>GPU</th><th>Modell</th><th>VRAM belegt (MiB)</th>"
        "<th>VRAM gesamt (MiB)</th><th>Wattlimit (W)</th></tr></thead><tbody>"
        + gbody + "</tbody></table>"
        f'<p class="note">{esc(_peer_gpu_missing_note(gpu_rows))}</p>'
        "</section>")
    ps = doc.get("power_series") if isinstance(doc.get("power_series"), dict) else {}
    pe = doc.get("power_energy") if isinstance(doc.get("power_energy"), dict) else {}
    p_html = (
        "<section><h2>Power / Energie</h2>"
        f"<p>power_series: available={esc(ps.get('available', NOT_SUPPLIED))} · "
        f"gpu_count={esc(ps.get('gpu_count', NOT_SUPPLIED))} · "
        f"n={esc(ps.get('n', NOT_SUPPLIED))} · "
        f"rows_skipped={esc(ps.get('rows_skipped', NOT_SUPPLIED))} · "
        f"invalid_power_gap_count={esc(ps.get('invalid_power_gap_count', NOT_SUPPLIED))} · "
        f"duplicate_rows={esc(ps.get('duplicate_rows', NOT_SUPPLIED))}</p>")
    if isinstance(ps.get("gpus"), dict) and ps.get("gpus"):
        gbody = "".join(
            "<tr>"
            f"<td>{esc(uuid)}</td><td>{esc(_peer_fmt_num(g.get('mean_w'), 3))}</td>"
            f"<td>{esc(_peer_fmt_num(g.get('min_w'), 3))}</td>"
            f"<td>{esc(_peer_fmt_num(g.get('max_w'), 3))}</td>"
            f"<td>{esc(g.get('n'))}</td><td>{esc(g.get('missing_samples'))}</td>"
            f"<td>{esc(_peer_fmt_num(g.get('sample_coverage'), 4))}</td></tr>"
            for uuid, g in ps["gpus"].items() if isinstance(g, dict))
        p_html += (
            "<table><thead><tr><th>GPU-UUID</th><th>mean_w</th><th>min_w</th>"
            "<th>max_w</th><th>n</th><th>missing_samples</th>"
            "<th>sample_coverage</th></tr></thead><tbody>"
            + gbody + "</tbody></table>")
    if isinstance(pe.get("phases"), dict):
        ebody = "".join(
            "<tr>"
            f"<td>{esc(phase)}</td><td>{esc(_peer_fmt_num(e.get('energy_j'), 4))}</td>"
            f"<td>{esc(_peer_fmt_num(e.get('covered_s'), 3))}</td>"
            f"<td>{esc(_peer_fmt_num(e.get('coverage_fraction'), 4))}</td>"
            f"<td>{esc(e.get('gap_detected', NOT_SUPPLIED))}</td>"
            f"<td>{esc(_peer_fmt_num(e.get('gap_s'), 3))}</td></tr>"
            for phase, e in pe["phases"].items() if isinstance(e, dict))
        p_html += (
            "<table><thead><tr><th>Phase</th><th>energy_j</th><th>covered_s</th>"
            "<th>coverage_fraction</th><th>gap_detected</th><th>gap_s</th>"
            "</tr></thead><tbody>" + ebody + "</tbody></table>")
    parts.append(p_html + "</section>")
    tel = doc.get("telemetry") if isinstance(doc.get("telemetry"), dict) else {}
    art = doc.get("telemetry_artifact") if isinstance(
        doc.get("telemetry_artifact"), dict) else (tel.get("artifact") or {})
    prov = tel.get("provider") if isinstance(tel.get("provider"), dict) else {}
    scope = tel.get("collector_scope") if isinstance(tel.get("collector_scope"), dict) else None
    parts.append(
        "<section><h2>Telemetry</h2><ul>"
        f"<li><b>schema</b>: {esc(tel.get('schema', NOT_SUPPLIED))} · "
        f"<b>available</b>: {esc(tel.get('available', NOT_SUPPLIED))} · "
        f"<b>reason</b>: {esc(tel.get('reason', NOT_SUPPLIED))}</li>"
        f"<li><b>artifact</b>: file={esc(art.get('file', NOT_SUPPLIED))} · "
        f"sha256=<code>{esc(art.get('sha256', NOT_SUPPLIED))}</code> · "
        f"bytes={esc(art.get('bytes', NOT_SUPPLIED))} · "
        f"lines={esc(art.get('lines', NOT_SUPPLIED))} · "
        f"append_only={esc(art.get('append_only'))}</li>"
        + (f"<li><b>provider</b>: endpoint={esc(prov.get('endpoint_base', NOT_SUPPLIED))} · "
           f"model={esc(prov.get('model', NOT_SUPPLIED))} · "
           f"clock_id={esc(prov.get('clock_id', NOT_SUPPLIED))}</li>" if prov else "")
        + (f"<li><b>collector_scope</b>: mode={esc(scope.get('mode', NOT_SUPPLIED))} · "
           f"target_id={esc(scope.get('target_id', NOT_SUPPLIED))} · "
           f"target_count={esc(scope.get('target_count', NOT_SUPPLIED))} · "
           f"covered={esc(scope.get('covered_target_ids', []))} · "
           f"uncovered={esc(scope.get('uncovered_target_ids', []))}"
           + (f" · <b>warning</b>: {esc(scope['warning'])}" if scope.get('warning') else "")
           + "</li>" if scope else "")
        + "</ul></section>")
    meta = doc.get("server_meta") if isinstance(doc.get("server_meta"), dict) else {}
    if meta:
        body = "".join(
            f"<tr><th>{esc(k)}</th><td>{esc(json.dumps(meta[k], ensure_ascii=False, sort_keys=True) if isinstance(meta[k], (dict, list)) else meta[k])}</td></tr>"
            for k in sorted(meta))
        parts.append("<section><h2>Server metadata</h2><table><tbody>"
                     + body + "</tbody></table></section>")
    title = f"BetterBench peer-run — {run.get('arm', 'run')}"
    return (
        "<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\">"
        f"<title>{esc(title)}</title><style>"
        "body{font-family:system-ui,sans-serif;max-width:1100px;margin:2rem auto;"
        "padding:0 1rem;color:#16171c;background:#fff}h1{font-size:1.5rem}"
        "table{border-collapse:collapse;width:100%;margin:.5rem 0;font-size:13px}"
        "th,td{border:1px solid #d0d4dc;padding:4px 6px;text-align:left}"
        "thead th{background:#f2f4f8}code{font-family:ui-monospace,monospace}"
        ".note{font-size:12px;color:#555}.partial{background:#fff3cd;"
        "border:1px solid #ffd166;padding:.6rem}.meta{font-size:13px}"
        ".b4-fairness h3{margin-top:1.5rem}td.num{text-align:right}"
        "</style></head><body>"
        f"<h1>{esc(title)}</h1>" + "\n".join(parts) + "</body></html>\n"
    )

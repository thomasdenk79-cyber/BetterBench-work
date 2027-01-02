"""Orchestration: single-stream, concurrency sweep, and interleaved paired A/B.

Uses the stdlib streaming client wrapped in threads (asyncio.to_thread) for
real parallelism under the concurrency sweep.
"""
from __future__ import annotations

import asyncio
import math
import random
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .client import RunResult, delivery_gaps, is_context_length_error, stream_chat
from .engine_fields import ALIASES
from .config import Config
from .corpus import Prompt, nonce, with_nonce
from .metrics import (paired_ci_halfwidth_pct, paired_compare,
                      required_pairs_for_mde)
from .multiturn import make_session_turns, run_session
from .prefill import make_prefill_messages


def _reasoning_body(cfg: Config) -> dict | None:
    if cfg.reasoning_effort is None:
        return None
    return {"reasoning_effort": cfg.reasoning_effort}


def _extra_body(cfg: Config) -> dict | None:
    """One request-body overlay for every call site: reasoning effort plus any
    explicit chat_template_kwargs. Both are top-level OpenAI body fields, so a
    plain merge is correct; None keeps the server default body unchanged."""
    body: dict = {}
    body.update(cfg.extra_body() or {})
    body.update(_reasoning_body(cfg) or {})
    return body or None


def _prompt_temp(cfg: Config, p: Prompt) -> float:
    """Effective sampling temperature for one prompt: an explicit --greedy
    run wins over per-prompt temperatures; otherwise the corpus override
    wins over the run-level temperature."""
    if cfg.greedy:
        return 0.0
    return p.temperature if p.temperature is not None else cfg.effective_temp()


def _effective_tokens(r) -> int:
    """Validated output-token count; chunks/updates never promote to tokens.

    Bool/string/negative/missing usage values contribute zero, not n_chunks.
    """
    ct = getattr(r, "completion_tokens", None)
    if isinstance(ct, int) and not isinstance(ct, bool) and ct > 0:
        return ct
    return 0


def _engine_field_lists(recs: list[RunResult]) -> dict[str, list[float]]:
    """Per-run engine field values (if the server supplied any), by alias."""
    out: dict[str, list[float]] = {}
    for r in recs:
        eng = getattr(r, "engine", None)
        if not isinstance(eng, dict):
            continue
        for field in ALIASES:
            entry = eng.get(field)
            if isinstance(entry, dict):
                entry = entry.get("value")
            if isinstance(entry, (int, float)) and not isinstance(entry, bool):
                out.setdefault(field, []).append(float(entry))
    return out


async def _one(endpoint: str, model: str, p: Prompt, cfg: Config,
               rng: random.Random, api_key: str | None = None) -> RunResult:
    msgs = with_nonce(p.messages, nonce(rng)) if cfg.unique_nonce else p.messages
    temp = _prompt_temp(cfg, p)
    res = await stream_chat(
        endpoint, model, msgs,
        max_tokens=p.max_tokens,
        temperature=temp,
        top_p=cfg.top_p, top_k=cfg.top_k,
        seed=p.seed if p.seed is not None else cfg.seed,
        category=p.category, prompt_id=p.id, timeout=cfg.timeout_s,
        api_key=api_key, extra_body=_extra_body(cfg))
    res.temperature = temp
    return res


# --------------------------------------------------------------------------- #
# Single stream (batch = 1)
# --------------------------------------------------------------------------- #
async def single_stream(endpoint: str, model: str,
                        corpus: dict[str, list[Prompt]], cfg: Config,
                        log=print, api_key: str | None = None,
                        cold: dict | None = None) -> dict[str, list[dict]]:
    """Measured (warm) runs per category.

    ``cold`` (optional mutable out-param) receives the *first* call per
    category — the first request after start, before any warmup — as its
    own sample; warm numbers never average it in.  System sampling is owned
    by the CLI's single phase-tagged ``SystemSampler`` (no per-category
    sampler threads here).
    """
    results: dict[str, list[dict]] = {}
    rng = random.Random()
    for cat, prompts in corpus.items():
        log(f"[single] {cat}: warmup {cfg.warmup} + {cfg.runs_per_category} runs")
        first = True
        for i in range(cfg.warmup):
            r = await _one(endpoint, model, prompts[i % len(prompts)], cfg, rng,
                           api_key)
            if first and cold is not None:
                cold[cat] = r.as_dict()
            first = False
        recs = []
        for i in range(cfg.runs_per_category):
            p = prompts[i % len(prompts)]
            r = await _one(endpoint, model, p, cfg, rng, api_key)
            if first and cold is not None:
                cold[cat] = r.as_dict()
            first = False
            if not r.ok:
                log(f"  ! {cat}/{p.id}: {r.error}")
            recs.append(r.as_dict())
        results[cat] = recs
    return results


# --------------------------------------------------------------------------- #
# Concurrency sweep
# --------------------------------------------------------------------------- #
async def concurrency_sweep(endpoint: str, model: str,
                            corpus: dict[str, list[Prompt]], cfg: Config,
                            log=print, max_ctx: int | None = None,
                            api_key: str | None = None) -> list[dict]:
    """Concurrency sweep with optional auto-scaling.

    With ``cfg.auto_concurrency_scale`` and a level-1 baseline,
    ``concurrency_scale_levels`` are attempted only while scaling stays
    good: after the last base level and after each scale level except the
    last, ``aggregate_tps(level)/aggregate_tps(1)`` must be >=
    ``concurrency_scale_min_efficiency`` (default 0.80), else the sweep
    stops.  Without auto-scaling, exactly ``concurrency_levels`` run.
    """
    # Blocking HTTP streams run one thread each (client.stream_chat ->
    # asyncio.to_thread), so the loop-owned executor must hold the whole
    # requested concurrency, not the CPU-sized default. asyncio.run() shuts
    # this loop's executor down after the sweep.
    base_levels = list(cfg.concurrency_levels)
    scale_levels = [l for l in cfg.concurrency_scale_levels if l not in base_levels]
    auto = bool(cfg.auto_concurrency_scale and 1 in base_levels and scale_levels)
    planned_levels = base_levels + (scale_levels if auto else [])
    asyncio.get_running_loop().set_default_executor(
        ThreadPoolExecutor(max_workers=max(planned_levels, default=1)))
    flat = [p for ps in corpus.values() for p in ps]
    rng = random.Random()
    out = []
    multiturn = cfg.concurrency_multiturn
    need = (cfg.cache_seed_tokens + cfg.cache_reply_max_tokens
            + cfg.prefill_ctx_margin)
    ctx_skip = (f"seed context exceeds max context {max_ctx} (needs ~{need} tok)"
                if multiturn and max_ctx is not None and need > max_ctx else None)
    if ctx_skip:
        log(f"[concurrency] skip multiturn sweep: {ctx_skip}")
    # Gate points: the last base level and each scale level except the last.
    # Below the efficiency threshold at a gate point, do not escalate.
    gate_levels = set()
    if auto:
        gate_levels.add(base_levels[-1])
        gate_levels.update(scale_levels[:-1])
    for level in planned_levels:
        # Multiturn mode counts conversations, not requests: `level` sessions
        # converse at once, each advancing its own history sequentially. That
        # is what an agent fleet does to a prefix cache, and the pressure the
        # sessions put on each other's cache is part of what gets measured.
        n_tasks = level if multiturn else cfg.concurrency_requests
        planned = level * cfg.cache_turns if multiturn else n_tasks
        if ctx_skip:
            out.append({
                "level": level, "requests": planned, "ok": 0, "wall_s": 0.0,
                "aggregate_tps": 0.0, "end_to_end_tps": 0.0,
                "aggregate_decode_tps": None, "decode_wall_s": 0.0,
                "ttft_ms": [], "decode_tps": [],
                "tokens_per_update": [], "cached_tokens": [], "batched_runs": 0,
                "sessions": level, "sessions_ok": 0, "skipped": ctx_skip,
                "seed_ttft_ms": [], "replay_ttft_ms": [], "replay_hit_pct": [],
            })
            continue
        log(f"[concurrency] level {level}: {n_tasks} "
            f"{'sessions' if multiturn else 'requests'}")
        sem = asyncio.Semaphore(level)
        recs: list[RunResult] = []
        # Multiturn splits by turn role within the session: the cold seed
        # (turn 1 of every session) and the replay turns are different
        # populations — pooling them makes TTFT p99 a seed-queueing number
        # wearing a warm-latency label.
        seeds: list[RunResult] = []
        replays: list[RunResult] = []
        sessions_ok = 0
        t0 = time.perf_counter()

        async def worker(idx: int):
            nonlocal sessions_ok
            async with sem:
                if multiturn:
                    rs, stopped = await run_session(
                        endpoint, model,
                        make_session_turns(cfg.cache_seed_tokens, nonce(rng),
                                           cfg.cache_turns, rng),
                        cfg, api_key=api_key, prompt_id_prefix=f"c{idx}")
                    if stopped:
                        log(f"  ! concurrency level {level} session {idx + 1}: "
                            f"{stopped}")
                    else:
                        sessions_ok += 1
                    recs.extend(rs)
                    if rs:
                        seeds.append(rs[0])
                        replays.extend(rs[1:])
                else:
                    recs.append(await _one(endpoint, model, flat[idx % len(flat)],
                                          cfg, rng, api_key))

        await asyncio.gather(*(worker(i) for i in range(n_tasks)))
        wall = time.perf_counter() - t0
        ok = [r for r in recs if r.ok]
        comp = sum(_effective_tokens(r) for r in ok)
        # Numerator and denominator of the weighted decode rate must cover the
        # same runs and the same token definition as per-run decode_tps
        # ((tokens - 1) / decode_wall; the first token belongs to TTFT): a run
        # without decode_wall_ms, or with <=1 token, contributes neither.
        _elig = [r for r in ok if (getattr(r, "decode_wall_ms", None) or 0.0) > 0
                 and _effective_tokens(r) > 1]
        comp_decode = sum(_effective_tokens(r) - 1 for r in _elig)
        # Two aggregates, deliberately separate: the token-weighted
        # decode rate sum((tokens-1))/sum(decode_wall) over eligible runs —
        # queueing and inter-request pauses excluded, comparable across levels —
        # and the end-to-end wall value comp/wall, which includes them. aggregate_tps
        # keeps its historical name/value for old readers; end_to_end_tps is
        # the explicit label.
        decode_wall_s = sum((getattr(r, "decode_wall_ms", None) or 0.0)
                            for r in _elig) / 1000.0
        row = {
            "level": level,
            "requests": planned if multiturn else len(recs),
            "ok": len(ok), "wall_s": wall,
            "aggregate_tps": (comp / wall) if wall else 0.0,
            "end_to_end_tps": (comp / wall) if wall else 0.0,
            "aggregate_decode_tps": (comp_decode / decode_wall_s) if decode_wall_s > 0
                                    else None,
            "decode_tokens": comp_decode,
            "decode_wall_s": decode_wall_s,
            "cached_share": [r.cached_tokens / r.prompt_tokens for r in ok
                             if getattr(r, "prompt_tokens", None)
                             and getattr(r, "cached_tokens", None) is not None],
            "ttft_ms": [r.ttft_ms for r in ok if r.ttft_ms],
            "wall_ms": [getattr(r, "wall_ms", None) for r in ok
                        if getattr(r, "wall_ms", None) is not None],
            "decode_wall_ms": [getattr(r, "decode_wall_ms", None) for r in ok
                               if getattr(r, "decode_wall_ms", None) is not None],
            "decode_tps": [r.decode_tps for r in ok if r.decode_tps],
            # Per-request gap series would dwarf the rest of the file at this
            # request count; the ratio is what the report needs to know whether
            # the level was streaming one token per update.
            "tokens_per_update": [r.tokens_per_update for r in ok
                                  if r.tokens_per_update],
            "cached_tokens": [r.cached_tokens for r in ok
                              if r.cached_tokens is not None],
            "batched_runs": sum(1 for r in ok if r.chunk_token_mismatch),
            "token_sources": [getattr(r, "token_source", None) or "unknown" for r in ok],
            **_engine_field_lists(ok),
        }
        if multiturn:
            # Hit needs the prompt denominator the pooled row never stored;
            # precompute it per replay turn (None when unreported, dropped).
            row.update({
                "sessions": level,
                "sessions_ok": sessions_ok,
                "seed_cached_tokens": [r.cached_tokens for r in seeds
                                       if r.ok and r.cached_tokens is not None],
                "seed_ttft_ms": [r.ttft_ms for r in seeds
                                 if r.ok and r.ttft_ms],
                "replay_ttft_ms": [r.ttft_ms for r in replays
                                   if r.ok and r.ttft_ms],
                "replay_hit_pct": [r.cached_tokens / r.prompt_tokens
                                   for r in replays
                                   if r.ok and r.cached_tokens is not None
                                   and r.prompt_tokens],
            })
        row["auto_scaled"] = bool(auto and level in scale_levels)
        out.append(row)
        if auto and level in gate_levels:
            base_row = next((r for r in out if r["level"] == 1), None)
            eff = (row["aggregate_tps"] / base_row["aggregate_tps"]
                   if base_row and base_row.get("aggregate_tps") else None)
            row["scaling_efficiency"] = eff
            if eff is None or eff < cfg.concurrency_scale_min_efficiency:
                log(f"[concurrency] auto-scale stop after level {level}: "
                    f"scaling efficiency {eff} < "
                    f"{cfg.concurrency_scale_min_efficiency} (vs C1) — "
                    f"not escalating to {scale_levels}")
                break
            log(f"[concurrency] auto-scale gate passed at level {level}: "
                f"scaling efficiency {eff:.2f} >= "
                f"{cfg.concurrency_scale_min_efficiency}")
    return out


# --------------------------------------------------------------------------- #
# Prompt-processing (prefill) sweep — throughput vs input depth
# --------------------------------------------------------------------------- #
async def prefill_sweep(endpoint: str, model: str, cfg: Config, log=print,
                        max_ctx: int | None = None,
                        api_key: str | None = None) -> list[dict]:
    """Sweep prefill throughput vs input depth.

    Depths that can't fit the model's context window are skipped rather than
    run, so a limited-context server doesn't return HTTP 400s mid-sweep:
      * if `max_ctx` is known, a depth needing more than it (plus the tiny
        decode and a small margin) is skipped up front;
      * regardless, if the server rejects a depth at runtime with a
        context-length error, that depth is marked skipped and abandoned.

    The nonce RNG is seeded from OS entropy, so no two invocations send the
    same prompt: a lane that keeps its cache warm between runs (a RAM/SSD KV
    tier) has nothing from a previous run to serve back. This is independent of
    `unique_nonce`, which decorates only the decode corpus: the prefill sweep
    stays honest even with `--no-unique-nonce`. `prefill_cacheable` is the one
    deliberate exception and sends the identical prompt every pass.
    """
    # Entropy-seeded on purpose: a fixed seed replays the same nonces, hence the
    # same prompts, on every run, and a persistent KV tier (RAM/SSD) would serve
    # them back from the previous run.
    rng = random.Random()
    out = []

    def skip_row(depth: int, reason: str) -> dict:
        return {"target_depth": depth, "skipped": True, "reason": reason,
                "prompt_tokens": [], "ttft_ms": [], "pp_tps": [],
                "tokens_per_update": [], "batched_runs": 0}

    for depth in cfg.prefill_depths:
        need = depth + cfg.prefill_max_tokens + cfg.prefill_ctx_margin
        if max_ctx is not None and need > max_ctx:
            log(f"[prefill] skip depth ~{depth}: needs ~{need} tok > model context {max_ctx}")
            out.append(skip_row(depth, f"exceeds max context {max_ctx} (needs ~{need} tok)"))
            continue

        log(f"[prefill] depth ~{depth} tok: warmup {cfg.prefill_warmup} + {cfg.prefill_runs}")

        async def one():
            # A fresh nonce per pass reseeds the body as well as tagging the
            # front, so no block of this prompt has been seen before. Only
            # `prefill_cacheable` asks for the identical, cacheable prompt.
            msgs = make_prefill_messages(
                depth, None if cfg.prefill_cacheable else nonce(rng))
            return await stream_chat(endpoint, model, msgs,
                                     max_tokens=cfg.prefill_max_tokens, temperature=0.0,
                                     top_p=cfg.top_p, top_k=cfg.top_k, seed=cfg.seed,
                                     category="prefill", prompt_id=f"pp{depth}",
                                     extra_body=_extra_body(cfg),
                                     timeout=cfg.timeout_s, api_key=api_key)

        rejected = False
        recs = []
        for _ in range(cfg.prefill_warmup + cfg.prefill_runs):
            r = await one()
            if is_context_length_error(r.error):
                rejected = True
                break
            recs.append(r)
        if rejected:
            log(f"[prefill] skip depth ~{depth}: server rejected (context length "
                f"exceeded){'' if max_ctx else '; consider --max-model-len'}")
            out.append(skip_row(depth, "server rejected: exceeds context length"))
            continue

        measured = recs[cfg.prefill_warmup:]          # drop warmup
        for r in measured:
            if not r.ok:
                log(f"  ! prefill depth {depth}: {r.error}")
        ok = [r for r in measured if r.ok]
        cold_first = None
        if recs and recs[0].ok:
            c0 = recs[0]
            cold_first = {
                "prompt_tokens": c0.prompt_tokens,
                "ttft_ms": c0.ttft_ms,
                "pp_tps": c0.pp_tps,
                "cached_share": (c0.cached_tokens / c0.prompt_tokens
                                 if c0.prompt_tokens and c0.cached_tokens is not None
                                 else None),
            }
            if isinstance(c0.timings, dict):
                cold_first["timings"] = dict(c0.timings)
        out.append({
            "target_depth": depth,
            "cold_first": cold_first,
            "prompt_tokens": [r.prompt_tokens for r in ok if r.prompt_tokens],
            "ttft_ms": [r.ttft_ms for r in ok if r.ttft_ms],
            "pp_tps": [r.pp_tps for r in ok if r.pp_tps],
            "tokens_per_update": [r.tokens_per_update for r in ok
                                  if r.tokens_per_update],
            "cached_tokens": [r.cached_tokens for r in ok
                              if r.cached_tokens is not None],
            # Per-run share, aligned by run rather than by position: cached_tokens
            # can be absent on individual runs, so zipping the two filtered lists
            # would pair values from different runs.
            "cached_share": [r.cached_tokens / r.prompt_tokens for r in ok
                             if r.prompt_tokens and r.cached_tokens is not None],
            "batched_runs": sum(1 for r in ok if r.chunk_token_mismatch),
            "cacheable": cfg.prefill_cacheable,
            "token_sources": [getattr(r, "token_source", None) or "unknown" for r in ok],
            **_engine_field_lists(ok),
        })
    return out


# --------------------------------------------------------------------------- #
# Interleaved paired A/B (repeatability path, plan §7)
# --------------------------------------------------------------------------- #
async def paired_ab(endpoint_a: str, endpoint_b: str, model: str,
                    corpus: dict[str, list[Prompt]], cfg: Config,
                    log=print, api_key_a: str | None = None,
                    api_key_b: str | None = None) -> dict:
    flat = [p for ps in corpus.values() for p in ps]
    rng = random.Random()
    a_tps: list[float] = []; b_tps: list[float] = []
    a_itl: list[float] = []; b_itl: list[float] = []
    batched = False
    n_failed = 0
    call_temps: list[float] = []
    call_sources: list[str] = []
    temps_by_cat: dict[str, list[float]] = {}
    sources_a: list[str] = []
    sources_b: list[str] = []
    attempted = {"a": 0, "b": 0}
    failed = {"a": 0, "b": 0}
    pair_mismatch = False
    wtok_a = wtok_b = 0
    wwall_a = wwall_b = 0.0

    def med(samples):
        return float(np.median(samples)) if samples else None

    async def call(ep, p, msgs):
        # A null A/B (same endpoint for a and b) gets a's key for both calls —
        # correct when the box is one server, and the keys are equal when they
        # are not.
        side = "a" if ep == endpoint_a else "b"
        attempted[side] += 1
        key = api_key_a if ep == endpoint_a else api_key_b
        temp = _prompt_temp(cfg, p)
        r = await stream_chat(ep, model, msgs, max_tokens=p.max_tokens,
                             temperature=temp,
                             top_p=cfg.top_p,
                             top_k=cfg.top_k,
                             seed=p.seed if p.seed is not None else cfg.seed,
                             timeout=cfg.timeout_s,
                             api_key=key, extra_body=_extra_body(cfg))
        r.temperature = temp
        if not r.ok:
            # A pair only counts when BOTH calls succeed, so a mis-keyed
            # endpoint 401s every call and the sweep would otherwise end as a
            # silent "pairs: 0". Surface each failure like the sibling phases.
            nonlocal n_failed
            n_failed += 1
            failed[side] += 1
            log(f"  ! {ep}: {r.error}")
        return r

    for i in range(cfg.warmup):
        p = flat[i % len(flat)]
        await call(endpoint_a, p, p.messages); await call(endpoint_b, p, p.messages)

    for i in range(cfg.ab_max_pairs):
        p = flat[i % len(flat)]
        msgs = with_nonce(p.messages, nonce(rng)) if cfg.unique_nonce else p.messages
        first_is_a = (i % 2 == 0)             # counterbalance order
        if first_is_a:
            ra = await call(endpoint_a, p, msgs); rb = await call(endpoint_b, p, msgs)
        else:
            rb = await call(endpoint_b, p, msgs); ra = await call(endpoint_a, p, msgs)
        # Median *stream-update* gap, not per-token ITL: on a speculative server
        # itl_ms is empty by construction, and pairing on it would drop every
        # pair (and used to raise TypeError on the None it left behind).
        ma = med(delivery_gaps(ra.update_gaps_ms))
        mb = med(delivery_gaps(rb.update_gaps_ms))
        if ra.ok and rb.ok and ra.decode_tps and rb.decode_tps \
                and _effective_tokens(ra) > 1 and _effective_tokens(rb) > 1 \
                and ma is not None and mb is not None:
            a_tps.append(ra.decode_tps); b_tps.append(rb.decode_tps)
            a_itl.append(ma); b_itl.append(mb)
            # Provenance covers measured pairs only: warmup and unpaired calls
            # are not measurement runs and must not enter the counts.
            call_temps += [ra.temperature, rb.temperature]
            _sa = getattr(ra, "token_source", None) or "unknown"
            _sb = getattr(rb, "token_source", None) or "unknown"
            if _sa != _sb:
                pair_mismatch = True
            sources_a.append(_sa)
            sources_b.append(_sb)
            wtok_a += _effective_tokens(ra) - 1
            wtok_b += _effective_tokens(rb) - 1
            wwall_a += (ra.decode_wall_ms or 0.0) / 1000.0
            wwall_b += (rb.decode_wall_ms or 0.0) / 1000.0
            temps_by_cat.setdefault(p.category, []).extend(
                [ra.temperature, rb.temperature])
            call_sources += [getattr(ra, "token_source", None) or "unknown",
                             getattr(rb, "token_source", None) or "unknown"]
            if ra.chunking == "batched" or rb.chunking == "batched":
                batched = True
        if len(a_tps) >= cfg.ab_min_pairs:
            hw = paired_ci_halfwidth_pct(a_tps, b_tps, cfg.conf)
            if hw <= cfg.target_mde_pct:
                log(f"[ab] CI half-width {hw:.2f}% <= {cfg.target_mde_pct}% "
                    f"after {len(a_tps)} pairs — stopping")
                break

    tps = paired_compare(a_tps, b_tps, "decode_tps", cfg.conf, higher_is_better=True)
    tps_dict = tps.as_dict()
    if pair_mismatch:
        # Never serialize a winner computed from mismatched token counters.
        tps_dict["significant"] = False
        tps_dict["verdict"] = "inconclusive — token sources differ per pair"
    if not a_tps and n_failed:
        log(f"[ab] no pairs survived: {n_failed} failed calls "
            f"(a pair counts only when both succeed) — see errors above")
    # Distinct corner: every call 200d but none had pairable data (e.g. a
    # server that emits one-chunk/batched updates) — pairs: 0 with zero
    # failures above only said "pairs: 0".
    if not a_tps and not n_failed and cfg.ab_max_pairs > 0:
        log("[ab] no pairs survived: all calls succeeded but none had "
            "pairable gap/throughput data (check the server's streaming "
            "shape — e.g. batched updates)")
    gap_metric = "update_gap_median_ms" if batched else "itl_median_ms"
    itl = paired_compare(a_itl, b_itl, gap_metric, cfg.conf,
                         higher_is_better=False)
    paired_cv = (float(np.std(np.array(b_tps) - np.array(a_tps), ddof=1) / np.mean(a_tps))
                 if len(a_tps) > 1 else 0.0)
    return {
        "endpoint_a": endpoint_a, "endpoint_b": endpoint_b, "model": model,
        "token_sources": call_sources, "temperatures": call_temps,
        "sources_by_side": {"a": sources_a, "b": sources_b},
        "attempted_calls": attempted, "failed_calls": failed,
        "weighted": {
            "a_tps": (wtok_a / wwall_a) if wwall_a > 0 else None,
            "b_tps": (wtok_b / wwall_b) if wwall_b > 0 else None,
            "pct_diff": ((wtok_b / wwall_b) / (wtok_a / wwall_a) - 1) * 100
                        if wwall_a > 0 and wwall_b > 0 and wtok_a > 0 else None},
        "temperatures_by_category": {c: sorted(set(v))
                                       for c, v in temps_by_cat.items()},
        "pairs": len(a_tps), "decode_tps": tps_dict,
        "pair_source_mismatch": pair_mismatch,
        "gap_median": {**itl.as_dict(), "batched": batched},
        "conf": cfg.conf, "target_mde_pct": cfg.target_mde_pct,
        "paired_cv": paired_cv,
        "pairs_needed_for_mde": required_pairs_for_mde(paired_cv, cfg.target_mde_pct, cfg.conf),
        "raw": {"a_tps": a_tps, "b_tps": b_tps, "a_itl": a_itl, "b_itl": b_itl},
    }


# --------------------------------------------------------------------------- #
# ABBA A1/B1/B2/A2 (fixed order, four raw blocks; interleaved A/B untouched)
# --------------------------------------------------------------------------- #
ABBA_ORDER: tuple[tuple[str, str], ...] = (
    ("A1", "a"), ("B1", "b"), ("B2", "b"), ("A2", "a"))


def _result_deliveries(r) -> int:
    gaps = getattr(r, "update_gaps_ms", []) or []
    n = getattr(r, "n_chunks", 0) or 0
    if not n:
        return len(delivery_gaps(gaps)) + 1 if gaps else 0
    return n - (len(gaps) - len(delivery_gaps(gaps)))


def summarize_abba_blocks(blocks: list[dict]) -> dict:
    """Block medians + B−A / drift summary from raw block dicts.

    Requires complete ABBA cycles in exact ``A1,B1,B2,A2`` order with matched
    identity where available.  A/B medians are means of the two block medians
    per cycle; drift is A2−A1 / B2−B1 in percent.  Missing, duplicated,
    out-of-order or mismatched blocks yield null values plus an explicit
    reason — never an unweighted mean fallback (OC-A-03).
    """
    def reject(reason: str) -> dict:
        return {"a_med": None, "b_med": None, "pct_diff": None,
                "drift_a_pct": None, "drift_b_pct": None, "reason": reason}

    expected = [label for label, _ in ABBA_ORDER]
    expected_side = dict(ABBA_ORDER)
    if not blocks:
        return reject("no ABBA blocks supplied")
    labels = [str(b.get("label") or "") for b in blocks]
    if any(l in expected for l in labels):
        stray = [l for l in labels if l not in expected]
        if stray:
            return reject("order mismatch: non-ABBA label(s) " + ", ".join(stray))
        missing = [l for l in expected if l not in set(labels)]
        if missing:
            return reject("incomplete cycle: missing " + ", ".join(missing))
        if len(labels) % len(expected) != 0:
            return reject("incomplete cycle: duplicate or trailing block(s)")
        for c in range(0, len(labels), len(expected)):
            cycle = blocks[c:c + len(expected)]
            if tuple(labels[c:c + len(expected)]) != tuple(expected):
                return reject(f"order mismatch: cycle {c // len(expected) + 1} is "
                              f"{labels[c:c + len(expected)]}, expected {expected}")
            for b, label in zip(cycle, expected):
                side = b.get("side")
                if side is not None and side != expected_side[label]:
                    return reject(f"side mismatch: {label} has side {side!r}, "
                                  f"expected {expected_side[label]!r}")
            # endpoint (and any other side-specific key) must match across the
            # two A blocks and across the two B blocks; shared identity keys
            # must match across all four.
            for key in ("endpoint", "corpus_hash", "config_hash", "hardware",
                        "block_id", "block", "cycle"):
                groups = ((0, 3), (1, 2)) if key == "endpoint" else ((0, 1, 2, 3),)
                for group in groups:
                    known = [cycle[i].get(key) for i in group
                             if cycle[i].get(key) is not None]
                    if known and len(set(known)) > 1:
                        return reject(f"identity mismatch: {key} differs within "
                                      f"cycle {c // len(expected) + 1}")
            for b, label in zip(cycle, expected):
                if not b.get("decode_tps"):
                    return reject(f"incomplete cycle: no decode_tps for {label}")
    else:
        return reject("order mismatch: no ABBA cycle labels found")

    def cycle_medians(cycle):
        return {label: float(np.median(b["decode_tps"]))
                for b, label in zip(cycle, expected)}

    def mean(values):
        return sum(values) / len(values) if values else None

    all_meds = [cycle_medians(blocks[c:c + len(expected)])
                for c in range(0, len(blocks), len(expected))]
    a_med = mean([(m["A1"] + m["A2"]) / 2 for m in all_meds])
    b_med = mean([(m["B1"] + m["B2"]) / 2 for m in all_meds])
    drift_a = mean([(m["A2"] / m["A1"] - 1) * 100
                    for m in all_meds if m["A1"] != 0])
    drift_b = mean([(m["B2"] / m["B1"] - 1) * 100
                    for m in all_meds if m["B1"] != 0])
    return {
        "a_med": a_med, "b_med": b_med,
        "pct_diff": ((b_med / a_med - 1) * 100
                     if a_med and b_med is not None else None),
        "drift_a_pct": drift_a, "drift_b_pct": drift_b,
        "reason": None,
    }


async def abba_ab(endpoint_a: str, endpoint_b: str, model: str,
                  corpus: dict[str, list[Prompt]], cfg: Config,
                  log=print, api_key_a: str | None = None,
                  api_key_b: str | None = None) -> dict:
    """Exactly four blocks in fixed order A1/B1/B2/A2.

    Each block is ``cfg.abba_repetitions`` passes over the whole corpus on
    one endpoint (warmup first, per endpoint).  No MDE stopping, no
    interleaving: ABBA exists to expose order/drift, so the four raw
    blocks are the result.
    """
    from .metrics import tpot_samples, summarize as _summ

    flat = [p for ps in corpus.values() for p in ps]
    rng = random.Random()
    endpoints = {"a": endpoint_a, "b": endpoint_b}
    keys = {"a": api_key_a, "b": api_key_b}

    async def call(ep: str, p: Prompt, msgs):
        side = "a" if ep == endpoint_a else "b"
        temp = _prompt_temp(cfg, p)
        r = await stream_chat(ep, model, msgs, max_tokens=p.max_tokens,
                              temperature=temp, top_p=cfg.top_p,
                              top_k=cfg.top_k,
                              seed=p.seed if p.seed is not None else cfg.seed,
                              timeout=cfg.timeout_s, api_key=keys[side],
                              extra_body=_extra_body(cfg))
        r.temperature = temp
        return r

    for i in range(cfg.warmup):
        p = flat[i % len(flat)]
        await call(endpoint_a, p, p.messages)
        await call(endpoint_b, p, p.messages)

    blocks = []
    for label, side in ABBA_ORDER:
        ep = endpoints[side]
        decode_tps: list[float] = []
        ttfts: list[float] = []
        gaps_med: list[float] = []
        wall = 0.0
        intervals = 0
        ok_n = failed_n = 0
        for _rep in range(max(1, cfg.abba_repetitions)):
            for p in flat:
                msgs = (with_nonce(p.messages, nonce(rng))
                        if cfg.unique_nonce else p.messages)
                r = await call(ep, p, msgs)
                if not r.ok:
                    failed_n += 1
                    log(f"  ! ABBA {label} {p.id}: {r.error}")
                    continue
                ok_n += 1
                if r.decode_tps:
                    decode_tps.append(r.decode_tps)
                if r.ttft_ms:
                    ttfts.append(r.ttft_ms)
                gm = float(np.median(delivery_gaps(r.update_gaps_ms))) \
                    if delivery_gaps(r.update_gaps_ms) else None
                if gm is not None:
                    gaps_med.append(gm)
                deliveries = _result_deliveries(r)
                if r.decode_wall_ms and deliveries > 1:
                    wall += r.decode_wall_ms
                    intervals += deliveries - 1
        ms_per_window = wall / intervals if intervals and wall > 0 else None
        tpot_d = _summ(tpot_samples(decode_tps))
        blocks.append({
            "label": label, "side": side, "endpoint": ep,
            "runs_ok": ok_n, "runs_failed": failed_n,
            "decode_tps": decode_tps, "ttft_ms": ttfts,
            "gap_median_ms": gaps_med,
            "decode_tps_med": float(np.median(decode_tps)) if decode_tps else None,
            "ttft_p95": (_summ(ttfts).p95 if ttfts else None),
            "tpot_p50_ms": tpot_d.median if tpot_d.n else None,
            "tpot_p95_ms": tpot_d.p95 if tpot_d.n else None,
            "ms_per_window": ms_per_window,
            "passes_per_s": 1000.0 / ms_per_window if ms_per_window else None,
            "window_basis": "client_stream_delivery",
            "engine_ms_per_window": None,
            "engine_passes_per_s": None,
        })
    return {
        "mode": "abba",
        "order": [label for label, _ in ABBA_ORDER],
        "endpoint_a": endpoint_a, "endpoint_b": endpoint_b, "model": model,
        "blocks": blocks,
        "summary": summarize_abba_blocks(blocks),
        "server_gpu": None, "server_power": None,
    }


# BBA-12: blockwise ABBA extension. Default None => use cfg.target_mde_pct.
# Assumption (audit left threshold open): "zu breit" means the pre-set t-CI over
# per-cycle B-A differences is wider than target_mde_pct (smallest effect of interest).
ABBA_CI_WIDTH_PCT_DEFAULT = None
# Guard (Nemotron BBA-12 Zweitpruefung): a CI-width threshold above 100 pp
# (percentage points of B-A percent difference) is not a usable stopping criterion
# (e.g. 100 means "stop when CI spans 100 pp", which is almost always true).
# Assumption (explicit): 100 pp is the hard upper bound; values above are rejected,
# not silently clamped, so the operator sees the misconfiguration.
ABBA_CI_WIDTH_PCT_MAX = 100.0


def _abba_cycle_ci(pct_diffs: list[float], conf: float) -> dict | None:
    """Two-sided t confidence interval over per-cycle B-A percent differences.

    Unit is the difference per full ABBA cycle (A1/B1/B2/A2), not per request.
    Returns None when fewer than 2 cycles are available (no CI for one cycle).
    Uses the project's dependency-free _t_crit: exact table for df<=5 at common
    confidence levels (df=1 95% = 12.7062047..., df=2 = 4.30265..., df=5 = 2.57058...);
    Cornish-Fisher fallback otherwise (small error, <1% for df>=2). Assumption
    (BBA-12, audit left method open): t-interval over cycle diffs is the method;
    the interval is descriptive, not a calibrated sequential test.
    """
    from .metrics import _t_crit
    n = len(pct_diffs)
    if n < 2:
        return None
    mean = sum(pct_diffs) / n
    var = sum((x - mean) ** 2 for x in pct_diffs) / (n - 1)
    std = var ** 0.5
    half = _t_crit(n - 1, conf) * std / (n ** 0.5)
    return {
        "n_cycles": n,
        "mean_pct_diff": mean,
        "std_pct_diff": std,
        "conf": conf,
        "ci_low_pct": mean - half,
        "ci_high_pct": mean + half,
        "ci_width_pct": 2 * half,
    }


def _aggregate_abba_cycles(cycles: list[dict], endpoint_a: str, endpoint_b: str,
                           model: str, *, planned: int, threshold: float,
                           conf: float, stop_reason: str) -> dict:
    """Aggregate multiple full ABBA cycles. Keeps all raw blocks."""
    all_blocks: list[dict] = []
    for c in cycles:
        for b in c.get("blocks") or []:
            all_blocks.append(dict(b, cycle=c.get("cycle")))
    pct_diffs = [c.get("summary", {}).get("pct_diff") for c in cycles]
    clean_diffs = [float(d) for d in pct_diffs if d is not None]
    ci = _abba_cycle_ci(clean_diffs, conf) if len(clean_diffs) >= 2 else None

    def _mean(key: str):
        vals = [c.get("summary", {}).get(key) for c in cycles]
        vals = [float(v) for v in vals if v is not None]
        return (sum(vals) / len(vals)) if vals else None

    full_preplanned = len(cycles) == planned
    # A 3rd cycle is only run after a data-dependent CI-width look at cycle 2
    # (see multiple_testing_note). Even when all planned cycles complete, that
    # adaptive gate means no alpha correction was applied, so a boolean
    # `significant` would be overconfident. Keep the boolean only for
    # non-adaptive full plans (planned <= 2: cycle 2 runs deterministically).
    adaptive_third_cycle_gate = planned > 2 and len(cycles) >= 2
    significance_eligible = full_preplanned and ci is not None and not adaptive_third_cycle_gate
    significant = None
    if significance_eligible and ci is not None:
        significant = (ci["ci_low_pct"] > 0) or (ci["ci_high_pct"] < 0)

    return {
        "mode": "abba",
        "order": [label for label, _ in ABBA_ORDER],
        "endpoint_a": endpoint_a, "endpoint_b": endpoint_b, "model": model,
        "blocks": all_blocks,
        "cycles": [
            {
                "cycle": c.get("cycle"),
                "blocks": c.get("blocks"),
                "summary": c.get("summary"),
                "mode": c.get("mode"),
                "order": c.get("order"),
            }
            for c in cycles
        ],
        "summary": {
            "a_med": _mean("a_med"),
            "b_med": _mean("b_med"),
            "pct_diff": _mean("pct_diff"),
            "drift_a_pct": _mean("drift_a_pct"),
            "drift_b_pct": _mean("drift_b_pct"),
            "n_cycles": len(cycles),
            "per_cycle_pct_diff": pct_diffs,
            "ci": ci,
            "significant": significant,
            "significance_eligible": significance_eligible,
        },
        "extension": {
            "planned_cycles": planned,
            "cycles_run": len(cycles),
            "stop_reason": stop_reason,
            "stopped_early": len(cycles) < planned,
            "ci_width_pct_threshold": threshold,
            "ci_width_threshold_note": (
                "threshold is an MDE assumption (smallest effect of interest), not a derived bound; "
                "default falls back to cfg.target_mde_pct when no explicit threshold is set. "
                "Praxishinweis (Nemotron BBA-12-Nachpruefung): Bei nur 2 Zyklen (df=1, t=12.706) "
                "feuert der fruehe Stopp bei echten Messdaten praktisch nie — er erfordert nahezu "
                "identische Zyklus-Differenzen (Varianz ~0); wer max_cycles 2..3 setzt, laeuft "
                "daher fast immer die vollen Zyklen."
            ),
            "ci_width_pct_observed": (ci["ci_width_pct"] if ci else None),
            "early_stop_warning": (
                (
                    f"Early stop at CI width {ci['ci_width_pct']:.4g} pp after {len(cycles)}/{planned} cycles "
                    f"({planned - len(cycles)} planned cycles remaining); threshold {threshold} pp. "
                    f"Multiple looks apply; no alpha correction — significance descriptive only."
                ) if (len(cycles) < planned and ci is not None) else None
            ),
            "conf": conf,
            "multiple_testing_note": (
                "Multiple looks / optional early stopping: cycles were evaluated "
                "sequentially against a pre-set CI-width threshold. "
                "Significance is reported as a boolean only for a non-adaptive full plan "
                "(planned <= 2 cycles completed; cycle 2 is deterministic). "
                "If a data-dependent 3rd-cycle gate was crossed (planned > 2) or the run "
                "stopped early, significance_eligible is false and significant is None: "
                "no alpha correction is applied, so the result is descriptive only, not "
                "confirmatory. Do not treat an early-stopped narrow CI as confirmatory significance."
            ),
            "statistics_unit": (
                "B-A percent difference per full ABBA cycle (A1/B1/B2/A2), not per request"
            ),
            "ci_method": (
                "two-sided t-interval over per-cycle pct_diff using dependency-free _t_crit "
                "(exact table for df<=5/common conf; Cornish-Fisher fallback otherwise); "
                "assumption (audit left method open). df=1 (2 cycles) uses exact t_{0.975,1}=12.706."
            ),
        },
        "server_gpu": None, "server_power": None,
    }


async def abba_ab_extended(endpoint_a: str, endpoint_b: str, model: str,
                           corpus: dict[str, list[Prompt]], cfg: Config,
                           log=print, api_key_a: str | None = None,
                           api_key_b: str | None = None,
                           max_cycles: int | None = None,
                           ci_width_pct: float | None = None) -> dict:
    """BBA-12: 1..N full ABBA cycles (wrapper around abba_ab, no behavior change).

    - planned==1: returns abba_ab() result unchanged (current behavior).
    - planned 2..3: runs full cycles sequentially; stops early only when the
      pre-set CI width over per-cycle B-A pct diffs is <= threshold.
    - Never runs a half cycle. All raw blocks are preserved.
    - Significance only after full pre-planned cycle count; multiple testing named.
    """
    planned = int(cfg.abba_max_cycles if max_cycles is None else max_cycles)
    if planned < 1 or planned > 3:
        raise ValueError(f"abba_max_cycles must be 1..3, got {planned}")
    threshold = ci_width_pct
    if threshold is None:
        threshold = cfg.abba_ci_width_pct
    if threshold is None:
        threshold = ABBA_CI_WIDTH_PCT_DEFAULT
    if threshold is None:
        # Assumption (BBA-12): audit left threshold open; use target_mde_pct.
        threshold = cfg.target_mde_pct
    threshold = float(threshold)
    if not math.isfinite(threshold) or threshold <= 0 or threshold > ABBA_CI_WIDTH_PCT_MAX:
        raise ValueError(
            f"abba_ci_width_pct must be in (0, {ABBA_CI_WIDTH_PCT_MAX}] percentage points "
            f"(got {threshold}); values > {ABBA_CI_WIDTH_PCT_MAX} make early stop meaningless. "
            f"Assumption: threshold is an MDE-like width bound, not a permissive cap."
        )

    if planned == 1:
        return await abba_ab(endpoint_a, endpoint_b, model, corpus, cfg,
                             log=log, api_key_a=api_key_a, api_key_b=api_key_b)

    cycles: list[dict] = []
    stop_reason = "max_cycles_reached"
    for i in range(planned):
        log(f"[abba] cycle {i + 1}/{planned} (planned={planned}, ci_width_threshold={threshold})")
        r = await abba_ab(endpoint_a, endpoint_b, model, corpus, cfg,
                          log=log, api_key_a=api_key_a, api_key_b=api_key_b)
        cycle = dict(r)
        cycle["cycle"] = i + 1
        cycle["blocks"] = [dict(b, cycle=i + 1) for b in (r.get("blocks") or [])]
        cycles.append(cycle)
        if len(cycles) >= planned:
            stop_reason = "max_cycles_reached"
            break
        if len(cycles) == 1:
            # No CI with one cycle; continue if more cycles are planned.
            continue
        diffs = [c.get("summary", {}).get("pct_diff") for c in cycles]
        if any(d is None for d in diffs):
            continue
        ci = _abba_cycle_ci([float(d) for d in diffs], cfg.conf)
        if ci is not None and ci["ci_width_pct"] <= threshold:
            stop_reason = "ci_narrow_enough"
            remaining = planned - len(cycles)
            log(f"[abba] early stop: CI width {ci['ci_width_pct']:.4g} pp <= threshold {threshold} pp "
                f"after {len(cycles)}/{planned} cycles ({remaining} planned cycles remaining) "
                f"— multiple looks apply, no alpha correction; significance is descriptive only.")
            break

    return _aggregate_abba_cycles(cycles, endpoint_a, endpoint_b, model,
                                  planned=planned, threshold=threshold,
                                  conf=cfg.conf, stop_reason=stop_reason)

"""Turn a results.json into a human-readable markdown report."""
from __future__ import annotations

import numpy as np

from .client import (MEASUREMENT_SCHEMA_VERSION, classify_chunking,
                     delivery_gaps, measured_delivery_gaps,
                     raw_delivery_gaps, validate_measurement_schema)
from .metrics import (Dist, enough_samples_for_percentile, itl_to_rate_samples,
                      summarize, tpot_ms, tpot_samples)
from .storage import COMMENT_MISSING_TEXT, comment_missing


def comment_header_lines(results: dict) -> list[str]:
    """Markdown header comment line/warning for v4-run envelopes only.

    Legacy reports without schema_version/run_id/comment stay byte-for-byte
    unchanged (the golden fixture relies on that).
    """
    if not ("comment" in results or results.get("run_id") is not None
            or results.get("schema_version") == MEASUREMENT_SCHEMA_VERSION):
        return []
    comment = results.get("comment")
    if comment_missing(comment):
        return [f"- **⚠️ comment**: {COMMENT_MISSING_TEXT}"]
    return [f"- **comment**: {comment}"]


def validate_envelope_schema(results: dict) -> None:
    """Reject a foreign top-level schema_version; legacy (absent) is accepted."""
    if isinstance(results, dict) and "schema_version" in results:
        validate_measurement_schema(results)


def run_gaps_ms(r: dict) -> list[float]:
    """Wall-clock gaps between stream updates for one run.

    Schema 2 records them directly. Schema 1 stored `itl_ms`, which was the same
    gaps multiplied by a single per-run scalar `n_chunks / completion_tokens` —
    so the measured series is exactly recoverable, and old results re-render
    under the honest columns instead of being refused.
    """
    validate_measurement_schema(r)
    gaps = r.get("update_gaps_ms")
    if gaps is not None:
        return gaps
    itl = r.get("itl_ms") or []
    _ct = r.get("completion_tokens")
    comp = (_ct if isinstance(_ct, int) and not isinstance(_ct, bool)
            and _ct > 0 else None)
    n = r.get("n_chunks")
    if itl and comp and isinstance(n, int) and not isinstance(n, bool) and n > 0:
        return [x * comp / n for x in itl]
    return list(itl)


def run_raw_gaps_ms(r: dict) -> list[float]:
    """Raw per-update gaps including real sub-ms values and zeros."""
    return run_gaps_ms(r)


def run_delivery_gaps(r: dict) -> list[float]:
    """Measured delivery gaps: only tiny parse/fusion gaps are grouped.

    Separate from the legacy 1-ms ``delivery_gaps`` display transform so a
    0.4 ms update remains a real update in reports.
    """
    return measured_delivery_gaps(run_gaps_ms(r))


def run_deliveries(r: dict) -> int:
    """How many measured deliveries the run's stream arrived in."""
    gaps = run_gaps_ms(r)
    n = r.get("n_chunks")
    if not n:
        return len(measured_delivery_gaps(gaps)) + 1 if gaps else 0
    return n - (len(gaps) - len(measured_delivery_gaps(gaps)))


def run_chunking(r: dict) -> str:
    """"per_token" | "batched" | "unknown" for one run.

    Re-derived from the recorded counts rather than trusting the stored
    `chunk_token_mismatch`, so a schema-1 file written under the old 10%
    tolerance — or a file written before bursts of messages were merged into
    deliveries — is judged by exactly the same rule as a fresh one. The stored
    flag is only a fallback for a record that has no usage counts at all.
    """
    _ct = r.get("completion_tokens")
    comp = (_ct if isinstance(_ct, int) and not isinstance(_ct, bool)
            and _ct > 0 else None)
    n = run_deliveries(r)
    if comp and n:
        return classify_chunking(comp, n)[0]
    if r.get("chunk_token_mismatch"):
        return "batched"
    return "unknown"


def run_is_batched(r: dict) -> bool:
    """Did several tokens arrive in one stream update (one delivery)?"""
    return run_chunking(r) == "batched"


def _valid_tokens(r: dict) -> int:
    """Validated token count for aggregates: positive-int completion_tokens,
    else the chunk count. Bool/string usage values are ignored, never
    counted as one token or crashed on."""
    ct = r.get("completion_tokens")
    if isinstance(ct, int) and not isinstance(ct, bool) and ct > 0:
        return ct
    n = r.get("n_chunks")
    return n if isinstance(n, int) and not isinstance(n, bool) and n > 0 else 0


def _collect(recs: list[dict]):
    ok = [r for r in recs if r.get("ok")]
    ttft = [r["ttft_ms"] for r in ok if r.get("ttft_ms")]
    dtps = [r["decode_tps"] for r in ok if r.get("decode_tps")]
    gaps = [x for r in ok for x in run_delivery_gaps(r)]
    comp = [_valid_tokens(r) for r in ok]
    chunks = [run_deliveries(r) for r in ok]
    batched = sum(1 for r in ok if run_is_batched(r))
    return ttft, dtps, gaps, comp, chunks, batched


# Client-side "window" definition (Stufe A).  The engine's verify window
# (tokens per speculative pass) is not visible over HTTP, so BetterBench
# never reports it.  A client window is one stream *delivery* (an update
# that arrived separately, see run_deliveries): ms/window is the mean
# decode wall per delivery interval, passes/s its reciprocal.  Both are
# client_http_stream measures and must be labelled as such, never as
# engine ms/window / passes/s.
WINDOW_BASIS = "client_stream_delivery"


def client_window_stats(recs: list[dict]) -> dict:
    """Aggregate ms/window + passes/s over eligible single-stream runs.

    Eligible: ok, positive ``decode_wall_ms`` and more than one delivery
    (a single delivery has no interval).  ``ms_per_window`` is
    ``sum(decode_wall_ms) / sum(deliveries - 1)`` over the same population;
    ``passes_per_s = 1000 / ms_per_window``.  Returns Nones (not guesses)
    when no run is eligible.
    """
    wall = 0.0
    intervals = 0
    tokens = 0
    n = 0
    for r in recs:
        if not r.get("ok") or not r.get("decode_wall_ms"):
            continue
        deliveries = run_deliveries(r)
        if deliveries <= 1:
            continue
        wall += float(r["decode_wall_ms"])
        intervals += deliveries - 1
        tokens += max(_valid_tokens(r) - 1, 0)
        n += 1
    if not n or not intervals or wall <= 0:
        return {"ms_per_window": None, "passes_per_s": None,
                "tokens_per_window": None, "ms_per_window_n": 0,
                "window_basis": WINDOW_BASIS}
    ms = wall / intervals
    return {"ms_per_window": ms, "passes_per_s": 1000.0 / ms,
            "tokens_per_window": tokens / intervals if intervals else None,
            "ms_per_window_n": n, "window_basis": WINDOW_BASIS}


def scaling_stats(rows: list[dict]) -> None:
    """Fill ``scaling_efficiency`` / ``per_request_retention`` in place.

    Base is the level-1 row (``aggregate_tps`` / ``decode_med``).  Without a
    positive level-1 baseline both stay None — no baseline, no scaling claim.
    Mutates and returns nothing so callers can share one implementation
    between the runner and the report.
    """
    base = next((r for r in rows if r.get("level") == 1), None)
    base_agg = base.get("aggregate_tps") if base else None
    base_med = base.get("decode_med") if base else None
    for r in rows:
        r["scaling_efficiency"] = (
            r["aggregate_tps"] / base_agg
            if base_agg and r.get("aggregate_tps") is not None else None)
        r["per_request_retention"] = (
            r["decode_med"] / base_med
            if base_med and r.get("decode_med") is not None else None)
    return None


def _fmt(x, unit=""):
    return f"{x:.1f}{unit}" if x is not None else "—"


def _fmt0(x, unit=""):
    return f"{x:.0f}{unit}" if x is not None else "—"


def _fmt2(x, unit=""):
    return f"{x:.2f}{unit}" if x is not None else "—"


def _category_row(cat: str, recs: list[dict]) -> dict:
    ttft, dtps, gaps, comp, chunks, batched = _collect(recs)
    ttft_d = summarize(ttft)
    dtps_d = summarize(dtps)
    gap_d = summarize(gaps)
    ok = [r for r in recs if r.get("ok")]
    n_ok = len(ok)
    tot_chunks = int(np.sum(chunks)) if chunks else 0
    # Token-weighted decode aggregate over the eligible runs, with the same
    # token definition as per-run decode_tps in client.py
    # (completion_tokens or n_chunks, minus the first token): median-of-rates
    # answers "typical run", this answers "decode tokens per decode second
    # across the category". Mirroring the client expression keeps a
    # zero-token usage record with chunks in both populations.
    def _eff_tokens(r):
        return _valid_tokens(r)
    # Same population and token definition as per-run decode_tps
    # ((tokens - 1) / decode_wall): eligible runs have a decode wall and more
    # than one token; the first token belongs to TTFT.
    _elig = [r for r in ok if r.get("decode_wall_ms") and _eff_tokens(r) > 1]
    w_tok = sum(_eff_tokens(r) - 1 for r in _elig)
    w_wall = sum(r["decode_wall_ms"] for r in _elig) / 1000.0
    tpot_d = summarize(tpot_samples(dtps))
    win = client_window_stats(recs)
    e2e_d = summarize([r.get("wall_ms") for r in ok
                       if r.get("wall_ms") is not None])
    ft2t_d = summarize([r.get("decode_wall_ms") for r in ok
                        if r.get("decode_wall_ms") is not None])
    row = {
        # Sample counts behind each tail, so the reader (and the gate) can see
        # what a percentile actually rests on.
        "ttft_n": ttft_d.n, "gap_n": gap_d.n,
        "ttft_p99_ok": enough_samples_for_percentile(ttft_d.n, 99),
        "ttft_p95_ok": enough_samples_for_percentile(ttft_d.n, 95),
        "tail_ok": enough_samples_for_percentile(gap_d.n, 99),
        "category": cat,
        "runs": n_ok,
        "total": len(recs),
        "error_rate": (1.0 - n_ok / len(recs)) if recs else None,
        "tokens": int(np.sum(comp)) if comp else 0,
        "ttft_p50": ttft_d.median, "ttft_p95": ttft_d.p95, "ttft_p99": ttft_d.p99,
        "e2e_p50_ms": e2e_d.median if e2e_d.n else None,
        "e2e_p95_ms": e2e_d.p95 if e2e_d.n else None,
        "ft2t_p50_ms": ft2t_d.median if ft2t_d.n else None,
        "ft2t_p95_ms": ft2t_d.p95 if ft2t_d.n else None,
        # TPOT is derived per run as 1000/decode_tps (first token in TTFT).
        "tpot_p50_ms": tpot_d.median if tpot_d.n else None,
        "tpot_p95_ms": tpot_d.p95 if tpot_d.n else None,
        "tpot_derived_from": "1000/decode_tps",
        # Client delivery-window measures (not the engine verify window).
        "ms_per_window": win["ms_per_window"],
        "passes_per_s": win["passes_per_s"],
        "tokens_per_window": win["tokens_per_window"],
        "ms_per_window_n": win["ms_per_window_n"],
        "window_basis": win["window_basis"],
        # Measured, always present: the wall-clock gap between stream updates.
        "update_p50": gap_d.median if gaps else None,
        "update_p99": gap_d.p99 if gaps else None,
        "tok_per_update": (float(np.sum(comp)) / tot_chunks) if tot_chunks else None,
        "batched_runs": batched,
        "batched": batched > 0,
        "decode_med": dtps_d.median, "decode_iqr": dtps_d.iqr, "decode_cv": dtps_d.cv,
        "decode_weighted": (w_tok / w_wall) if w_wall > 0 else None,
        "decode_weighted_n": len(_elig),
    }
    # Per-token ITL exists only when the server delivers one token per update.
    # When several tokens land in one update they arrived together, so there is
    # no "time between" them to report — and inventing one wrecks both tails.
    if batched or not gaps:
        row.update(itl_low1=None, itl_med=None, itl_high99=None)
    else:
        rate_d = summarize(itl_to_rate_samples(gaps), rate_like=True)
        row.update(itl_low1=rate_d.low_1pct, itl_med=rate_d.median,
                   itl_high99=rate_d.p99)
    return row


# A split is only reported over runs that actually produced one, and only when
# enough of them did. On a thinking model with a tight max_tokens most runs stop
# mid-thought, so "we don't know" is the common answer, not the edge case.
SPLIT_MIN_RUNS = 5
SPLIT_MIN_SHARE = 0.5


def reasoning_rows(results: dict) -> list[dict]:
    """Per-category thinking/answering split. Shared by both reports."""
    rows = []
    for cat, recs in results.get("single_stream", {}).items():
        ok = [r for r in recs if r.get("ok")]

        def _split(r):
            # Exact server split (usage reasoning_tokens) beats the
            # character-apportioned estimate; both feed the same share.
            if (isinstance(r.get("reasoning_tokens"), int)
                    and isinstance(r.get("answer_tokens"), int)
                    and r.get("reasoning_tokens_source")):
                return r["reasoning_tokens"], r["answer_tokens"]
            if (r.get("reasoning_source") in ("channel", "inline_marker")
                    and r.get("reasoning_tokens_est") is not None):
                return r["reasoning_tokens_est"], r.get("answer_tokens_est") or 0
            return None

        known = [r for r in ok if _split(r) is not None]
        exact_n = sum(1 for r in known
                      if isinstance(r.get("reasoning_tokens"), int)
                      and isinstance(r.get("answer_tokens"), int)
                      and r.get("reasoning_tokens_source"))
        # TTFA population is independent of the token split: any run that
        # produced an answer token has a TTFA, split-known or not.
        answered = [r for r in ok if r.get("ttfa_ms") is not None]
        never = sum(1 for r in ok if r.get("truncated_in_reasoning")
                    or (r.get("reasoning_source") == "unknown"
                        and r.get("ttfa_ms") is None)
                    or (_split(r) is not None and _split(r)[1] == 0))
        r_tok = sum(_split(r)[0] for r in known)
        tot_tok = r_tok + sum(_split(r)[1] for r in known)
        enough = len(known) >= SPLIT_MIN_RUNS and (
            len(known) / len(ok) >= SPLIT_MIN_SHARE if ok else False)
        rows.append({
            "category": cat,
            "runs": len(ok),
            "known": len(known),
            "exact_n": exact_n,
            "ttfa_n": len(answered),
            "answered": len(answered),
            "never_answered": never,
            "reasoning_share": (r_tok / tot_tok) if (enough and tot_tok) else None,
            "ttfa_p50": (summarize([r["ttfa_ms"] for r in answered]).median
                         if len(answered) >= SPLIT_MIN_RUNS else None),
        })
    return rows


def has_reasoning_evidence(rows: list[dict]) -> bool:
    return any(r["known"] for r in rows)


def truncation_summary(results: dict) -> tuple[int, int]:
    """(runs stopped at max_tokens, total ok runs) across the single-stream set."""
    ok = [r for recs in results.get("single_stream", {}).values() for r in recs
          if r.get("ok")]
    return sum(1 for r in ok if r.get("finish_reason") == "length"), len(ok)


def _gate(x, ok, fmt=None) -> str:
    """Render a percentile, daggered when it rests on too few samples."""
    fmt = fmt or _fmt
    txt = fmt(x)
    return txt if (ok or txt == "—") else txt + "†"


GATE_NOTE = (
    "† this percentile rests on fewer samples than `n · tail ≥ 5` requires — a "
    "p99 needs 500 observations, and 20 passes give 20. Read it as \"roughly the "
    "worst observed\", not as a percentile. The full list is under `sample_gate` "
    "in `results.json`.")


def sample_gate(results: dict) -> dict:
    """Which percentiles in this report are under-sampled, and by how much.

    `enough_samples_for_percentile` has existed since 0.1 and was imported by
    this module without ever being called, while three documents claimed
    under-sampled percentiles were flagged. This is the thing that makes the
    claim true, and it is persisted so the claim is checkable after the fact.
    """
    under = []

    def check(section, key, metric, n, pct=99):
        if not enough_samples_for_percentile(n, pct):
            tail = min(pct, 100 - pct) / 100.0
            under.append({"section": section, "key": key, "metric": metric,
                          "n": int(n), "need": int(np.ceil(5 / tail))})

    for r in single_rows(results):
        check("single_stream", r["category"], "ttft_p99", r["ttft_n"])
        check("single_stream", r["category"], "ttft_p95", r["ttft_n"], pct=95)
        check("single_stream", r["category"],
              "update_p99" if r["batched"] else "itl_high99", r["gap_n"])
    for c in concurrency_rows(results):
        check("concurrency", c["level"], "ttft_p99", c["ttft_n"])
        check("concurrency", c["level"], "ttft_p95", c["ttft_n"], pct=95)
    for d in prefill_rows(results):
        if not d["skipped"]:
            check("prefill", d["target_depth"], "pp_p99", d["pp_n"])
            check("prefill", d["target_depth"], "ttft_p95", d.get("ttft_n", 0),
                  pct=95)
            check("prefill", d["target_depth"], "pp_p95", d["pp_n"], pct=95)
    return {"rule": "n * min(pct, 100-pct) / 100 >= 5", "under_sampled": under}


def report_is_batched(rows: list[dict]) -> bool:
    """Does this report need the stream-update columns instead of ITL?"""
    return any(r.get("batched") for r in rows)


def single_rows(results: dict) -> list[dict]:
    """Per-category single-stream rows. Shared by the markdown and HTML reports."""
    return [_category_row(c, r) for c, r in results.get("single_stream", {}).items()]


def concurrency_rows(results: dict) -> list[dict]:
    """Per-level concurrency rows. Shared by the markdown and HTML reports.

    In multiturn mode the TTFT columns describe the replay turns only: the
    cold seed turn of each session is a different population (full prefill,
    and queued behind the other sessions' seeds), recorded separately as
    `seed_ttft_p50`. Pooling them made p99 a seed-queueing artifact. The
    seed list is empty only when every session failed its first turn, in
    which case there are no replay turns to prefer and the pool stands."""
    rows = []
    for s in results.get("concurrency", []):
        multiturn = "replay_ttft_ms" in s
        if multiturn:
            # Replay turns are the warm population; a seed-only row has no
            # warm TTFT and must not fall back to the pooled ttft_ms list.
            ttfts = s.get("replay_ttft_ms") or []
        else:
            ttfts = s.get("ttft_ms", [])
        td = summarize(ttfts)
        dd = summarize(s.get("decode_tps", []))
        tpot_d = summarize(tpot_samples(s.get("decode_tps", [])))
        sd = summarize(s.get("seed_ttft_ms", []))
        hd = summarize(s.get("replay_hit_pct", []))
        shd = summarize(s.get("cached_share") or [])
        e2e_d = summarize(s.get("wall_ms") or [])
        ft2t_d = summarize(s.get("decode_wall_ms") or [])
        reqs = s.get("requests") or 0
        rows.append({
            "level": s["level"], "ok": s["ok"], "requests": reqs,
            "error_rate": (1.0 - s["ok"] / reqs) if reqs else None,
            "cached_share_med": shd.median if shd.n else None,
            "aggregate_tps": s["aggregate_tps"],
            "end_to_end_tps": s.get("end_to_end_tps", s["aggregate_tps"]),
            "aggregate_decode_tps": s.get("aggregate_decode_tps"),
            "decode_wall_s": s.get("decode_wall_s"),
            "ttft_p50": td.median if td.n else None,
            "ttft_p95": td.p95 if td.n else None,
            "ttft_p99": td.p99 if td.n else None,
            "e2e_p50_ms": e2e_d.median if e2e_d.n else None,
            "e2e_p95_ms": e2e_d.p95 if e2e_d.n else None,
            "ft2t_p50_ms": ft2t_d.median if ft2t_d.n else None,
            "ft2t_p95_ms": ft2t_d.p95 if ft2t_d.n else None,
            "decode_med": dd.median if dd.n else None,
            "tpot_p50_ms": tpot_d.median if tpot_d.n else None,
            "tpot_p95_ms": tpot_d.p95 if tpot_d.n else None,
            "tpot_derived_from": "1000/decode_tps",
            # No per-request delivery series is stored for concurrency, so
            # client ms/window is not computable here — None, not a guess.
            "ms_per_window": None, "passes_per_s": None,
            "window_basis": WINDOW_BASIS,
            "ttft_n": td.n,
            "ttft_p99_ok": enough_samples_for_percentile(td.n, 99),
            "ttft_p95_ok": enough_samples_for_percentile(td.n, 95),
            "multiturn": multiturn, "sessions": s.get("sessions"),
            "seed_ttft_p50": sd.median if sd.n else None,
            "replay_hit_med": hd.median if hd.n else None,
        })
    scaling_stats(rows)
    return rows


def temperature_overrides(results: dict, cfg: dict) -> list[float]:
    """Distinct per-prompt temperatures recorded on single-stream runs that
    differ from the run-level sampling label (e.g. basalt-bench fixtures)."""
    temps = sorted({float(r["temperature"])
                    for recs in results.get("single_stream", {}).values()
                    for r in recs if r.get("temperature") is not None})
    run_temp = 0.0 if cfg.get("greedy") else cfg.get("temperature")
    if run_temp is not None:
        # The inherited run temperature is not an override.
        temps = [t for t in temps if t != float(run_temp)]
    return temps


def temperature_by_category(results: dict) -> dict[str, list[float]]:
    """Recorded per-prompt temperatures grouped by category: {cat: [temps]}.
    Comparing assignments per category catches reassignment (conv 0.6/struct
    0.0 vs conv 0.0/struct 0.6) that a set of distinct values would miss."""
    out: dict[str, list[float]] = {}
    for cat, recs in (results.get("single_stream") or {}).items():
        temps = sorted({float(r["temperature"]) for r in recs
                        if r.get("temperature") is not None})
        if temps:
            out[cat] = temps
    return out


def prefill_hot_note(cfg: dict) -> str:
    """One shared explanation for a hot (>=50% cached) prefill depth, so the
    markdown and HTML warnings cannot drift apart."""
    if prefill_cache_state(cfg) == "legacy":
        return ("Those legacy passes may have sent byte-identical prompts "
                "(no per-pass nonce was recorded).")
    return ("Each pass should already carry a fresh nonce (only "
            "`--prefill-cacheable` sends a cacheable prompt); a persistent "
            "KV tier (RAM/SSD) can still serve a warm prefix across passes.")


def prefill_cache_state(cfg: dict) -> str:
    """'warm' | 'cold' | 'legacy': how a prefill sweep was sent, based only on
    what the envelope proves. Envelopes predating the `prefill_cacheable`
    field followed `unique_nonce`; nonce=True already meant a fresh nonce
    per pass, so those runs are cold, not legacy."""
    if cfg.get("prefill_cacheable"):
        return "warm"
    if "prefill_cacheable" in cfg:
        return "cold"
    if cfg.get("unique_nonce") is True:
        return "cold"
    return "legacy"


CLAIM_TYPES = ("controlled_comparison", "native_exact", "api_timing",
               "strong_elicitation")


def claim_type(results: dict, provenance: dict | None = None) -> tuple[str, str]:
    """Honest additive claim label shared by HTML and Markdown.

    An explicit enum value is preserved. Otherwise only verified native-exact
    evidence upgrades the default; ordinary HTTP/API measurements remain
    ``api_timing``. No label is inferred from category, hardware or client data.
    """
    results = results if isinstance(results, dict) else {}
    run = results.get("run") if isinstance(results.get("run"), dict) else {}
    for source in (results, run, provenance or {}):
        value = source.get("claim_type") if isinstance(source, dict) else None
        if value in CLAIM_TYPES:
            return str(value), "explicit claim_type field"
    cap = run.get("capability_decision") if isinstance(
        run.get("capability_decision"), dict) else {}
    evidence = cap.get("evidence_kind")
    if (cap.get("verified") is True and cap.get("state") == "verified"
            and evidence == "native_exact"):
        return "native_exact", "verified native_exact capability evidence"
    return "api_timing", "default for client/API HTTP measurements"


def budget_limits_line(results: dict) -> tuple[str, str | None]:
    """One compact budget/limit line from declared run data only."""
    results = results if isinstance(results, dict) else {}
    run = results.get("run") if isinstance(results.get("run"), dict) else {}
    cfg = results.get("config") if isinstance(results.get("config"), dict) else {}
    candidates = (run, cfg, results)
    keys = ("max_total_turns", "max_total_tokens", "time_budget_s",
            "output_tokens", "max_model_len", "cx", "turns_per_block",
            "block_increment_tokens", "hard_limit_tokens",
            "requested_trigger_tokens")
    bits: list[str] = []
    missing: list[str] = []
    for key in keys:
        value = None
        for source in candidates:
            if isinstance(source.get(key), (int, float)) and not isinstance(
                    source.get(key), bool):
                value = source[key]
                break
        if value is not None:
            bits.append(f"{key}={value:g}" if isinstance(value, float)
                        else f"{key}={value}")
        else:
            missing.append(key)
    if not bits:
        return "not supplied", "no declared budget field in run/config/results"
    reason = ("missing declared budgets: " + ", ".join(missing)
              if missing else None)
    return " · ".join(bits), reason


def prefill_rows(results: dict) -> list[dict]:
    """Per-depth prefill rows. Shared by the markdown and HTML reports."""
    rows = []
    for d in results.get("prefill", []):
        if d.get("skipped"):
            rows.append({"target_depth": d["target_depth"], "skipped": True})
            continue
        pt = summarize(d.get("prompt_tokens", []))
        td = summarize(d.get("ttft_ms", []))
        pp = summarize(d.get("pp_tps", []), rate_like=True)
        # Only the runner's per-run share is trustworthy. Equal length of two
        # independently filtered lists does not prove per-run alignment (a
        # single missing prompt or cached value shifts every pair), so legacy
        # files without `cached_share` leave the share unknown.
        shares = d.get("cached_share") or []
        sh = summarize(shares)
        rows.append({
            "target_depth": d["target_depth"], "skipped": False,
            "prompt_tokens_med": pt.median, "ttft_p50": td.median,
            "ttft_p95": td.p95, "ttft_n": td.n,
            "ttft_p95_ok": enough_samples_for_percentile(td.n, 95),
            "pp_low1": pp.low_1pct, "pp_med": pp.median, "pp_p95": pp.p95,
            "pp_p99": pp.p99,
            "pp_n": pp.n,
            "cached_share_med": sh.median if sh.n else None,
            "cacheable": d.get("cacheable"),   # None = legacy result (field absent)
            "pp_tail_ok": enough_samples_for_percentile(pp.n, 99),
        })
    return rows


def cache_rows(results: dict) -> list[dict]:
    """Per-turn rows of the multi-turn prefix-cache sweep, pooled across
    sessions. Turn 1 is the cold seed; every later turn replays the history,
    so its `hit_med` is the server's reuse and `noncached_med` — (prompt −
    cached) ÷ TTFT — the prefill it actually did. `reported` is False when no
    turn carried `cached_tokens`: the server does not say, and the honest
    answer is None across the board, not a column of zeroes."""
    sec = results.get("cache") or {}
    by_turn: dict[int, list[dict]] = {}
    for s in sec.get("sessions", []):
        for t in s.get("turns", []):
            by_turn.setdefault(t["turn"], []).append(t)
    rows = []
    for turn in sorted(by_turn):
        ts = by_turn[turn]
        pt = summarize([t["prompt_tokens"] for t in ts if t.get("prompt_tokens")])
        ct = summarize([t["cached_tokens"] for t in ts
                        if t.get("cached_tokens") is not None])
        hit = summarize([t["hit_pct"] for t in ts if t.get("hit_pct") is not None])
        tt = summarize([t["ttft_ms"] for t in ts if t.get("ttft_ms")])
        nc = summarize([t["noncached_tps"] for t in ts
                        if t.get("noncached_tps") is not None],
                       rate_like=True)
        ttfts = [t["ttft_ms"] for t in ts if t.get("ttft_ms")]
        rows.append({
            "turn": turn + 1, "n": len(ts),
            "prompt_med": pt.median, "cached_med": ct.median if ct.n else None,
            "hit_med": hit.median if hit.n else None, "reported": ct.n > 0,
            "ttft_p50": tt.median,
            "ttft_lo": min(ttfts) if ttfts else None,
            "ttft_hi": max(ttfts) if ttfts else None,
            "noncached_med": nc.median if nc.n else None,
        })
    return rows


def combined_score(results: dict, rows: list[dict] | None = None) -> dict | None:
    """Weighted combined single-stream score, or None if there are no rows."""
    rows = single_rows(results) if rows is None else rows
    return _combined(rows, results.get("config", {}).get("weights", {}))


PHASE_SECTIONS = (("single_stream", "decode"), ("prefill", "prefill"),
                  ("concurrency", "concurrency"))
DEFAULT_PHASES = tuple(label for _, label in PHASE_SECTIONS)


def phases_present(results: dict) -> list[str]:
    """Which measured phases this result actually carries.

    Read off the sections themselves, not the config, so a file written before
    phase selection existed reports what is in it. `cache` rides along when
    present but is not in `PHASE_SECTIONS`: it is opt-in, so its absence is
    the ordinary complete run, not a partial one worth a caveat chip.
    """
    out = [label for key, label in PHASE_SECTIONS if results.get(key)]
    if results.get("cache"):
        out.append("cache")
    return out


def cache_hits(results: dict) -> int:
    """Requests the server says it served partly from its own prefix cache.

    A nonzero count on a run that claims a cold cache means the numbers are cache
    lookups, not prompt processing — the one thing that silently fakes a benchmark
    on a lane with a persistent prefix-cache tier. Zero, or the server not
    reporting it at all, is the honest result.

    Two exclusions, both by-design-warm: the multi-turn `cache` section is a
    prefix-cache probe (warning about its hits would warn about its own
    purpose), and so are the concurrency rows in multiturn mode, which replay
    conversation history on every turn."""
    n = sum(1 for recs in results.get("single_stream", {}).values()
            for r in recs if r.get("cached_tokens"))
    keys = ["prefill"] if results.get("config", {}).get("concurrency_multiturn") \
        else ["concurrency", "prefill"]
    for key in keys:
        n += sum(1 for row in results.get(key, [])
                 for c in row.get("cached_tokens", []) if c)
    return n


def cache_hits_by_phase(results: dict) -> dict[str, int]:
    """Prefix-cache hit counts split by phase, so a deliberately warm
    prefill sweep cannot mask unexpected hits in the decode corpus."""
    out: dict[str, int] = {}
    for r in (results.get("single_stream") or {}).values():
        out["single_stream"] = out.get("single_stream", 0) + sum(
            1 for x in r if x.get("cached_tokens"))
    out["prefill"] = sum(1 for d in results.get("prefill", [])
                         for c in d.get("cached_tokens", []) if c)
    # Multiturn replay hits are the designed measurement, not an unexpected
    # cold-cache violation; seed-turn hits still count as unexpected.
    conc = 0
    for row in results.get("concurrency", []):
        if "replay_ttft_ms" in row:
            conc += sum(1 for c in row.get("seed_cached_tokens", []) if c)
        else:
            conc += sum(1 for c in row.get("cached_tokens", []) if c)
    out["concurrency"] = conc
    return out


def build_measurement(results: dict) -> dict:
    """The mandatory measurement block: what was timed, where
    token counts came from, and what that makes the numbers comparable to.
    Written into results.json by the CLI; renderers read it, never recompute."""
    counts: dict[str, int] = {}
    for recs in results.get("single_stream", {}).values():
        for r in recs:
            if r.get("ok"):
                ts = r.get("token_source") or "unknown"
                counts[ts] = counts.get(ts, 0) + 1
    # Prefill-only and concurrency-only runs have no single_stream runs; their
    # per-call token sources are recorded alongside each sweep row so the
    # measurement block still says where the token counts came from.
    for key in ("prefill", "concurrency"):
        for row in results.get(key, []):
            if row.get("skipped"):
                continue
            ts_list = row.get("token_sources")
            if ts_list:
                for ts in ts_list:
                    counts[ts] = counts.get(ts, 0) + 1
            else:
                # A measured legacy row without provenance is unknown, never
                # silently absorbed into a known headline. Count runs, not
                # rows: a legacy row with 48 successful requests is 48 unknown
                # runs, and a row with zero successful runs adds nothing.
                if key == "prefill":
                    runs = len(row.get("prompt_tokens") or [])
                else:
                    runs = int(row.get("ok") or 0)
                if runs:
                    counts["unknown"] = counts.get("unknown", 0) + runs
    # Cache phase (multiturn): per-turn token sources when recorded; legacy
    # turns without the field are unknown, never silently dropped.
    cache = results.get("cache")
    if isinstance(cache, dict):
        for sess in cache.get("sessions", []) or []:
            # Every recorded turn is a measured call (cache_sweep only appends
            # successful turns); a legacy turn without token_source — even one
            # whose prompt_tokens the server never reported — is unknown.
            for turn in sess.get("turns", []) or []:
                ts = turn.get("token_source") or "unknown"
                counts[ts] = counts.get(ts, 0) + 1
    # Paired A/B envelopes: per-call sources when recorded; legacy files only
    # know the pair count (two calls per pair), counted as unknown calls.
    if "pairs" in results:
        ts_ab = results.get("token_sources")
        if ts_ab:
            seq = ts_ab.values() if isinstance(ts_ab, dict) else [ts_ab]
            for lst in seq:
                for ts in lst:
                    counts[ts] = counts.get(ts, 0) + 1
        elif int(results.get("pairs") or 0):
            counts["unknown"] = counts.get("unknown", 0) + 2 * int(results["pairs"])
    known_sources = {"server_usage", "server_tokenize", "local_fallback", "mixed"}
    if not counts:
        tokenization = "unknown"
    elif set(counts) == {"server_usage"}:
        tokenization = "server_usage"
    elif set(counts) == {"server_tokenize"}:
        tokenization = "server_tokenize"
    elif set(counts) == {"local_fallback"}:
        tokenization = "local_fallback"
    elif set(counts) <= known_sources:
        tokenization = "mixed"
    elif "unknown" in counts:
        # Any unrecorded token source makes the headline unknown; "mixed"
        # would overstate how well the rates are provenance-tracked.
        tokenization = "unknown"
    else:
        tokenization = "mixed"
    return {
        "schema_version": MEASUREMENT_SCHEMA_VERSION,
        "timing": "client_http_stream",
        "tokenization": tokenization,
        "token_source_runs": counts,
        "comparability_caveat": (
            "Timings are client-side wall clock around the HTTP stream (network "
            "and client parsing included); token counts come from server usage, "
            "an optional server count_tokens or /tokenize probe, or chunk "
            "counting. Rates are "
            "not comparable across runs with different token_source mixes, "
            "chunking modes, or prefix-cache states."),
    }


def effective_env(results: dict, provenance: dict | None = None) -> dict:
    """Header/model metadata from env, run/trajectory fields or provenance.

    Smart-run/trajectory documents historically carried their model/endpoint
    in the provenance sidecar and run block instead of ``env``; the report
    view uses the same effective value without mutating the stored document.
    """
    env = dict(results.get("env") or {}) if isinstance(results, dict) else {}
    run = results.get("run") if isinstance(results, dict) and isinstance(
        results.get("run"), dict) else {}
    prov = provenance if isinstance(provenance, dict) else {}

    def pick(key, *candidates):
        if env.get(key) not in (None, ""):
            return env[key]
        for value in candidates:
            if value not in (None, ""):
                env[key] = value
                return value
        return env.get(key)

    pick("model", run.get("model"), prov.get("model"))
    pick("endpoint", run.get("endpoint"), prov.get("endpoint"))
    pick("corpus_hash", run.get("corpus_hash"), prov.get("corpus_hash"))
    pick("revision", run.get("git_commit"), prov.get("git_commit"))
    pick("timestamp", run.get("started_at"), prov.get("created_at"))
    return env


def provenance_warnings(results: dict, provenance: dict | None = None) -> list[str]:
    """Missing provenance, said out loud instead of left as silent nulls."""
    fp = effective_env(results, provenance)
    out = []
    if not fp.get("revision"):
        out.append("run revision unknown (not a git checkout, or git "
                   "unavailable) — results cannot be tied to a code state")
    ch = fp.get("corpus_hash") or ""
    if len(ch) != 64:
        out.append(f"corpus hash is not a full SHA-256 ({ch or 'missing'}) — "
                   "corpus identity cannot be verified")
    return out


def _render_native_markdown(results: dict,
                            provenance: dict | None = None) -> str:
    L = []
    fp = effective_env(results, provenance)
    cfg = results.get("config", {})
    phases = phases_present(results)
    L.append(f"# BetterBench report\n")
    L.append(f"- **endpoint**: `{fp.get('endpoint','?')}`  ·  **model**: "
             f"`{fp.get('model','?')}`  ·  **host**: {fp.get('host','?')}")
    bits = [f"- **corpus**: v{results.get('corpus_version','?')}",
            f"**sampling**: {'greedy' if cfg.get('greedy') else 'temp '+str(cfg.get('temperature'))}"]
    overrides = temperature_overrides(results, cfg)
    if overrides:
        bits.append("**per-prompt temperature overrides**: " +
                    ", ".join(str(t) for t in overrides))
    if cfg.get("reasoning_effort") is not None:
        bits.append(f"**requested reasoning effort**: {cfg['reasoning_effort']}")
    # passes/cat describes the single-stream phase; on a prefill- or
    # concurrency-only run it would be a number nothing was measured with.
    if results.get("single_stream"):
        bits.append(f"**passes/cat**: {cfg.get('runs_per_category')}")
    if "unique_nonce" not in cfg:
        bits.append("**corpus prefix-cache**: unproven (legacy envelope, no field)")
    else:
        bits.append(f"corpus prefix-cache: {'cold (nonce)' if cfg.get('unique_nonce') else 'warm'}")
    if results.get("prefill"):
        # Only claim a prefill state when a prefill section was measured.
        state = prefill_cache_state(cfg)
        if state == "warm":
            # Deliberately warm: never call this cold. The cache-hit warning
            # below still applies, and the prefill table caption says warm too.
            bits.append("**prefill**: warm (deliberately cacheable — prefix-cache "
                        "reuse is the measurement target)")
        elif state == "legacy":
            # Warmth is not provable and "cold" would be a false claim.
            bits.append("**prefill**: legacy run (warmth not provable; with "
                        "unique_nonce=false or absent the corpus nonce also applied "
                        "to prefill — prefix-cache hits possible)")
        else:
            bits.append("**prefill**: intended cold (fresh nonce per pass, independent of the corpus nonce; hit share reported per depth)")
    hits = cache_hits_by_phase(results)
    total_hits = sum(hits.values())
    warm_expected = hits.get("prefill", 0) if (
        prefill_cache_state(cfg) == "warm" and results.get("prefill")) else 0
    unexpected = total_hits - warm_expected
    if warm_expected:
        bits.append(f"{warm_expected} prefill requests served from the prefix "
                    f"cache (expected with --prefill-cacheable)")
    if unexpected:
        bits.append(f"**⚠️ {unexpected} requests served from the server's "
                    f"prefix cache — these numbers are not cold**")
    if tuple(phases) != DEFAULT_PHASES:
        bits.append(f"**phases**: {', '.join(phases) or 'none'}")
    L.append("  ·  ".join(bits))
    notes = fp.get("notes") or {}
    if notes:
        L.append("- **notes**: " + "  ·  ".join(f"`{k}={v}`" for k, v in notes.items()))
    for line in comment_header_lines(results):
        L.append(line)
    L.append(f"- **hardware**: {fp.get('hardware_source', 'unlabelled')} "
             "(client machine; server hardware only via --note)")
    m = results.get("measurement")
    if m:
        tsr = m.get("token_source_runs") or {}
        ts_txt = (", ".join(f"{k}={v}" for k, v in sorted(tsr.items()))
                  if tsr else "not recorded per run")
        L.append(f"- **measurement**: `{m.get('timing', '?')}` · tokenization: "
                 f"{m.get('tokenization', '?')} · token_source runs: {ts_txt}")
        if m.get("comparability_caveat"):
            L.append(f"  - caveat: {m['comparability_caveat']}")
    for w in provenance_warnings(results, provenance):
        L.append(f"- **⚠️ provenance**: {w}")
    L.append("")

    single = results.get("single_stream", {})
    if single:
        rows = single_rows(results)
        batched = report_is_batched(rows)
        L.append("## Single-stream (batch = 1)\n")
        if batched:
            L.append("This server delivers several tokens per stream update "
                     "(speculative decoding, or several messages flushed together), "
                     "so there is no per-token latency to report — the tokens in an "
                     "update arrive together. **update "
                     "p50/p99** is the measured wall-clock gap between updates "
                     "(p99 is the stutter); **tok/update** is how many tokens land "
                     "per update. TTFT in ms; decode (med) = median per-run tok/s; "
                     "**decode (wght)** = token-weighted decode, "
                     "Σ(tokens−1)/Σ(decode wall) over runs with a decode wall and "
                     ">1 token (same definition as per-run decode).\n")
            L.append("| category | passes | TTFT p50 | TTFT p95 | TTFT p99 | TPOT p50 (ms) | TPOT p95 (ms) | ms/window (client) | passes/s (client) | update p50 (ms) | update p99 (ms) | tok/update | decode t/s (med) | decode t/s (wght) | err % | ±IQR | CV | E2E p50 (ms) | E2E p95 (ms) | FT2T p50 (ms) | FT2T p95 (ms) |")
            L.append("|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|")
            for r in rows:
                L.append(f"| {r['category']} | {r['runs']} | {_fmt(r['ttft_p50'])} | "
                         f"{_gate(r.get('ttft_p95'), r.get('ttft_p95_ok', True))} | "
                         f"{_gate(r['ttft_p99'], r['ttft_p99_ok'])} | "
                         f"{_fmt(r.get('tpot_p50_ms'))} | {_fmt(r.get('tpot_p95_ms'))} | "
                         f"{_fmt(r.get('ms_per_window'))} | {_fmt(r.get('passes_per_s'))} | "
                         f"{_fmt(r['update_p50'])} | {_gate(r['update_p99'], r['tail_ok'])} | "
                         f"{_fmt2(r['tok_per_update'])} | {_fmt(r['decode_med'])} | "
                         f"{_fmt(r['decode_weighted'])} | "
                         f"{(r['error_rate']*100 if r.get('error_rate') is not None else '—')} | "
                         f"{_fmt(r['decode_iqr'])} | {r['decode_cv']*100:.1f}% | "
                         f"{_fmt(r.get('e2e_p50_ms'))} | {_fmt(r.get('e2e_p95_ms'))} | "
                         f"{_fmt(r.get('ft2t_p50_ms'))} | {_fmt(r.get('ft2t_p95_ms'))} |")
        else:
            L.append("ITL columns are tokens/sec: **1% low** = slowest tokens (stutter), "
                     "**median**, **99% high** = fastest. This server delivers one token "
                     "per update, so the update gap *is* the inter-token latency. "
                     "TTFT in ms; decode (med) = median per-run tok/s; "
                     "**decode (wght)** = token-weighted decode, "
                     "Σ(tokens−1)/Σ(decode wall) over runs with a decode wall and "
                     ">1 token (same definition as per-run decode).\n")
            L.append("| category | passes | TTFT p50 | TTFT p95 | TTFT p99 | TPOT p50 (ms) | TPOT p95 (ms) | ms/window (client) | passes/s (client) | ITL 1% low | ITL median | ITL 99% high | decode t/s (med) | decode t/s (wght) | err % | ±IQR | CV | E2E p50 (ms) | E2E p95 (ms) | FT2T p50 (ms) | FT2T p95 (ms) |")
            L.append("|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|")
            for r in rows:
                L.append(f"| {r['category']} | {r['runs']} | {_fmt(r['ttft_p50'])} | "
                         f"{_gate(r.get('ttft_p95'), r.get('ttft_p95_ok', True))} | "
                         f"{_gate(r['ttft_p99'], r['ttft_p99_ok'])} | "
                         f"{_fmt(r.get('tpot_p50_ms'))} | {_fmt(r.get('tpot_p95_ms'))} | "
                         f"{_fmt(r.get('ms_per_window'))} | {_fmt(r.get('passes_per_s'))} | "
                         f"{_gate(r['itl_low1'], r['tail_ok'])} | {_fmt(r['itl_med'])} | "
                         f"{_gate(r['itl_high99'], r['tail_ok'])} | {_fmt(r['decode_med'])} | "
                         f"{_fmt(r['decode_weighted'])} | "
                         f"{(r['error_rate']*100 if r.get('error_rate') is not None else '—')} | "
                         f"{_fmt(r['decode_iqr'])} | {r['decode_cv']*100:.1f}% | "
                         f"{_fmt(r.get('e2e_p50_ms'))} | {_fmt(r.get('e2e_p95_ms'))} | "
                         f"{_fmt(r.get('ft2t_p50_ms'))} | {_fmt(r.get('ft2t_p95_ms'))} |")
        # combined weighted
        weights = cfg.get("weights", {})
        comb = _combined(rows, weights)
        if comb:
            lead = (f"update p99 ≈ **{_fmt(comb['update_p99'])} ms**" if batched
                    else f"ITL 1%-low ≈ **{_fmt(comb['itl_low1'])} t/s**")
            L.append(f"\n**Combined (weighted {', '.join(f'{k}:{v}' for k,v in weights.items() if k in single)})** "
                     f"— decode t/s (weighted) ≈ **{_fmt(comb['decode'])}**, {lead}, "
                     f"TTFT p50 ≈ **{_fmt0(comb['ttft_p50'])} ms**")
        n_batched = sum(r["batched_runs"] for r in rows)
        n_runs = sum(r["runs"] for r in rows)
        if n_batched:
            L.append(f"\n*{n_batched} of {n_runs} runs delivered several tokens per "
                     f"update (`chunk_token_mismatch`). Per-token ITL is not reported "
                     f"for them — see METHODOLOGY.md §chunk-token.*")
        L.append("*TPOT is derived per run as 1000/decode_tps. **ms/window (client)** "
                 "= Σ decode wall / Σ (deliveries−1) and **passes/s (client)** = "
                 "1000/ms-per-window over stream deliveries — a client "
                 "`client_http_stream` measure, **not** the engine verify window; "
                 "engine ms/window and server GPU/power are not delivered by this "
                 "client.*")
        L.append("")

    rrows = reasoning_rows(results)
    if has_reasoning_evidence(rrows):
        L.append("## Reasoning / answer split\n")
        L.append("A per-token rate cannot see how much of a run was spent "
                 "thinking. Two configs with identical decode t/s can take very "
                 "different times to reach an answer. **TTFA** is time to the "
                 "first *answer* token — the wait a reader actually feels.\n")
        L.append("| category | runs w/ split | reasoning share (est) | TTFA p50 (ms) | never reached answer |")
        L.append("|---|--:|--:|--:|--:|")
        for r in rrows:
            share = (f"{r['reasoning_share']*100:.0f}%"
                     if r["reasoning_share"] is not None else "—")
            L.append(f"| {r['category']} | {r['known']}/{r['runs']} | {share} | "
                     f"{_fmt(r['ttfa_p50'])} | {r['never_answered']}/{r['runs']} |")
        _exact = sum(r.get("exact_n", 0) for r in rrows)
        _known = sum(r["known"] for r in rrows)
        if _exact and _exact >= _known:
            _split_src = "Split from server-reported reasoning token counts (exact)."
        elif _exact:
            _split_src = ("Split mixes exact server counts with character-apportioned "
                          "estimates on runs without them.")
        else:
            _split_src = ("Token counts are apportioned by character count, so the "
                          "share is an estimate — punctuation-dense answers (json, "
                          "code) are under-counted.")
        L.append(f"\n*A `—` means too few runs reached an answer to say "
                 f"(fewer than {SPLIT_MIN_RUNS}, or under half the passes). Runs "
                 f"cut off before any answer began are counted, not folded in: "
                 f"crediting their output as an answer would flatter the result. "
                 f"{_split_src}*")
        L.append("")

    trunc, tot = truncation_summary(results)
    if tot and trunc:
        L.append(f"*Stopped at `max_tokens`: **{trunc}/{tot}** runs "
                 f"({trunc/tot*100:.0f}%). On a thinking model a truncated run "
                 f"measures the thinking phase, not a complete answer.*\n")

    sweep = results.get("concurrency", [])
    if sweep:
        crows = concurrency_rows(results)
        mt_mode = any(c["multiturn"] for c in crows)
        L.append("## Concurrency sweep\n")
        if mt_mode:
            L.append("*Multiturn mode: `req` counts the turns of `level` "
                     "simultaneous multi-turn conversations (one session per "
                     "level slot), replaying history every turn. TTFT columns "
                     "are the replay turns only; each session's cold seed "
                     "turn is reported separately — pooling them made p99 a "
                     "seed-queueing number.*\n")
            L.append("| level | ok/req | err % | end-to-end t/s | decode t/s (wght) | scaling eff. (vs C1) | per-req retention (vs C1) | cache hit (med) | replay TTFT p50 | replay TTFT p95 | replay TTFT p99 | TPOT p50 (ms) | TPOT p95 (ms) | seed TTFT p50 | replay hit (med) | per-req decode t/s (med) | E2E p50 (ms) | E2E p95 (ms) | FT2T p50 (ms) | FT2T p95 (ms) |")
            L.append("|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|")
            for c in crows:
                hit = f"{c['replay_hit_med'] * 100:.0f}%" \
                    if c["replay_hit_med"] is not None else "—"
                share = (f"{c['cached_share_med']*100:.0f}%"
                         if c.get("cached_share_med") is not None else "—")
                L.append(f"| {c['level']} | {c['ok']}/{c['requests']} | "
                         f"{(c['error_rate']*100 if c.get('error_rate') is not None else '—')} | "
                         f"{c['end_to_end_tps']:.1f} | {_fmt(c['aggregate_decode_tps'])} | "
                         f"{_fmt(c.get('scaling_efficiency'))} | {_fmt(c.get('per_request_retention'))} | "
                         f"{share} | "
                         f"{_fmt(c['ttft_p50'])} | "
                         f"{_gate(c.get('ttft_p95'), c.get('ttft_p95_ok', True))} | "
                         f"{_gate(c['ttft_p99'], c['ttft_p99_ok'])} | "
                         f"{_fmt(c.get('tpot_p50_ms'))} | {_fmt(c.get('tpot_p95_ms'))} | "
                         f"{_fmt(c['seed_ttft_p50'])} | {hit} | {_fmt(c['decode_med'])} | "
                         f"{_fmt(c.get('e2e_p50_ms'))} | {_fmt(c.get('e2e_p95_ms'))} | "
                         f"{_fmt(c.get('ft2t_p50_ms'))} | {_fmt(c.get('ft2t_p95_ms'))} |")
        else:
            L.append("| level | ok/req | err % | end-to-end t/s | decode t/s (wght) | scaling eff. (vs C1) | per-req retention (vs C1) | cache hit (med) | TTFT p50 | TTFT p95 | TTFT p99 | TPOT p50 (ms) | TPOT p95 (ms) | per-req decode t/s (med) | E2E p50 (ms) | E2E p95 (ms) | FT2T p50 (ms) | FT2T p95 (ms) |")
            L.append("|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|")
            for c in crows:
                share = (f"{c['cached_share_med']*100:.0f}%"
                         if c.get("cached_share_med") is not None else "—")
                L.append(f"| {c['level']} | {c['ok']}/{c['requests']} | "
                         f"{(c['error_rate']*100 if c.get('error_rate') is not None else '—')} | "
                         f"{c['end_to_end_tps']:.1f} | {_fmt(c['aggregate_decode_tps'])} | "
                         f"{_fmt(c.get('scaling_efficiency'))} | {_fmt(c.get('per_request_retention'))} | "
                         f"{share} | "
                         f"{_fmt(c['ttft_p50'])} | "
                         f"{_gate(c.get('ttft_p95'), c.get('ttft_p95_ok', True))} | "
                         f"{_gate(c['ttft_p99'], c['ttft_p99_ok'])} | "
                         f"{_fmt(c.get('tpot_p50_ms'))} | {_fmt(c.get('tpot_p95_ms'))} | "
                         f"{_fmt(c['decode_med'])} | "
                         f"{_fmt(c.get('e2e_p50_ms'))} | {_fmt(c.get('e2e_p95_ms'))} | "
                         f"{_fmt(c.get('ft2t_p50_ms'))} | {_fmt(c.get('ft2t_p95_ms'))} |")
        L.append("*decode t/s (wght)* = token-weighted decode, "
                 "Σ(tokens−1)/Σ(decode wall) over eligible runs (same definition "
                 "as single-stream decode (wght)); *end-to-end t/s* divides all "
                 "completed tokens by the level's wall time. *scaling eff.* = "
                 "aggregate_tps / aggregate_tps(C1), *per-req retention* = "
                 "decode_med / decode_med(C1) (both vs C1; client ms/window is "
                 "not stored per concurrency request, so it stays missing here). "
                 "TPOT is derived as 1000/decode_tps per request.\n")

    prefill = results.get("prefill", [])
    if prefill:
        L.append("## Prompt processing (prefill) sweep\n")
        L.append("Prefill throughput = prompt tokens ÷ TTFT, at increasing input depth "
                 "(tiny decode). PP t/s columns: 1% low / median / 99% high. "
                 "`prefix-cache hit` is the share of prompt tokens the server served "
                 "from its prefix cache — a high share means the row times cache "
                 "lookups, not prompt processing.\n")
        L.append("| target depth | prompt tokens (med) | TTFT p50 (ms) | TTFT p95 (ms) | PP t/s 1% low | PP t/s median | PP t/s p95 | PP t/s 99% high | prefix-cache hit (med) |")
        L.append("|--:|--:|--:|--:|--:|--:|--:|--:|--:|")
        hot: list[tuple[int, float]] = []
        for d in prefill_rows(results):
            if d["skipped"]:
                L.append(f"| {d['target_depth']} | — | — | — | — | _skipped_ | — | — | — |")
                continue
            pt_med = f"{d['prompt_tokens_med']:.0f}" if d["prompt_tokens_med"] is not None else "—"
            share = d["cached_share_med"]
            share_txt = "—" if share is None else f"{share * 100:.0f}%"
            if share is not None and share >= 0.5 and d["cacheable"] is not True:
                hot.append((d["target_depth"], share))
            L.append(f"| {d['target_depth']} | {pt_med} | {_fmt(d['ttft_p50'])} | "
                     f"{_gate(d.get('ttft_p95'), d.get('ttft_p95_ok', True))} | "
                     f"{_gate(d['pp_low1'], d['pp_tail_ok'])} | {_fmt(d['pp_med'])} | "
                     f"{_gate(d.get('pp_p95'), d.get('pp_tail_ok', True))} | "
                     f"{_gate(d['pp_p99'], d['pp_tail_ok'])} | {share_txt} |")
        if hot:
            depths = ", ".join(f"~{d}" for d, _ in hot)
            nonce_txt = prefill_hot_note(cfg)
            L.append(f"\n*⚠️ At {depths} tokens the server reported ≥50% of prompt "
                     f"tokens as prefix-cache hits: those rows measure cache reuse, "
                     f"not prompt processing. {nonce_txt}*")
        skipped = [str(d["target_depth"]) for d in prefill if d.get("skipped")]
        if skipped:
            ctx = results.get("env", {}).get("max_model_len")
            ctx_txt = f" (model context {ctx} tokens)" if ctx else ""
            L.append(f"\n*Skipped {', '.join(skipped)} — input depth exceeds the model's "
                     f"context window{ctx_txt}; raise it or pass `--max-model-len` to bench "
                     f"deeper.*")
        L.append("")

    cache = results.get("cache") or {}
    if cache:
        mt = cache_rows(results)
        L.append("## Multi-turn prefix cache\n")
        if cache.get("skipped") and not mt:
            L.append(f"*Skipped — {cache['skipped']}.*\n")
        else:
            n_sess = len(cache.get("sessions") or [])
            L.append(f"{n_sess} conversations of up to {cache.get('turns')} turns, each "
                     f"on ~{cache.get('seed_tokens')} tokens of fresh context. Every "
                     "turn replays the full history — including the server's own "
                     "replies — so from turn 2 on the request is a prefix-cache "
                     "probe. **hit** is the share of prompt tokens the server "
                     "reused; **noncached PP t/s** is (prompt − cached) ÷ TTFT "
                     "(on warm turns with small uncached deltas, fixed per-turn "
                     "overhead dominates TTFT).\n")
            reported = any(r["reported"] for r in mt)
            if mt:
                L.append("| turn | sessions | prompt tok (med) | cached tok (med) | hit | TTFT p50 (ms) | noncached PP t/s |")
                L.append("|--:|--:|--:|--:|--:|--:|--:|")
                for r in mt:
                    cached = _fmt0(r["cached_med"]) if reported else "—"
                    hit = f"{r['hit_med'] * 100:.0f}%" if reported and r["hit_med"] is not None else "—"
                    L.append(f"| {r['turn']} | {r['n']} | {_fmt0(r['prompt_med'])} | {cached} | "
                             f"{hit} | {_fmt(r['ttft_p50'])} | {_fmt(r['noncached_med'])} |")
            if cache.get("skipped"):
                L.append(f"\n*Skipped — {cache['skipped']}.*")
            if not reported and mt:
                L.append("\n*This server does not report `cached_tokens`, so reuse "
                         "cannot be attributed per turn — read the TTFT column instead: "
                         "turns that keep replaying a cached prefix stop growing much "
                         "slower than the cold turn-1 rate predicts.*")
            stopped = [s for s in cache.get("sessions", []) if s.get("stopped")]
            if stopped:
                L.append(f"\n*{len(stopped)} of {len(cache.get('sessions', []))} "
                         f"conversations ended early — first stop: "
                         f"{stopped[0]['stopped']}.*")
            L.append("")

    L.append("---")
    if sample_gate(results)["under_sampled"]:
        L.append(f"*{GATE_NOTE}*\n")
    L.append("*Generated by BetterBench. See METHODOLOGY.md §sample-size.*")
    return "\n".join(L)


def _combined(rows, weights):
    if not rows:
        return None
    tot = sum(weights.get(r["category"], 0) for r in rows)
    if tot <= 0:
        tot = len(rows)
        w = {r["category"]: 1 for r in rows}
    else:
        w = weights
    def wavg(key):
        vals = [(w.get(r["category"], 0), r[key]) for r in rows if r[key] is not None]
        s = sum(wt for wt, _ in vals)
        return sum(wt * v for wt, v in vals) / s if s else None
    def wavg_decode():
        vals = []
        for r in rows:
            v = r.get("decode_weighted")
            if v is None:
                v = r.get("decode_med")
            if v is not None:
                vals.append((w.get(r["category"], 0), v))
        sw = sum(wt for wt, _ in vals)
        return sum(wt * v for wt, v in vals) / sw if sw else None

    return {"decode": wavg_decode(), "itl_low1": wavg("itl_low1"),
            "update_p50": wavg("update_p50"), "update_p99": wavg("update_p99"),
            "ttft_p50": wavg("ttft_p50")}


def render_abba_markdown(ab: dict) -> str:
    """ABBA A1/B1/B2/A2 report: four raw blocks, B−A sign convention.

    A block is one pass over the corpus on one side; order is fixed and
    recorded.  ms/window and passes/s are client delivery-window measures
    (see WINDOW_BASIS), engine ms/window and server GPU/power are not
    delivered by this client and are shown as missing, never invented.
    """
    L = ["# BetterBench — ABBA A/B\n"]
    L.append(f"- **A**: `{ab.get('endpoint_a')}`  vs  **B**: `{ab.get('endpoint_b')}`  ·  "
             f"model `{ab.get('model')}`  ·  **order**: "
             f"{', '.join(ab.get('order') or ['A1', 'B1', 'B2', 'A2'])}")
    notes = (ab.get("env") or {}).get("notes") or {}
    L.append(f"- server GPU/power/placement: "
             f"{', '.join(f'{k}={v}' for k, v in notes.items()) if notes else 'not recorded (not delivered by the HTTP client)'}")
    L.append("- sign convention: Δ = B − A on block medians; drift = A2 − A1 and B2 − B1.\n")
    L.append("| block | side | runs ok/failed | decode t/s med | TTFT p95 | TPOT p50 (ms) | ms/window (client) | passes/s (client) |")
    L.append("|---|---|--:|--:|--:|--:|--:|--:|")
    for b in ab.get("blocks", []):
        L.append(f"| {b.get('label')} | {b.get('side')} | "
                 f"{b.get('runs_ok', '?')}/{b.get('runs_failed', '?')} | "
                 f"{_fmt(b.get('decode_tps_med'))} | {_fmt(b.get('ttft_p95'))} | "
                 f"{_fmt(b.get('tpot_p50_ms'))} | {_fmt(b.get('ms_per_window'))} | "
                 f"{_fmt(b.get('passes_per_s'))} |")
    s = ab.get("summary") or {}
    if s:
        L.append(f"\n- mean block-median decode: A {_fmt(s.get('a_med'))} t/s vs "
                 f"B {_fmt(s.get('b_med'))} t/s (Δ "
                 f"{(s['pct_diff'] if s.get('pct_diff') is not None else '—')})")
        L.append(f"- drift: A2−A1 {_fmt(s.get('drift_a_pct'))}% · "
                 f"B2−B1 {_fmt(s.get('drift_b_pct'))}%")
    L.append("\n*ms/window and passes/s are client stream-delivery measures "
             "(window = one delivery), not engine verify windows. Engine "
             "ms/window, passes/s and server GPU/power: not delivered.*")
    return "\n".join(L)


def render_ab_markdown(ab: dict) -> str:
    validate_envelope_schema(ab)
    if ab.get("mode") == "abba" or "blocks" in ab and ab.get("order"):
        return render_abba_markdown(ab)
    L = ["# BetterBench — paired A/B\n"]
    L.append(f"- **A**: `{ab['endpoint_a']}`  vs  **B**: `{ab['endpoint_b']}`  ·  "
             f"model `{ab['model']}`  ·  **{ab['pairs']}** interleaved pairs")
    for line in comment_header_lines(ab):
        L.append(line)
    effort = (ab.get("config") or {}).get("reasoning_effort")
    if effort is not None:
        L.append(f"- **requested reasoning effort**: {effort}")
    temps = sorted({float(x) for x in (ab.get("temperatures") or []) if x is not None})
    by_cat = ab.get("temperatures_by_category") or {}
    if by_cat:
        L.append("- **per-prompt temperatures**: " + ", ".join(
            f"{c}={','.join(str(float(x)) for x in by_cat[c])}"
            for c in sorted(by_cat)))
    elif temps:
        L.append("- **per-prompt temperatures**: " + ", ".join(str(x) for x in temps))
    meas = ab.get("measurement") or {}
    if meas.get("tokenization"):
        L.append(f"- **measurement**: {meas.get('timing', '?')} · "
                 f"tokenization {meas['tokenization']}")
    srcs = ab.get("token_sources") or []
    if isinstance(srcs, dict):
        srcs = [x for lst in srcs.values() for x in (lst or [])]
    if srcs:
        from collections import Counter
        counts = Counter(srcs)
        L.append("- **token sources**: " + ", ".join(
            f"{k}={v}" for k, v in sorted(counts.items())))
    mde = ab.get("target_mde_pct", 1.0)
    _pn = ab.get("pairs_needed_for_mde")
    L.append(f"- paired CV of decode diff: {ab['paired_cv']*100:.2f}%  ·  "
             f"pairs needed for {mde}% MDE: "
             f"{('~' + str(_pn)) if _pn else 'insufficient data'}\n")
    _w = ab.get("weighted") or {}
    if _w.get("pct_diff") is not None:
        L.append(f"- token-weighted decode: A {_fmt(_w['a_tps'])} t/s vs "
                 f"B {_fmt(_w['b_tps'])} t/s (Δ {_w['pct_diff']:+.2f}%)")
    _sides = ab.get("sources_by_side") or {}
    _sa = sorted(set(_sides.get("a") or []))
    _sb = sorted(set(_sides.get("b") or []))
    _mismatch = bool(ab.get("pair_source_mismatch")) or bool(_sa and _sb and _sa != _sb)
    if _mismatch:
        L.append(f"- **token sources differ per side (A: {', '.join(_sa)}; "
                 f"B: {', '.join(_sb)}) — decode verdict withheld, the two "
                 f"sides were not counted the same way**")
    gap = ab.get("gap_median") or ab.get("itl_median") or {}
    gap_label = ("Stream-update gap, median (B vs A)" if gap.get("batched")
                 else "ITL median smoothness (B vs A)")
    for key, label, d in (("decode_tps", "Decode throughput (B vs A)", ab["decode_tps"]),
                          ("gap_median", gap_label, gap)):
        if not d:
            continue
        conf = int(round(d.get("conf", 0.95) * 100))
        L.append(f"### {label}")
        direction = "" if d.get("higher_is_better", True) else "  ·  lower is better"
        L.append(f"- Δ = **{d['pct_diff']:+.2f}%**  ({conf}% CI [{d['ci_low_pct']:+.2f}%, "
                 f"{d['ci_high_pct']:+.2f}%]){direction}")
        if _mismatch and key == "decode_tps":
            L.append("- **inconclusive — token sources differ per side**\n")
        else:
            L.append(f"- **{d['verdict']}**\n")
    return "\n".join(L)


REPORT_DETAILS = ("full", "standard", "compact")


def resolve_detail(results: dict, detail: str | None = None) -> str:
    """Unified detail grade resolution: explicit arg, then run config, then
    full (Owner report pattern; standard/compact are explicit reductions)."""
    from .hardening import normalize_detail
    d = detail or (results.get("config") or {}).get("report_detail") or "full"
    return normalize_detail(d)


def render_markdown(results: dict, detail: str | None = None,
                    source_path: str | None = None,
                    provenance: dict | None = None) -> str:
    """Render markdown with a hardening detail grade (full|standard|compact).

    Legacy envelopes without hardening keys keep their existing native report
    under the default ``full`` grade; fresh runs (machine/system/cold_warm/
    engine_fields present) get the native BetterBench sections plus the §1–§6
    pattern. ``standard`` renders §3+§4+§6 and ``compact`` only the §4 core
    rows plus the full-report pointer.
    """
    from .hardening import hardening_present, render_hardening_markdown
    from . import b4_report
    validate_envelope_schema(results)
    if results.get("schema") == "peer-load/1":
        from .peer_load import render_peer_load_markdown
        return render_peer_load_markdown(results)
    resolved = resolve_detail(results, detail)
    prov = (provenance if isinstance(provenance, dict)
            else b4_report.load_provenance(source_path))
    # One view model: env falls back to run/provenance (model, endpoint,
    # corpus hash) without rewriting the stored document.
    view = dict(results)
    view["env"] = effective_env(results, prov)
    if resolved == "full" and not hardening_present(view):
        out = _render_native_markdown(view, prov)
    else:
        hard = render_hardening_markdown(view, resolved, source_path=source_path)
        if resolved == "full":
            # Native report first keeps the historical header at the top for
            # downstream parsers/tests; the hardening §1–§6 pattern follows it.
            out = _render_native_markdown(view, prov) + "\n\n---\n\n" + hard
        else:
            out = hard
    if b4_report.needs_run_b4_section(view, prov):
        b4_md = b4_report.render_run_b4_markdown(view, prov)
        # Keep the compact run header at the very top (existing parsers/tests
        # read line 3), then the B4 decision overview, then all detail sections.
        lines = out.splitlines()
        idx = next((i for i, line in enumerate(lines)
                    if line.startswith("## ")), len(lines))
        head = "\n".join(lines[:idx]).rstrip()
        tail = "\n".join(lines[idx:]).lstrip("\n")
        out = ((head + "\n\n") if head else "") + b4_md
        if tail:
            out += "\n---\n\n" + tail
    if results.get("status") == "partial":
        reason = results.get("partial_reason") or "reason not recorded"
        banner = f"> **⚠️ PARTIAL REPORT** — {reason}\n\n"
        if not out.startswith(banner):
            out = banner + out
    return out

"""Additive, basalt-bench-shaped views of BetterBench measurements.

The compatibility block is a derived view, not a claim that the OpenAI client
observed basalt's engine-internal decode clock.  It deliberately leaves the
results schema and all existing result fields untouched.
"""
from __future__ import annotations

from .client import delivery_gaps


def _deliveries(record: dict) -> int | None:
    """Deliveries for one record, or None when the gap series is absent.

    Mirrors ``report.run_deliveries`` for the fields compat can see; records
    carrying only tokens/decode_wall (many unit fixtures) have no delivery
    evidence, so client ms/window stays missing rather than guessed.
    """
    gaps = record.get("update_gaps_ms")
    if gaps is None:
        return None
    n = record.get("n_chunks")
    if not isinstance(n, int) or isinstance(n, bool) or n <= 0:
        return len(delivery_gaps(gaps)) + 1 if gaps else 0
    return n - (len(gaps) - len(delivery_gaps(gaps)))


def _tokens(record: dict) -> int | None:
    """Return the same positive token evidence used by BetterBench aggregates."""
    completion = record.get("completion_tokens")
    if (isinstance(completion, int) and not isinstance(completion, bool)
            and completion > 0):
        return completion
    chunks = record.get("n_chunks")
    if isinstance(chunks, int) and not isinstance(chunks, bool) and chunks > 0:
        return chunks
    return None


def _decode_ms(record: dict) -> float | None:
    value = record.get("decode_wall_ms")
    if (isinstance(value, (int, float)) and not isinstance(value, bool)
            and value > 0):
        return float(value)
    return None


def _rate(tokens: int, decode_ms: float) -> float | None:
    return tokens / (decode_ms / 1000.0) if decode_ms > 0 else None


def build_compat(results: dict) -> dict:
    """Build optional basalt-like decode rows from ``single_stream`` records.

    Only successful runs with both token evidence and a positive client decode
    wall are summed.  Thus ``tokens``, ``decode_ms`` and ``tok_s`` always describe
    the same population; runs without that evidence are not silently invented.
    """
    rows = []
    _win_wall = 0.0
    _win_intervals = 0
    _win_tokens = 0
    for category, records in (results.get("single_stream") or {}).items():
        eligible = []
        wall = 0.0
        intervals = 0
        win_tokens = 0
        ttfts = []
        for record in records:
            if not record.get("ok"):
                continue
            tokens = _tokens(record)
            decode_ms = _decode_ms(record)
            if record.get("ttft_ms"):
                ttfts.append(float(record["ttft_ms"]))
            if tokens is not None and decode_ms is not None:
                eligible.append((tokens, decode_ms))
                deliveries = _deliveries(record)
                if deliveries is not None and deliveries > 1:
                    wall += decode_ms
                    intervals += deliveries - 1
                    win_tokens += max(tokens - 1, 0)
        tokens = sum(item[0] for item in eligible)
        decode_ms = sum(item[1] for item in eligible)
        ms_per_window = wall / intervals if intervals and wall > 0 else None
        rows.append({
            "test": category,
            "tok_s": _rate(tokens, decode_ms),
            "tokens": tokens,
            "decode_ms": decode_ms,
            "runs": len(eligible),
            "ttft_p95": (sorted(ttfts)[max(0, int(len(ttfts) * 0.95) - 1)]
                         if ttfts else None),
            # Client delivery-window measures (not the engine verify window).
            "ms_per_window": ms_per_window,
            "passes_per_s": 1000.0 / ms_per_window if ms_per_window else None,
            "tokens_per_window": win_tokens / intervals if intervals else None,
            "window_basis": "client_stream_delivery",
        })
        _win_wall += wall
        _win_intervals += intervals
        _win_tokens += win_tokens

    total_tokens = sum(row["tokens"] for row in rows)
    total_decode_ms = sum(row["decode_ms"] for row in rows)
    total_ms_per_window = (_win_wall / _win_intervals
                           if _win_intervals and _win_wall > 0 else None)
    env = results.get("env") or {}
    return {
        "engine": "betterbench",
        "engine_version": results.get("betterbench_version"),
        "commit": env.get("revision"),
        "timing": "client_http_stream",
        "decode_ms_basis": "client_first_to_last_delivery",
        # Engine-internal fields this HTTP client cannot observe.  Present
        # as explicit None so consumers never mistake absence for zero.
        "engine_ms_per_window": None,
        "engine_passes_per_s": None,
        "server_gpu": None,
        "server_power": None,
        "results": rows,
        "weighted": {
            "tok_s": _rate(total_tokens, total_decode_ms),
            "tokens": total_tokens,
            "decode_ms": total_decode_ms,
            "ms_per_window": total_ms_per_window,
            "passes_per_s": (1000.0 / total_ms_per_window
                             if total_ms_per_window else None),
            "tokens_per_window": (_win_tokens / _win_intervals
                                  if _win_intervals else None),
            "window_basis": "client_stream_delivery",
        },
    }

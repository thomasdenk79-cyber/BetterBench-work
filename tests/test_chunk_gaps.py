"""The finding: a per-token latency must not be synthesised from a batched chunk.

Each test here pins one shape of stream that a real server produces.
"""
from __future__ import annotations

import statistics
import time

import pytest

from betterbench.client import (DELIVERY_GAP_MS, classify_chunking, delivery_gaps,
                                measured_delivery_gaps, raw_delivery_gaps,
                                stream_chat_sync)

MSGS = [{"role": "user", "content": "hello"}]


def _run(base, **kw):
    r = stream_chat_sync(base, "mock", MSGS, max_tokens=kw.pop("max_tokens", 40),
                         temperature=0.0)
    assert r.ok, r.error
    return r


def test_one_token_per_chunk_gap_is_the_itl(server):
    base = server(ttft_ms=5.0, itl_ms=10.0, tokens=40)
    r = _run(base)
    assert r.chunking == "per_token"
    assert r.itl_ms == r.update_gaps_ms          # the gap *is* the ITL, unscaled
    assert len(r.update_gaps_ms) == r.n_chunks - 1
    assert 9.0 <= statistics.median(r.itl_ms) < 16.0


def test_batched_stream_reports_no_per_token_itl(server):
    base = server(ttft_ms=5.0, itl_ms=5.0, tokens=40, tokens_per_chunk=4)
    r = _run(base)
    assert r.chunking == "batched"
    assert r.tokens_per_update == pytest.approx(4.0, rel=0.05)
    # The tokens in an update arrived together. There is no time between them.
    assert r.itl_ms == []
    assert len(r.update_gaps_ms) == r.n_chunks - 1


def test_a_real_stall_survives_at_full_size(server):
    """The regression guard for the bug itself.

    A 300 ms stall on a 4-tokens-per-update stream was divided by ~4 and
    reported as ~75 ms of per-token latency, hiding the stutter a user feels.
    """
    base = server(ttft_ms=5.0, itl_ms=2.0, tokens=40, tokens_per_chunk=4,
                  stall_every=3, stall_ms=300.0)
    r = _run(base)
    assert r.chunking == "batched"
    assert max(r.update_gaps_ms) >= 290.0
    assert r.itl_ms == []


def test_eos_off_by_one_is_not_batching(server):
    """usage counts the stop token; the stream is still one token per update."""
    base = server(ttft_ms=5.0, itl_ms=5.0, tokens=40, usage_extra_tokens=1)
    r = _run(base)
    assert r.chunking == "per_token"
    assert r.itl_ms == r.update_gaps_ms


def test_short_run_with_eos_is_not_batching(server):
    """A ratio-only test fails here: 16/15 is 6.7% off but still 1:1."""
    base = server(ttft_ms=5.0, itl_ms=5.0, tokens=15, usage_extra_tokens=1)
    r = _run(base, max_tokens=15)
    assert r.chunking == "per_token"


def test_missing_usage_is_unknown_not_assumed(server):
    base = server(ttft_ms=5.0, itl_ms=5.0, tokens=40, no_usage=True)
    r = _run(base)
    assert r.chunking == "unknown"
    assert r.tokens_per_update is None
    assert r.itl_ms == []                 # we do not guess a ratio we cannot see
    assert r.update_gaps_ms                # ...but the measurement still stands
    # Pin update (M03): missing usage is updates_only, never chunk-promoted t/s.
    assert r.decode_tps is None


def test_itl_stays_out_of_the_serialised_record(server):
    """itl_ms is derived, so results.json carries the measured series once."""
    base = server(ttft_ms=5.0, itl_ms=5.0, tokens=20)
    d = _run(base, max_tokens=20).as_dict()
    assert "update_gaps_ms" in d
    assert "itl_ms" not in d


@pytest.mark.parametrize("comp,n,expect", [
    (120, 120, "per_token"),      # exact
    (132, 131, "per_token"),      # +1 EOS, long run
    (16, 15, "per_token"),        # +1 EOS, short run
    (900, 200, "batched"),        # speculative decoding
    (None, 50, "unknown"),        # no usage
    (50, 60, "unknown"),          # fewer tokens than chunks: usage is unreliable
])
def test_classification_table(comp, n, expect):
    assert classify_chunking(comp, n)[0] == expect


def test_delivery_gaps_merge_messages_that_arrived_together():
    # 3 messages per burst: two parse-time gaps, then the real pause.
    gaps = [0.009, 0.008, 12.0, 0.01, 0.009, 15.0, 0.007]
    merged = delivery_gaps(gaps)
    assert merged == pytest.approx([12.017, 15.019])
    assert sum(merged) <= sum(gaps)                # start-to-start, nothing invented
    clean = [10.0, 11.0, DELIVERY_GAP_MS]
    assert delivery_gaps(clean) == clean           # no burst, unchanged


def test_single_token_messages_sent_in_bursts_are_batched(server):
    """One token per SSE message is not one token per delivery: a server that
    flushes three messages together and then pauses has no 9 µs ITL."""
    base = server(ttft_ms=5.0, itl_ms=4.0, tokens=60, burst=3)
    r = _run(base, max_tokens=60)
    assert r.n_chunks >= 59                         # still one token per message
    assert r.chunking == "batched"
    assert r.tokens_per_update == pytest.approx(3.0, rel=0.1)
    assert r.itl_ms == []
    assert min(delivery_gaps(r.update_gaps_ms)) >= DELIVERY_GAP_MS


def test_raw_and_measured_gaps_keep_sub_ms_updates():
    gaps = [0.4, 0.4, 0.4, 0.4]
    assert raw_delivery_gaps(gaps) == gaps
    assert measured_delivery_gaps(gaps) == pytest.approx(gaps)
    assert delivery_gaps(gaps) == []                # legacy 1 ms grouping only


def test_delivery_fusion_threshold_is_pinned_and_separates_burst_from_real_sub_ms():
    from betterbench.client import DELIVERY_FUSION_GAP_MS
    assert DELIVERY_FUSION_GAP_MS == 0.1
    # Measured burst fixture below the threshold folds into one delivery.
    assert measured_delivery_gaps([0.01, 0.01, 5.0]) == pytest.approx([5.02])
    # Exactly at the threshold (>=) is a separate delivery.
    assert measured_delivery_gaps([DELIVERY_FUSION_GAP_MS, 5.0]) == pytest.approx(
        [DELIVERY_FUSION_GAP_MS, 5.0])
    # The pinned 0.4 ms real-update floor is retained.
    assert measured_delivery_gaps([0.4, 0.4]) == pytest.approx([0.4, 0.4])


def test_sub_ms_stream_updates_are_retained_with_native_itl(server):
    """Sub-ms updates stay native ITL — deterministic, not scheduling luck.

    Flake root cause: the mock server paces chunks 0.4 ms apart, but a
    scheduler hiccup can collapse two update timestamps below
    DELIVERY_FUSION_GAP_MS (0.1 ms); ``_finalize`` then fuses deliveries, and
    ``classify_chunking(30, <=27)`` flips to "batched" (observed once in the
    full suite). The injected clock keeps every consecutive update at least
    0.2 ms apart — still sub-ms, still the measured native gap — so the
    contract (no fusion, no legacy 1 ms grouping, ITL == raw gaps) is
    asserted deterministically instead of hoping the host keeps up.
    """
    from betterbench.client import DELIVERY_FUSION_GAP_MS
    base = server(ttft_ms=5.0, itl_ms=0.4, tokens=30)
    floor_ns = int(DELIVERY_FUSION_GAP_MS * 2 * 1e6)   # 0.2 ms, above fusion
    last_ns = [0]

    def paced_clock() -> int:
        now = time.perf_counter_ns()
        stamped = max(now, last_ns[0] + floor_ns)
        last_ns[0] = stamped
        return stamped

    r = stream_chat_sync(base, "mock", MSGS, max_tokens=30, temperature=0.0,
                         clock=paced_clock)
    assert r.ok, r.error
    assert r.n_chunks == 30
    assert len(r.update_gaps_ms) == 29
    assert r.raw_delivery_gaps_ms == r.update_gaps_ms
    assert r.update_count == 30
    # Every measured gap survives the fusion threshold: n_deliveries ==
    # n_chunks == 30, so classification is per_token by construction.
    assert min(r.update_gaps_ms) >= DELIVERY_FUSION_GAP_MS
    assert r.chunking == "per_token"
    assert r.decode_tps is not None
    assert r.itl_ms == r.update_gaps_ms        # gap *is* the ITL, unscaled
    assert statistics.median(r.itl_ms) > 0.2


def test_fused_token_event_has_no_token_itl(server):
    base = server(ttft_ms=5.0, itl_ms=5.0, tokens=40, tokens_per_chunk=4)
    r = _run(base, max_tokens=40)
    assert r.chunking == "batched" and r.itl_ms == []
    from betterbench.report import single_rows
    rec = r.as_dict()
    rec["category"] = "prose"
    row = single_rows({"single_stream": {"prose": [rec]}})[0]
    assert row["itl_med"] is None and row["batched"] is True

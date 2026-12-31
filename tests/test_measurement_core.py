"""Measurement core and provenance regression tests.

Covers token-weighted decode aggregate + end-to-end wall value, per-run
token_source, the measurement block, probe/discovery fallback, provenance
labels and warnings, the results schema check, and old-envelope compatibility.
No GPU, no network: the mock server fixture and direct unit calls only.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from betterbench import cli
from betterbench.client import (RunResult, _Timeline, _finalize, probe_endpoint,
                                stream_chat_sync)
from betterbench.config import Config
from betterbench.env import corpus_content_hash, fingerprint, git_revision
from betterbench.multiturn import multiturn_descriptor
from betterbench.prefill import prefill_descriptor
from betterbench.report import (build_measurement, concurrency_rows,
                                provenance_warnings, render_markdown,
                                single_rows)
from betterbench.schema_check import validate_results
from betterbench.corpus import Prompt


# --------------------------------------------------------------------------- #
# client: token_source + decode_wall_ms
# --------------------------------------------------------------------------- #
def _timeline(n: int, gap_s: float = 0.01) -> _Timeline:
    tl = _Timeline()
    import time as _t
    base = _t.perf_counter()
    for i in range(n):
        tl.times.append(base + i * gap_s)
    tl.content_chars = n
    tl.content_chunks = n
    return tl


def test_token_source_server_usage():
    tl = _timeline(10)
    res = _finalize(RunResult(ok=False), tl, tl.times[0], tl.times[-1],
                    {"completion_tokens": 10})
    assert res.ok
    assert res.token_source == "server_usage"
    assert res.decode_wall_ms == pytest.approx(90.0, abs=1.0)


def test_token_source_local_fallback_without_usage():
    tl = _timeline(7)
    res = _finalize(RunResult(ok=False), tl, tl.times[0], tl.times[-1], None)
    assert res.ok
    assert res.token_source == "local_fallback"
    assert res.completion_tokens is None      # the guess is named, not stored
    # Pin update (M03): chunks are updates_only evidence, not token rates.
    assert res.decode_tps is None
    assert res.token_evidence["output_source"] == "updates_only"


def test_finalize_invalid_or_missing_counts_never_promote_chunks():
    from betterbench.runner import _effective_tokens
    for bad in (True, False, -1, "10"):
        tl = _timeline(5)
        res = _finalize(RunResult(ok=False), tl, tl.times[0], tl.times[-1],
                        {"completion_tokens": bad})
        assert not res.ok
        assert res.terminal_status == "protocol_error"
        assert "completion_tokens_invalid" in (res.error or "")
        assert res.completion_tokens is None
        assert res.decode_tps is None
        assert res.total_tps is None
        assert res.token_evidence["output_tokens"] is None
        assert res.token_evidence["output_source"] == "updates_only"
        assert "completion_tokens_invalid" in res.validation_issues
        assert _effective_tokens(res) == 0
    tl = _timeline(5)
    res0 = _finalize(RunResult(ok=False), tl, tl.times[0], tl.times[-1],
                     {"completion_tokens": 0})
    assert res0.ok and res0.completion_tokens == 0
    assert res0.token_evidence["output_tokens"] == 0
    assert res0.token_evidence["output_source"] == "server_usage"
    assert res0.decode_tps is None and res0.incremental_decode_tps is None
    assert _effective_tokens(res0) == 0
    tl = _timeline(5)
    resm = _finalize(RunResult(ok=False), tl, tl.times[0], tl.times[-1], None)
    assert resm.completion_tokens is None
    assert resm.token_evidence["output_source"] == "updates_only"
    assert resm.decode_tps is None
    assert _effective_tokens(resm) == 0


def test_first_bundle_incremental_rate_and_unknown_bundle():
    tl = _timeline(6, gap_s=0.12)             # decode span h = 0.6 s
    res = _finalize(RunResult(ok=False), tl, tl.times[0], tl.times[-1],
                    {"completion_tokens": 10}, first_bundle_tokens=4)
    assert res.decode_wall_ms == pytest.approx(600.0, abs=0.5)
    assert res.incremental_decode_tps == pytest.approx(10.0, rel=0.01)
    assert res.token_evidence["first_bundle_tokens"] == 4
    assert res.token_evidence["incremental_tokens"] == 6
    assert res.decode_tps_basis == "compatibility_proxy_first_bundle_1"
    # Unknown b must stay null; never assume b=1 for the incremental rate.
    res_unknown = _finalize(RunResult(ok=False), tl, tl.times[0], tl.times[-1],
                            {"completion_tokens": 10})
    assert res_unknown.first_bundle_tokens is None
    assert res_unknown.incremental_decode_tps is None
    assert res_unknown.token_evidence["incremental_tokens"] is None
    for bad in (True, -1, 0):
        r = _finalize(RunResult(ok=False), tl, tl.times[0], tl.times[-1],
                      {"completion_tokens": 10}, first_bundle_tokens=bad)
        assert not r.ok and r.terminal_status == "protocol_error"
        assert r.first_bundle_tokens is None
        assert r.incremental_decode_tps is None
        assert "first_bundle_tokens_invalid" in r.validation_issues


def test_channel_token_counts_validated_and_contradictions_flagged():
    tl = _timeline(5)
    bad = _finalize(RunResult(ok=False), tl, tl.times[0], tl.times[-1], {
        "completion_tokens": 10,
        "completion_tokens_details": {"reasoning_tokens": 12}})
    assert not bad.ok and bad.terminal_status == "protocol_error"
    assert bad.reasoning_tokens is None and bad.answer_tokens is None
    assert "reasoning_tokens_invalid" in bad.validation_issues
    good = _finalize(RunResult(ok=False), tl, tl.times[0], tl.times[-1], {
        "completion_tokens": 10,
        "completion_tokens_details": {"reasoning_tokens": 4}})
    assert good.ok and good.validation_issues == []
    assert good.reasoning_tokens == 4 and good.answer_tokens == 6
    assert good.channel_counts["reasoning_tokens"] == 4
    assert good.channel_counts["answer_tokens"] == 6


def test_effective_tokens_never_promotes_chunks():
    from betterbench.runner import _effective_tokens
    for bad in (None, True, False, -1, 0, "10"):
        r = RunResult(ok=True, completion_tokens=bad, n_chunks=100)
        assert _effective_tokens(r) == 0
    r = RunResult(ok=True, completion_tokens=10, n_chunks=100)
    assert _effective_tokens(r) == 10


def test_timeline_record_clamps_backwards_clock_jumps():
    ticks = iter([1_000_000_000, 400_000_000, 800_000_000, 1_200_000_000])
    tl = _Timeline(clock=lambda: next(ticks), clock_id="backward-clock")
    e1 = tl.record("start")
    e2 = tl.record("update")
    tl.add("x", None)
    e3 = tl.record("end")
    assert e1["t_ns"] == 0 and e2["t_ns"] == 0
    assert e3["t_ns"] == 200_000_000
    assert [e["t_ns"] for e in tl.events] == sorted(e["t_ns"] for e in tl.events)
    assert [e["seq"] for e in tl.events] == list(range(len(tl.events)))
    assert tl.times == [1.0]                  # add() was clamped too


def test_timeline_injected_clock_simultaneous_events_keep_seq_and_bounds():
    ticks = iter([1_000_000_000, 1_000_000_000, 1_000_000_000, 1_500_000_000])
    tl = _Timeline(clock=lambda: next(ticks), clock_id="fake-clock")
    tl.record("start")
    tl.add("hi", None)                        # first_semantic + update at same ns
    tl.record("usage", completion_tokens=1)
    tl.record("end")
    events = tl.events
    assert [e["seq"] for e in events] == list(range(len(events)))
    assert all(e["clock_id"] == "fake-clock" for e in events)
    assert [e["kind"] for e in events] == [
        "start", "first_semantic", "update", "usage", "end"]
    assert events[0]["t_ns"] == 0
    assert [e["t_ns"] for e in events[1:4]] == [0, 0, 0]
    assert events[-1]["t_ns"] == 500_000_000


def test_stream_events_role_usage_and_trailer_preserve_order_and_end(server):
    url = server(ttft_ms=25.0, itl_ms=2.0, tokens=4, emit_role=True)
    res = stream_chat_sync(url, "mock", [{"role": "user", "content": "hi"}],
                           max_tokens=4, temperature=0.0, timeout=10.0)
    assert res.ok
    kinds = [e["kind"] for e in res.events]
    assert kinds[0] == "start" and kinds[-1] == "end"
    assert "role" in kinds and kinds.index("role") < kinds.index("first_semantic")
    assert kinds.index("first_semantic") < kinds.index("update")
    assert kinds.index("finish") < kinds.index("usage") < kinds.index("end")
    assert [e["seq"] for e in res.events] == list(range(len(res.events)))
    assert res.ttft_ms >= 18.0               # role frame did not start TTFT
    assert res.clock_id == res.events[0]["clock_id"]


def test_stream_failed_response_events_preserve_order_and_end(server):
    url = server(tokens=4, sse_error_after_chunks=1)
    res = stream_chat_sync(url, "mock", [{"role": "user", "content": "hi"}],
                           max_tokens=4, temperature=0.0, timeout=10.0)
    assert not res.ok
    kinds = [e["kind"] for e in res.events]
    assert kinds[0] == "start"
    assert "update" in kinds and "error" in kinds
    assert kinds.index("update") < kinds.index("error") < kinds.index("end")
    assert kinds[-1] == "end"
    assert res.events[-1]["reason"] == res.events[-2]["reason"]


def test_stream_records_schema_version_bound_to_clock_and_origin(server):
    from betterbench.client import MEASUREMENT_SCHEMA_VERSION
    url = server(tokens=4)
    res = stream_chat_sync(url, "mock", [{"role": "user", "content": "hi"}],
                           max_tokens=4, temperature=0.0, timeout=10.0)
    assert res.schema_version == MEASUREMENT_SCHEMA_VERSION == 4
    assert res.clock_id and res.origin_ns is not None
    assert res.events[0]["t_ns"] == 0
    assert res.events[0]["clock_id"] == res.clock_id
    assert res.as_dict()["schema_version"] == 4


def test_foreign_measurement_schema_version_is_a_clear_error():
    from betterbench.client import validate_measurement_schema
    rec = {"ok": True, "category": "prose", "ttft_ms": 50.0,
           "decode_tps": 100.0, "update_gaps_ms": [10.0],
           "completion_tokens": 2, "n_chunks": 2, "schema_version": 999}
    results = {"schema": 3, "betterbench_version": "x",
               "corpus_version": "1.0", "env": {}, "config": {},
               "single_stream": {"prose": [rec]}}
    with pytest.raises(ValueError, match="unsupported measurement schema_version"):
        render_markdown(results)
    assert any("schema_version" in i for i in validate_results(results))
    with pytest.raises(ValueError, match="unsupported measurement schema_version"):
        validate_measurement_schema(rec)
    # Legacy rows without the field remain accepted.
    assert validate_measurement_schema({"ok": True}) is None


@pytest.mark.parametrize("field", ["tokens", "token_ids"])
def test_tokenize_fallback_uses_prompt_count_and_cache(server, monkeypatch, field):
    import betterbench.client as client
    with client._TOKENIZE_CACHE_LOCK:
        client._TOKENIZE_CACHE.clear()
    url = server(no_prompt_tokens=True, tokenize_tokens=3, tokenize_field=field)
    calls = []
    original = client.probe_tokenize

    def counted(*args, **kwargs):
        calls.append(args)
        return original(*args, **kwargs)

    monkeypatch.setattr(client, "probe_tokenize", counted)
    messages = [{"role": "user", "content": "hello"}]
    first = stream_chat_sync(url, "mock", messages, max_tokens=4, temperature=0.0)
    second = stream_chat_sync(url, "mock", messages, max_tokens=4, temperature=0.0)
    assert first.ok and second.ok
    assert first.prompt_tokens == 3
    assert first.prompt_token_source == "server_tokenize"
    assert first.token_source == "server_tokenize"
    assert first.completion_tokens == 4
    assert second.prompt_tokens == 3
    assert len(calls) == 1       # capability and prompt count are cached


def test_count_404_permanent_uses_tokenize_for_each_prompt(server, monkeypatch):
    import betterbench.client as client
    with client._TOKENIZE_CACHE_LOCK:
        client._TOKENIZE_CACHE.clear()
    # count_tokens is absent (404); /tokenize remains available.
    url = server(no_prompt_tokens=True, count_tokens=None, tokenize_tokens=3)
    calls = []
    original = client.probe_tokenize

    def counted(*args, **kwargs):
        calls.append(args)
        return original(*args, **kwargs)

    monkeypatch.setattr(client, "probe_tokenize", counted)
    first = [{"role": "user", "content": "hello"}]
    second = [{"role": "user", "content": "world"}]
    assert client._tokenize_prompt_count(url, "mock", first, None) == 3
    assert client._tokenize_prompt_count(url, "mock", second, None) == 3
    assert client._tokenize_prompt_count(url, "mock", first, None) == 3
    assert len(calls) == 2       # one fallback count per distinct request


def test_missing_tokenize_route_is_optional_and_cached(server, monkeypatch):
    import betterbench.client as client
    with client._TOKENIZE_CACHE_LOCK:
        client._TOKENIZE_CACHE.clear()
    url = server(no_usage=True)       # no usage and no /tokenize route
    calls = []
    original = client.probe_tokenize

    def counted(*args, **kwargs):
        calls.append(args)
        return original(*args, **kwargs)

    monkeypatch.setattr(client, "probe_tokenize", counted)
    messages = [{"role": "user", "content": "hello"}]
    first = stream_chat_sync(url, "mock", messages, max_tokens=4, temperature=0.0)
    second = stream_chat_sync(url, "mock", messages, max_tokens=4, temperature=0.0)
    assert first.ok and second.ok
    assert first.prompt_tokens is None
    assert first.token_source == "local_fallback"
    assert len(calls) == 1       # unsupported capability is cached too


def test_tokenize_messages_400_is_permanent(server, monkeypatch):
    import betterbench.client as client
    with client._TOKENIZE_CACHE_LOCK:
        client._TOKENIZE_CACHE.clear()
    # Basalt-like content-only /tokenize: messages are rejected with 400.
    url = server(no_prompt_tokens=True, tokenize_tokens=3,
                 tokenize_content_only=True)
    count_calls = []
    tokenize_calls = []
    original_count = client.probe_count_tokens
    original_tokenize = client.probe_tokenize

    def counted_count(*args, **kwargs):
        count_calls.append(args)
        return original_count(*args, **kwargs)

    def counted_tokenize(*args, **kwargs):
        tokenize_calls.append(args)
        return original_tokenize(*args, **kwargs)

    monkeypatch.setattr(client, "probe_count_tokens", counted_count)
    monkeypatch.setattr(client, "probe_tokenize", counted_tokenize)
    messages = [{"role": "user", "content": "hello"}]
    for _ in range(2):
        assert client._tokenize_prompt_count(url, "mock", messages, None) is None
    assert len(count_calls) == 1
    assert len(tokenize_calls) == 1       # the messages-based 400 is not retried


def test_tokenize_connection_error_is_retried(monkeypatch):
    import betterbench.client as client
    with client._TOKENIZE_CACHE_LOCK:
        client._TOKENIZE_CACHE.clear()
    calls = []

    class Connection:
        def __init__(self, host, port, timeout):
            pass

        def request(self, method, path, payload, headers):
            raise OSError("connection refused")

        def close(self):
            pass

    monkeypatch.setattr(client.http.client, "HTTPConnection", Connection)
    original = client.probe_tokenize

    def counted(*args, **kwargs):
        calls.append(args)
        return original(*args, **kwargs)

    monkeypatch.setattr(client, "probe_tokenize", counted)
    messages = [{"role": "user", "content": "hello"}]
    for _ in range(2):
        assert client._tokenize_prompt_count(
            "http://example.test:8123/v1", "mock", messages, None) is None
    assert len(calls) == 2       # a transient connection error is not cached


def test_tokenize_404_is_negatively_cached(monkeypatch):
    import betterbench.client as client
    with client._TOKENIZE_CACHE_LOCK:
        client._TOKENIZE_CACHE.clear()
    calls = []

    class Response:
        status = 404

    class Connection:
        def __init__(self, host, port, timeout):
            pass

        def request(self, method, path, payload, headers):
            pass

        def getresponse(self):
            return Response()

        def close(self):
            pass

    monkeypatch.setattr(client.http.client, "HTTPConnection", Connection)
    original = client.probe_tokenize

    def counted(*args, **kwargs):
        calls.append(args)
        return original(*args, **kwargs)

    monkeypatch.setattr(client, "probe_tokenize", counted)
    messages = [{"role": "user", "content": "hello"}]
    for _ in range(2):
        assert client._tokenize_prompt_count(
            "http://example.test:8123/v1", "mock", messages, None) is None
    assert len(calls) == 1       # only a definitive 404 is cached negatively


def test_tokenize_positive_count_survives_later_permanent_probe(monkeypatch):
    import betterbench.client as client
    with client._TOKENIZE_CACHE_LOCK:
        client._TOKENIZE_CACHE.clear()
    count_calls = []
    tokenize_calls = []

    def count(*args, **kwargs):
        count_calls.append(args)
        if len(count_calls) == 1:
            return 7
        client._COUNT_TOKENS_PROBE_STATUS.permanent = True
        return None

    def tokenize(*args, **kwargs):
        tokenize_calls.append(args)
        client._TOKENIZE_PROBE_STATUS.permanent = True
        return None

    monkeypatch.setattr(client, "probe_count_tokens", count)
    monkeypatch.setattr(client, "probe_tokenize", tokenize)
    first_messages = [{"role": "user", "content": "hello"}]
    second_messages = [{"role": "user", "content": "world"}]
    assert client._tokenize_prompt_count(
        "http://example.test:8123/v1", "mock", first_messages, None) == 7
    assert client._tokenize_prompt_count(
        "http://example.test:8123/v1", "mock", second_messages, None) is None
    assert client._tokenize_prompt_count(
        "http://example.test:8123/v1", "mock", first_messages, None) == 7
    assert len(count_calls) == 2
    assert len(tokenize_calls) == 1


def test_transient_count_failure_does_not_cache_tokenize_fallback(monkeypatch):
    import betterbench.client as client
    with client._TOKENIZE_CACHE_LOCK:
        client._TOKENIZE_CACHE.clear()
    count_calls = []
    tokenize_calls = []

    def count(*args, **kwargs):
        count_calls.append(args)
        return None if len(count_calls) == 1 else 9

    def tokenize(*args, **kwargs):
        tokenize_calls.append(args)
        return 3

    monkeypatch.setattr(client, "probe_count_tokens", count)
    monkeypatch.setattr(client, "probe_tokenize", tokenize)
    messages = [{"role": "user", "content": "hello"}]
    url = "http://example.test:8123/v1"
    assert client._tokenize_prompt_count(url, "mock", messages, None) == 3
    # The first fallback result was not cached: count_tokens gets a second chance.
    assert client._tokenize_prompt_count(url, "mock", messages, None) == 9
    assert len(count_calls) == 2
    assert len(tokenize_calls) == 1


def test_tokenize_probe_uses_origin_chat_messages_and_count(monkeypatch):
    import betterbench.client as client
    calls = []

    class Response:
        status = 200

        def read(self):
            return b'{"count": 7}'

    class Connection:
        def __init__(self, host, port, timeout):
            calls.append(("connect", host, port, timeout))

        def request(self, method, path, payload, headers):
            calls.append(("request", method, path, payload, headers))

        def getresponse(self):
            return Response()

        def close(self):
            pass

    monkeypatch.setattr(client.http.client, "HTTPConnection", Connection)
    messages = [{"role": "user", "content": "hello"}]
    count = client.probe_tokenize(
        "http://example.test:8123/v1", "mock", "raw text", messages=messages,
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        api_key="test-key")
    assert count == 7
    request = next(call for call in calls if call[0] == "request")
    assert request[1:3] == ("POST", "/tokenize")
    body = json.loads(request[3])
    assert body["messages"] == messages
    assert body["chat_template_kwargs"] == {"enable_thinking": False}
    assert "prompt" not in body


@pytest.mark.parametrize("response_body", [
    b'{"input_tokens": 24}',
    b'{"input_tokens": 24.0}',
])
def test_count_tokens_probe_uses_messages_options_and_input_tokens(
        monkeypatch, response_body):
    import betterbench.client as client
    calls = []

    class Response:
        status = 200

        def read(self):
            return response_body

    class Connection:
        def __init__(self, host, port, timeout):
            pass

        def request(self, method, path, payload, headers):
            calls.append((method, path, payload, headers))

        def getresponse(self):
            return Response()

        def close(self):
            pass

    monkeypatch.setattr(client.http.client, "HTTPConnection", Connection)
    messages = [{"role": "user", "content": "Literal <s> and [INST] text"}]
    count = client.probe_count_tokens(
        "http://example.test:8123/v1", "mock", messages,
        extra_body={"reasoning_effort": "none",
                    "chat_template_kwargs": {"enable_thinking": False}},
        api_key="test-key")
    assert count == 24
    method, path, payload, headers = calls[0]
    body = json.loads(payload)
    assert (method, path) == ("POST", "/v1/messages/count_tokens")
    assert body["messages"] == messages
    assert body["max_tokens"] == 1
    assert body["reasoning_effort"] == "none"
    assert body["chat_template_kwargs"] == {"enable_thinking": False}
    assert "prompt" not in body
    assert headers["Authorization"] == "Bearer test-key"


def test_stream_count_tokens_fallback_prefers_count_route(server, monkeypatch):
    import betterbench.client as client
    with client._TOKENIZE_CACHE_LOCK:
        client._TOKENIZE_CACHE.clear()
    url = server(no_prompt_tokens=True, count_tokens=24, tokenize_tokens=3)

    def unexpected_tokenize(*args, **kwargs):
        pytest.fail("count_tokens must take precedence over /tokenize")

    monkeypatch.setattr(client, "probe_tokenize", unexpected_tokenize)
    res = stream_chat_sync(
        url, "mock", [{"role": "user", "content": "Literal <s> and [INST] text"}],
        max_tokens=1, temperature=0.0)
    assert res.ok
    assert res.prompt_tokens == 24
    assert res.prompt_token_source == "server_tokenize"
    assert res.completion_tokens == 1


def test_tokenize_with_chunk_completion_marks_mixed(server):
    import betterbench.client as client
    with client._TOKENIZE_CACHE_LOCK:
        client._TOKENIZE_CACHE.clear()
    url = server(no_usage=True, tokenize_tokens=3)
    res = stream_chat_sync(url, "mock", [{"role": "user", "content": "hello"}],
                           max_tokens=4, temperature=0.0)
    assert res.ok
    assert res.prompt_tokens == 3
    assert res.prompt_token_source == "server_tokenize"
    assert res.completion_tokens is None
    assert res.token_source == "mixed"


def test_failed_stream_does_not_probe_tokenize(server, monkeypatch):
    import betterbench.client as client
    with client._TOKENIZE_CACHE_LOCK:
        client._TOKENIZE_CACHE.clear()
    url = server(no_prompt_tokens=True, tokenize_tokens=3, finish_reason="abort")
    calls = []
    monkeypatch.setattr(client, "probe_tokenize",
                        lambda *args, **kwargs: calls.append(args) or 3)
    res = stream_chat_sync(url, "mock", [{"role": "user", "content": "hello"}],
                           max_tokens=4, temperature=0.0)
    assert not res.ok
    assert calls == []


def test_aborted_stream_stays_fail_closed():
    tl = _timeline(5)
    res = RunResult(ok=False, finish_reason="abort")
    res = _finalize(res, tl, tl.times[0], tl.times[-1], None)
    assert not res.ok
    assert res.token_source is None           # no aggregate may see it


# --------------------------------------------------------------------------- #
# report: weighted aggregate, end-to-end value, measurement, provenance
# --------------------------------------------------------------------------- #
def _rec(comp: int, wall_ms: float, **kw) -> dict:
    d = {"ok": True, "completion_tokens": comp, "decode_wall_ms": wall_ms,
         "ttft_ms": 5.0, "n_chunks": comp, "decode_tps": (comp - 1) / (wall_ms / 1000),
         "update_gaps_ms": [wall_ms / max(1, comp - 1)] * (comp - 1)}
    d.update(kw)
    return d


def test_category_row_token_weighted_not_median_of_rates():
    recs = [_rec(100, 5000.0), _rec(900, 1000.0)]   # 20 tok/s and 900 tok/s
    row = single_rows({"single_stream": {"code": recs}})[0]
    # (99 + 899) decode tokens over 6 s: same (tokens-1) definition as per-run.
    assert row["decode_weighted"] == pytest.approx(998.0 / 6.0)
    assert row["decode_med"] != pytest.approx(row["decode_weighted"])


def test_category_row_old_records_have_no_weighted_value():
    recs = [{"ok": True, "completion_tokens": 50, "ttft_ms": 5.0,
             "n_chunks": 50, "decode_tps": 100.0, "update_gaps_ms": []}]
    row = single_rows({"single_stream": {"code": recs}})[0]
    assert row["decode_weighted"] is None


def test_concurrency_rows_old_envelope_compat():
    results = {"concurrency": [
        {"level": 1, "ok": 5, "requests": 5, "aggregate_tps": 120.5,
         "ttft_ms": [1.0], "decode_tps": [120.0]}]}
    c = concurrency_rows(results)[0]
    assert c["end_to_end_tps"] == 120.5          # falls back to the old field
    assert c["aggregate_decode_tps"] is None


def test_build_measurement_counts_and_caveat():
    results = {"single_stream": {"code": [
        _rec(10, 100.0, token_source="server_usage"),
        _rec(10, 100.0, token_source="local_fallback")]}}
    m = build_measurement(results)
    assert m["timing"] == "client_http_stream"
    assert m["tokenization"] == "mixed"
    assert m["token_source_runs"] == {"server_usage": 1, "local_fallback": 1}
    assert m["comparability_caveat"]
    only_fb = build_measurement({"single_stream": {"code": [
        _rec(10, 100.0, token_source="local_fallback")]}})
    assert only_fb["tokenization"] == "local_fallback"


def test_build_measurement_accepts_server_tokenize():
    results = {"single_stream": {"code": [
        _rec(10, 100.0, token_source="server_tokenize")]}}
    measurement = build_measurement(results)
    assert measurement["tokenization"] == "server_tokenize"
    assert measurement["token_source_runs"] == {"server_tokenize": 1}


def test_build_measurement_counts_sweep_only_runs():
    """A --prefill-only run has no single_stream runs: its token sources must
    still be known instead of silently reporting `tokenization: unknown`."""
    results = {"prefill": [{"target_depth": 2000, "token_sources":
                            ["server_usage"] * 10}],
               "concurrency": [{"level": 1, "token_sources":
                                ["server_usage", "local_fallback"]}]}
    m = build_measurement(results)
    assert m["tokenization"] == "mixed"
    assert m["token_source_runs"] == {"server_usage": 11, "local_fallback": 1}


def test_prefill_sweep_serializes_token_sources_and_aligned_share(monkeypatch):
    """End-to-end from runner to measurement block, not handcrafted rows."""
    import asyncio
    from betterbench import runner
    from betterbench.client import RunResult
    from betterbench.config import Config

    async def capture(endpoint, model, msgs, **kw):
        r = RunResult(ok=True, category="prefill", prompt_id="pp",
                      ttft_ms=1.0, prompt_tokens=100, completion_tokens=1,
                      cached_tokens=75 if len(sent) == 1 else None)
        r.token_source = "server_usage"
        return r

    sent = []
    orig = capture

    async def counted(endpoint, model, msgs, **kw):
        sent.append(msgs)
        return await orig(endpoint, model, msgs, **kw)

    monkeypatch.setattr(runner, "stream_chat", counted)
    rows = asyncio.run(runner.prefill_sweep("http://x/v1", "m",
                       Config(prefill_depths=[200], prefill_runs=2,
                              prefill_warmup=0), log=lambda *a: None))
    assert rows[0]["token_sources"] == ["server_usage", "server_usage"]
    assert rows[0]["cached_share"] == [0.75]
    assert build_measurement({"prefill": rows})["tokenization"] == "server_usage"


def _envelope(**env_extra) -> dict:
    env = {"timestamp": "2026-12-28T00:00:00+01:00", "host": "h",
           "endpoint": "http://x/v1", "model": "m",
           "hardware_source": "client_local",
           "revision": "0" * 40,
           "corpus_hash": "a" * 64,
           "corpus_sources": ["corpus:chat"]}
    env.update(env_extra)
    return {"schema": 3, "betterbench_version": "x", "corpus_version": "1.0",
            "config": {}, "env": env,
            "measurement": {"timing": "client_http_stream",
                            "tokenization": "server_usage",
                            "comparability_caveat": "c"}}


def test_markdown_renders_measurement_and_hardware():
    md = render_markdown(_envelope())
    assert "**measurement**: `client_http_stream`" in md
    assert "client_local" in md


def test_provenance_warnings_on_null_revision_and_short_hash():
    assert provenance_warnings(_envelope()) == []
    w = provenance_warnings(_envelope(revision=None, corpus_hash="abcdef01"))
    assert len(w) == 2
    assert any("revision" in x for x in w)
    assert any("SHA-256" in x for x in w)
    md = render_markdown(_envelope(revision=None))
    assert "⚠️ provenance" in md


# --------------------------------------------------------------------------- #
# env: labels, revision, canonical corpus hash
# --------------------------------------------------------------------------- #
def test_fingerprint_labels_client_local():
    fp = fingerprint("http://x/v1", "m")
    assert fp["hardware_source"] == "client_local"
    assert "revision" in fp          # None outside a git checkout is fine


def test_corpus_content_hash_is_full_and_content_sensitive():
    p = Prompt(id="a", category="code", input_len_bucket="short",
               output_len_bucket="medium", max_tokens=64,
               messages=[{"role": "user", "content": "hello"}])
    h1 = corpus_content_hash({"code": [p]})
    assert len(h1) == 64 and all(c in "0123456789abcdef" for c in h1)
    p2 = Prompt(id="a", category="code", input_len_bucket="short",
                output_len_bucket="medium", max_tokens=64,
                messages=[{"role": "user", "content": "hello!"}])
    assert corpus_content_hash({"code": [p2]}) != h1
    assert corpus_content_hash({"code": [p]}) == h1     # deterministic


def _hash_corpus():
    return {"code": [Prompt(id="a", category="code", input_len_bucket="short",
                            output_len_bucket="short", max_tokens=64,
                            messages=[{"role": "user", "content": "hello"}])]}


def test_prefill_synthetic_descriptor_changes_fixture_hash():
    corpus = _hash_corpus()
    first = {"prefill": prefill_descriptor(Config(prefill_depths=[200]))}
    second = {"prefill": prefill_descriptor(Config(prefill_depths=[201]))}
    assert corpus_content_hash(corpus, first) == corpus_content_hash(corpus, first)
    assert corpus_content_hash(corpus, first) != corpus_content_hash(corpus, second)
    # No active synthetic descriptor retains the legacy corpus-only input.
    assert corpus_content_hash(corpus) == corpus_content_hash(corpus, None)


def test_multiturn_synthetic_descriptor_changes_fixture_hash():
    corpus = _hash_corpus()
    first = {"multiturn": multiturn_descriptor(
        Config(cache_seed_tokens=128, cache_turns=2, cache_sessions=1))}
    second = {"multiturn": multiturn_descriptor(
        Config(cache_seed_tokens=129, cache_turns=2, cache_sessions=1))}
    assert corpus_content_hash(corpus, first) == corpus_content_hash(corpus, first)
    assert corpus_content_hash(corpus, first) != corpus_content_hash(corpus, second)


def test_synthetic_hash_separates_cache_and_concurrency_workloads():
    from dataclasses import replace
    cfg = Config(run_single_stream=False, run_prefill=False, run_cache=True,
                 run_concurrency=True, concurrency_multiturn=True,
                 concurrency_levels=[1, 2], cache_sessions=2)
    first = cli._synthetic_hash_input(cfg)
    assert set(first) == {"multiturn", "concurrency_multiturn"}
    corpus = _hash_corpus()
    baseline = corpus_content_hash(corpus, first)
    changed_levels = cli._synthetic_hash_input(
        replace(cfg, concurrency_levels=[1, 3]))
    changed_sessions = cli._synthetic_hash_input(replace(cfg, cache_sessions=3))
    assert corpus_content_hash(corpus, changed_levels) != baseline
    assert corpus_content_hash(corpus, changed_sessions) != baseline


# --------------------------------------------------------------------------- #
# schema_check
# --------------------------------------------------------------------------- #
def test_validate_accepts_good_envelope():
    assert validate_results(_envelope()) == []


def test_validate_flags_missing_pieces():
    bad = _envelope()
    bad["single_stream"] = {"code": [_rec(10, 100.0)]}
    del bad["env"]["revision"]
    bad["env"]["revision"] = None
    bad["env"]["corpus_hash"] = "abc"
    del bad["measurement"]
    issues = validate_results(bad)
    assert any("revision" in i for i in issues)
    assert any("SHA-256" in i for i in issues)
    assert any("measurement" in i for i in issues)


def test_validate_allows_old_envelope_without_measurement():
    old = _envelope()
    old["schema"] = 1
    del old["measurement"]
    del old["env"]["revision"]
    del old["env"]["hardware_source"]
    old["env"]["corpus_hash"] = "abcdef01"
    issues = validate_results(old)
    # legacy gaps are warnings-as-issues but the envelope still parses;
    # nothing here may raise.
    assert isinstance(issues, list)


# --------------------------------------------------------------------------- #
# probes
# --------------------------------------------------------------------------- #
def test_probe_unreachable_is_false_not_raise():
    p = probe_endpoint("http://127.0.0.1:1/v1", timeout=0.3)
    assert p["alive"] is False
    assert p["models"] is None and p["health"] is None


def test_probe_falls_back_to_health_when_models_missing(server):
    # /v1/models 404s but origin /health answers: alive via the fallback.
    url = server(models_404=True, health_200=True)
    p = probe_endpoint(url, timeout=2.0)
    assert p["models"] == 404
    assert p["health"] == 200
    assert p["alive"] is True


# --------------------------------------------------------------------------- #
# CLI dry run against the mock (no GPU)
# --------------------------------------------------------------------------- #
def test_run_writes_measurement_and_provenance(server, tmp_path, monkeypatch,
                                               capsys):
    url = server(ttft_ms=2.0, itl_ms=1.0, tokens=8)
    out = tmp_path / "results.json"
    monkeypatch.setenv("BETTERBENCH_NO_UPDATE_CHECK", "1")
    cli.main(["run", "--endpoint", url, "--model", "mock", "--decode",
              "--passes", "2", "--warmup", "0", "--out", str(out),
              "--no-html"])
    results = json.loads(out.read_text())
    assert results["measurement"]["timing"] == "client_http_stream"
    assert results["measurement"]["tokenization"] == "server_usage"
    env = results["env"]
    assert env["hardware_source"] == "client_local"
    assert len(env["corpus_hash"]) == 64
    assert any(r.get("token_source") == "server_usage"
               for recs in results["single_stream"].values() for r in recs)
    issues = validate_results(results)
    # Revision requires a tracked git checkout; git archive test runs have no
    # .git, so env.git_revision() is honestly None there. Keep every other
    # check active; validate_results flags the missing revision, which is the
    # only acceptable issue in that environment.
    if git_revision() is None:
        assert issues and all("env.revision is null" in issue
                              for issue in issues), issues
        pytest.skip("no .git in archive test runs; revision unavailable")
    assert env.get("revision")                      # we run inside a git tree
    assert issues == []


def test_unknown_token_source_makes_tokenization_unknown():
    """An unrecorded token source next to known ones must not be headlined
    as 'mixed' (which overstates provenance tracking)."""
    results = {"prefill": [{"target_depth": 2000,
                            "token_sources": ["server_usage", "unknown"]}]}
    m = build_measurement(results)
    assert m["tokenization"] == "unknown"
    assert m["token_source_runs"] == {"server_usage": 1, "unknown": 1}


def test_corpus_temperature_override_reaches_stream_chat(monkeypatch):
    """basalt-bench-compatible fixtures need per-prompt temperature (0.6 for
    conv/prose, 0.0 for struct) even when the run config has one temperature."""
    import asyncio
    from betterbench import runner
    from betterbench.client import RunResult
    from betterbench.config import Config
    from betterbench.corpus import Prompt

    seen = []

    async def fake(endpoint, model, msgs, **kw):
        seen.append((kw["max_tokens"], kw["temperature"]))
        r = RunResult(ok=True, category="x", prompt_id="p", ttft_ms=1.0,
                      prompt_tokens=10, completion_tokens=1)
        r.token_source = "server_usage"
        return r

    monkeypatch.setattr(runner, "stream_chat", fake)
    prompts = [
        Prompt("c", "conv", "short", "medium", 1200, [{"role": "user", "content": "a"}], 0.6),
        Prompt("s", "struct", "short", "long", 8192, [{"role": "user", "content": "b"}], 0.0),
        Prompt("d", "default", "short", "short", 64, [{"role": "user", "content": "c"}]),
    ]
    asyncio.run(runner._one("http://x/v1", "m", prompts[0], Config(temperature=0.7),
                            __import__("random").Random()))
    asyncio.run(runner._one("http://x/v1", "m", prompts[1], Config(temperature=0.7),
                            __import__("random").Random()))
    asyncio.run(runner._one("http://x/v1", "m", prompts[2], Config(temperature=0.7),
                            __import__("random").Random()))
    assert seen == [(1200, 0.6), (8192, 0.0), (64, 0.7)]


def test_legacy_sweep_rows_without_token_sources_count_as_unknown():
    """Measured legacy rows without provenance must not disappear from the
    measurement block; they make the headline unknown."""
    results = {"single_stream": {"chat": [{"ok": True, "token_source": "server_usage"}]},
               "prefill": [{"target_depth": 8000, "prompt_tokens": [8000, 8000],
                            "pp_tps": [20, 20]}]}
    m = build_measurement(results)
    # Runs, not rows: two legacy prefill runs are two unknown runs.
    assert m["token_source_runs"].get("unknown") == 2
    assert m["tokenization"] == "unknown"


def test_legacy_concurrency_counts_ok_runs_and_ignores_empty_levels():
    results = {"concurrency": [{"level": 1, "ok": 48},
                               {"level": 2, "ok": 0}]}
    m = build_measurement(results)
    assert m["token_source_runs"].get("unknown") == 48
    assert m["tokenization"] == "unknown"


def test_fallback_runs_keep_chunk_tokens_in_weighted_decode():
    """local_fallback runs have no server completion_tokens; their chunk count
    is the token evidence and must stay in the token-weighted aggregate."""
    from betterbench.report import _category_row
    recs = [
        {"ok": True, "token_source": "local_fallback", "n_chunks": 100,
         "completion_tokens": None, "decode_wall_ms": 1000.0, "ttft_ms": 10.0},
        {"ok": True, "token_source": "server_usage", "completion_tokens": 100,
         "decode_wall_ms": 1000.0, "ttft_ms": 10.0},
    ]
    row = _category_row("chat", recs)
    # Same definition as per-run decode ((tokens-1)/wall): (99+99)/2 s = 99.0.
    assert row["decode_weighted"] == 99.0, row["decode_weighted"]


def test_paired_ab_uses_per_prompt_temperature(monkeypatch):
    """The A/B path must honour Prompt.temperature like _one() does."""
    import asyncio
    from betterbench import runner
    from betterbench.client import RunResult
    from betterbench.config import Config
    from betterbench.corpus import Prompt

    seen = []

    async def fake(endpoint, model, msgs, **kw):
        seen.append(kw["temperature"])
        r = RunResult(ok=True, category="x", prompt_id="p", ttft_ms=1.0,
                      prompt_tokens=10, completion_tokens=10,
                      decode_tps=10.0)
        r.token_source = "server_usage"
        return r

    monkeypatch.setattr(runner, "stream_chat", fake)
    corpus = {"conv": [Prompt("c", "conv", "short", "medium", 1200,
                              [{"role": "user", "content": "a"}], 0.6)],
              "struct": [Prompt("s", "struct", "short", "long", 8192,
                                [{"role": "user", "content": "b"}], 0.0)]}
    asyncio.run(runner.paired_ab("http://a/v1", "http://b/v1", "m", corpus,
                                 Config(temperature=0.7), log=lambda *a: None))
    assert seen == [0.6, 0.6, 0.0, 0.0] or set(seen) == {0.0, 0.6}, seen


def test_schema_path_points_at_loadable_schema():
    import json as _json
    from betterbench.schema_check import schema_path
    doc = _json.loads(schema_path().read_text())
    enum = doc["properties"]["measurement"]["properties"]["tokenization"]["enum"]
    assert "server_tokenize" in enum
    assert set(doc["properties"]["measurement"]["required"]) <= {
        "timing", "tokenization", "comparability_caveat"}


def test_schema3_requires_measurement_even_without_single_stream():
    from betterbench.schema_check import validate_results
    base = {"schema": 3, "betterbench_version": "26.12.2.2",
            "corpus_version": "1.0", "config": {},
            "env": {"endpoint": "http://x/v1", "model": "m",
                    "timestamp": "2026-12-28T00:00:00Z",
                    "host": "h", "hardware_source": "client_local",
                    "revision": "a" * 40, "corpus_hash": "b" * 64,
                    "corpus_sources": ["corpus:x"]}}
    prefill_only = {**base, "prefill": [{"target_depth": 2000}]}
    assert any("measurement block missing" in x for x in validate_results(prefill_only))
    with_m = {**prefill_only, "measurement": {"timing": "client_http_stream",
              "tokenization": "server_usage", "token_source_runs": {"server_usage": 1},
              "comparability_caveat": "caveat"}}
    assert validate_results(with_m) == []
    legacy = {"schema": 1, "corpus_version": "1.0", "prefill": [{"target_depth": 2000}]}
    assert not any("measurement block missing" in x for x in validate_results(legacy))
    upstream2 = {**base, "schema": 2, "prefill": [{"target_depth": 2000}]}
    upstream2["env"] = {**base["env"], "corpus_hash": "0123456789abcdef"}
    assert not any("measurement block missing" in x or "corpus_hash" in x
                   for x in validate_results(upstream2))


def test_run_result_records_per_prompt_temperature(monkeypatch):
    import asyncio
    from betterbench import runner
    from betterbench.client import RunResult
    from betterbench.config import Config
    from betterbench.corpus import Prompt

    async def fake(endpoint, model, msgs, **kw):
        return RunResult(ok=True, category="struct", prompt_id="s",
                         ttft_ms=1.0, prompt_tokens=10, completion_tokens=1)

    monkeypatch.setattr(runner, "stream_chat", fake)
    p = Prompt("s", "struct", "short", "long", 8192,
               [{"role": "user", "content": "b"}], 0.0)
    r = asyncio.run(runner._one("http://x/v1", "m", p, Config(temperature=0.6),
                                __import__("random").Random()))
    assert r.temperature == 0.0


def test_weighted_decode_eligibility_matches_per_run_definition():
    """A one-token run has no per-run decode rate; it must not enter the
    token-weighted aggregate either."""
    from betterbench.report import _category_row
    recs = [
        {"ok": True, "token_source": "server_usage", "completion_tokens": 1,
         "decode_wall_ms": 1000.0, "ttft_ms": 10.0},
        {"ok": True, "token_source": "server_usage", "completion_tokens": 101,
         "decode_wall_ms": 1000.0, "ttft_ms": 10.0},
    ]
    row = _category_row("chat", recs)
    assert row["decode_weighted"] == 100.0, row["decode_weighted"]


def test_cache_and_ab_provenance_are_counted():
    legacy_cache = {"cache": {"sessions": [{"turns": [
        {"prompt_tokens": 100}, {"prompt_tokens": 120}]}]}}
    m = build_measurement(legacy_cache)
    assert m["token_source_runs"].get("unknown") == 2
    assert m["tokenization"] == "unknown"
    known_cache = {"cache": {"sessions": [{"turns": [
        {"prompt_tokens": 100, "token_source": "server_usage"}]}]}}
    m2 = build_measurement(known_cache)
    assert m2["token_source_runs"] == {"server_usage": 1}
    assert m2["tokenization"] == "server_usage"
    legacy_ab = {"pairs": 3}
    assert build_measurement(legacy_ab)["token_source_runs"].get("unknown") == 6
    known_ab = {"pairs": 2, "token_sources": ["server_usage", "local_fallback"]}
    m3 = build_measurement(known_ab)
    assert m3["token_source_runs"] == {"server_usage": 1, "local_fallback": 1}
    assert m3["tokenization"] == "mixed"


def test_zero_token_usage_record_uses_chunk_count_like_client():
    """client.py computes per-run decode from `completion_tokens or n_chunks`;
    a server_usage record with 0 tokens but chunks must enter the weighted
    aggregate with that same definition."""
    from betterbench.report import _category_row
    recs = [{"ok": True, "token_source": "server_usage", "completion_tokens": 0,
             "n_chunks": 101, "decode_wall_ms": 1000.0, "ttft_ms": 10.0}]
    row = _category_row("chat", recs)
    assert row["decode_weighted"] == 100.0, row["decode_weighted"]


def test_git_revision_marks_dirty_tree():
    import subprocess
    from betterbench import env as env_mod
    real_run = subprocess.run

    def fake(cmd, **kw):
        class R: pass
        r = R(); r.stdout = ""; r.returncode = 0
        if "--show-toplevel" in cmd:
            from pathlib import Path as _P
            r.stdout = str(_P.cwd()) + "\n"
        elif "ls-files" in cmd:
            r.stdout = "betterbench/env.py\n"
        elif "rev-parse" in cmd:
            r.stdout = "a" * 40 + "\n"
        elif "status" in cmd:
            r.stdout = " M betterbench/report.py\n"
        return r

    env_mod.subprocess.run = fake
    try:
        assert env_mod.git_revision() == "a" * 40 + "-dirty"
    finally:
        env_mod.subprocess.run = real_run


def test_cache_turns_without_prompt_tokens_still_count_unknown():
    legacy = {"cache": {"sessions": [{"turns": [{"prompt_tokens": None},
                                                {"token_source": "server_usage"}]}]}}
    m = build_measurement(legacy)
    assert m["token_source_runs"].get("unknown") == 1
    assert m["token_source_runs"].get("server_usage") == 1
    assert m["tokenization"] == "unknown"


def test_paired_ab_provenance_counts_only_counted_pairs(monkeypatch):
    """Warmup and unpaired calls are not measurement runs: with warmup they
    must not inflate token_sources/temperatures beyond 2 per counted pair."""
    import asyncio
    from betterbench import runner
    from betterbench.client import RunResult
    from betterbench.config import Config
    from betterbench.corpus import Prompt

    async def fake(endpoint, model, msgs, **kw):
        r = RunResult(ok=True, category="x", prompt_id="p", ttft_ms=1.0,
                      prompt_tokens=10, completion_tokens=10, decode_tps=10.0,
                      update_gaps_ms=[10.0])
        r.token_source = "server_usage"
        return r

    monkeypatch.setattr(runner, "stream_chat", fake)
    corpus = {"conv": [Prompt("c", "conv", "short", "medium", 1200,
                              [{"role": "user", "content": "a"}], 0.6)]}
    ab = asyncio.run(runner.paired_ab("http://a/v1", "http://b/v1", "m", corpus,
                                      Config(temperature=0.7, warmup=2,
                                             ab_max_pairs=1, ab_min_pairs=1),
                                      log=lambda *a: None))
    assert ab["pairs"] == 1
    assert ab["token_sources"] == ["server_usage", "server_usage"]
    assert ab["temperatures"] == [0.6, 0.6]


def test_temperature_overrides_exclude_inherited_run_temperature():
    from betterbench.report import temperature_overrides
    results = {"single_stream": {"conv": [{"temperature": 0.6}],
                                 "struct": [{"temperature": 0.0}]}}
    assert temperature_overrides(results, {"temperature": 0.6}) == [0.0]
    assert temperature_overrides(results, {"greedy": True}) == [0.6]


def test_greedy_run_overrides_per_prompt_temperature(monkeypatch):
    import asyncio
    from betterbench import runner
    from betterbench.client import RunResult
    from betterbench.config import Config
    from betterbench.corpus import Prompt

    seen = []

    async def fake(endpoint, model, msgs, **kw):
        seen.append(kw["temperature"])
        return RunResult(ok=True, category="conv", prompt_id="c",
                         ttft_ms=1.0, prompt_tokens=10, completion_tokens=1)

    monkeypatch.setattr(runner, "stream_chat", fake)
    p = Prompt("c", "conv", "short", "medium", 1200,
               [{"role": "user", "content": "a"}], 0.6)
    asyncio.run(runner._one("http://x/v1", "m", p, Config(greedy=True),
                            __import__("random").Random()))
    assert seen == [0.0]


def test_schema_json_conditional_gen3_and_enum_equality():
    import json as _json
    from betterbench.schema_check import schema_path
    doc = _json.loads(schema_path().read_text())
    enum = doc["properties"]["measurement"]["properties"]["tokenization"]["enum"]
    assert set(enum) == {"server_usage", "server_tokenize", "local_fallback",
                         "mixed", "unknown"}
    assert "pattern" not in doc["properties"]["env"]["properties"]["corpus_hash"] \
        or "anyOf" in doc["properties"]["env"]["properties"]["corpus_hash"]
    assert "allOf" in doc


def test_invalid_usage_counts_never_reach_aggregates():
    """Bool/string usage counts fall back to chunk counts in every aggregate
    path (no phantom 1-token run, no crash)."""
    from betterbench.report import _category_row, cache_hits_by_phase
    recs = [
        {"ok": True, "token_source": "local_fallback", "completion_tokens": True,
         "n_chunks": 101, "decode_wall_ms": 1000.0},
        {"ok": True, "token_source": "local_fallback", "completion_tokens": "85",
         "n_chunks": 101, "decode_wall_ms": 1000.0},
    ]
    row = _category_row("chat", recs)
    assert row["decode_weighted"] == 100.0, row["decode_weighted"]
    assert row["tokens"] == 202
    mt = {"concurrency": [{"level": 2, "replay_ttft_ms": [10.0],
                           "seed_cached_tokens": [500],
                           "cached_tokens": [900, 900]}]}
    assert cache_hits_by_phase(mt)["concurrency"] == 1


def test_reasoning_only_run_counts_as_never_answered():
    from betterbench.report import reasoning_rows
    recs = [{"ok": True, "reasoning_source": "channel",
             "reasoning_tokens_est": 300, "answer_tokens_est": 0,
             "ttfa_ms": None, "truncated_in_reasoning": False}]
    row = reasoning_rows({"single_stream": {"chat": recs}})[0]
    assert row["never_answered"] == 1


def test_run_gaps_ms_ignores_invalid_usage_counts():
    from betterbench.report import run_gaps_ms
    assert run_gaps_ms({"itl_ms": [10.0], "completion_tokens": "85",
                        "n_chunks": 17}) == [10.0]
    assert run_gaps_ms({"itl_ms": [10.0], "completion_tokens": True,
                        "n_chunks": 17}) == [10.0]
    assert run_gaps_ms({"itl_ms": [10.0], "completion_tokens": 85,
                        "n_chunks": 17}) == [50.0]


# --------------------------------------------------------------------------- #
# B4a: raw server timings capture (passthrough, no normalization)
# --------------------------------------------------------------------------- #

def test_stream_chat_sync_captures_raw_timings(server):
    """Raw timings dict is passed through unchanged (no whitelist/rename/math)."""
    timings = {
        "predicted_ms": 1234.5,
        "decode_windows": 7,
        "prompt_per_second": 4321.0,
        "draft_n": 40,
        "draft_n_accepted": 30,
        "draft_acceptance_rate": 0.75,
        "unexpected_future_field": {"nested": [1, 2, 3]},
    }
    url = server(tokens=8, timings=timings)
    res = stream_chat_sync(url, "mock", [{"role": "user", "content": "hi"}],
                           max_tokens=8, temperature=0.0)
    assert res.ok
    assert res.timings == timings
    assert res.timings is not timings  # serialized/transport copy, not same object
    assert res.timings["unexpected_future_field"] == {"nested": [1, 2, 3]}
    d = res.as_dict()
    assert d["timings"] == timings


def test_stream_chat_sync_timings_missing_is_none(server):
    """Missing timings keeps RunResult.timings as None without crashing."""
    url = server(tokens=8)
    res = stream_chat_sync(url, "mock", [{"role": "user", "content": "hi"}],
                           max_tokens=8, temperature=0.0)
    assert res.ok
    assert res.timings is None
    assert res.as_dict()["timings"] is None

def test_stream_chat_sync_timings_multi_chunk_preserves_early_fields(server):
    """Multi-chunk timings are merged field-wise; early fields survive later chunks."""
    url = server(tokens=8,
                 timings_by_chunk={1: {"prompt_ms": 10.0, "prompt_per_second": 100.0}},
                 timings={"predicted_ms": 42.0, "decode_windows": 3})
    res = stream_chat_sync(url, "mock", [{"role": "user", "content": "hi"}],
                           max_tokens=8, temperature=0.0)
    assert res.ok
    assert res.timings["prompt_ms"] == 10.0
    assert res.timings["prompt_per_second"] == 100.0
    assert res.timings["predicted_ms"] == 42.0
    assert res.timings["decode_windows"] == 3


def test_stream_chat_sync_timings_later_chunk_overrides_field(server):
    """A later chunk wins per field (field-wise merge, not whole-dict replace)."""
    url = server(tokens=8,
                 timings_by_chunk={1: {"prompt_ms": 10.0, "predicted_ms": 1.0}},
                 timings={"prompt_ms": 99.0})
    res = stream_chat_sync(url, "mock", [{"role": "user", "content": "hi"}],
                           max_tokens=8, temperature=0.0)
    assert res.ok
    assert res.timings["prompt_ms"] == 99.0
    assert res.timings["predicted_ms"] == 1.0


def test_stream_chat_sync_timings_explicit_none_does_not_delete(server):
    """An explicit None in a later chunk must not delete an existing field."""
    url = server(tokens=8,
                 timings_by_chunk={1: {"prompt_ms": 10.0, "prompt_per_second": 100.0}},
                 timings={"prompt_ms": None, "predicted_ms": 5.0})
    res = stream_chat_sync(url, "mock", [{"role": "user", "content": "hi"}],
                           max_tokens=8, temperature=0.0)
    assert res.ok
    assert res.timings["prompt_ms"] == 10.0
    assert res.timings["prompt_per_second"] == 100.0
    assert res.timings["predicted_ms"] == 5.0


def test_stream_chat_sync_timings_preserved_on_sse_error(server):
    """SSE error after a timings chunk keeps already-seen timings on the error result."""
    url = server(tokens=8,
                 timings_by_chunk={1: {"prompt_ms": 10.0, "predicted_ms": 42.0}},
                 sse_error_after_chunks=1)
    res = stream_chat_sync(url, "mock", [{"role": "user", "content": "hi"}],
                           max_tokens=8, temperature=0.0, timeout=10.0)
    assert not res.ok
    assert res.error is not None
    assert "SSE error event" in res.error
    assert res.timings == {"prompt_ms": 10.0, "predicted_ms": 42.0}
    assert res.as_dict()["timings"] == {"prompt_ms": 10.0, "predicted_ms": 42.0}
    assert res.wall_ms is not None and res.wall_ms > 0
    assert res.n_chunks >= 1


def test_stream_chat_sync_timings_preserved_on_exception(server):
    """Abrupt connection abort after a timings chunk keeps timings on the error result."""
    url = server(tokens=8,
                 timings_by_chunk={1: {"prompt_ms": 10.0, "predicted_ms": 42.0}},
                 abort_after_chunks=1)
    res = stream_chat_sync(url, "mock", [{"role": "user", "content": "hi"}],
                           max_tokens=8, temperature=0.0, timeout=10.0)
    assert not res.ok
    assert res.error is not None
    assert res.timings == {"prompt_ms": 10.0, "predicted_ms": 42.0}

def test_stream_chat_sync_merges_partial_timings_chunks(server):
    """Spec A: field-wise merge, last non-None wins, unknown nested field preserved."""
    url = server(tokens=8,
                 timings_by_chunk={
                     1: {"prompt_ms": 12.5, "prompt_per_second": 4000.0,
                         "unexpected_future_field": {"nested": [1, 2]}},
                     2: {"predicted_ms": 42.0, "decode_windows": 3},
                 },
                 timings={"predicted_ms": 77.0, "prompt_ms": None})
    res = stream_chat_sync(url, "mock", [{"role": "user", "content": "hi"}],
                           max_tokens=8, temperature=0.0)
    assert res.ok
    assert res.timings["prompt_ms"] == 12.5          # None did not overwrite
    assert res.timings["prompt_per_second"] == 4000.0
    assert res.timings["predicted_ms"] == 77.0        # last non-None wins
    assert res.timings["decode_windows"] == 3
    assert res.timings["unexpected_future_field"] == {"nested": [1, 2]}
    assert res.as_dict()["timings"] == res.timings


def test_stream_chat_sync_timings_null_and_nondict_keep_earlier(server):
    """Spec A: null/non-dict timings are ignored; earlier dict stays unchanged."""
    url = server(tokens=8,
                 timings_by_chunk={1: {"prompt_ms": 10.0},
                                   2: None, 3: [1, 2], 4: "x"})
    res = stream_chat_sync(url, "mock", [{"role": "user", "content": "hi"}],
                           max_tokens=8, temperature=0.0)
    assert res.ok
    assert res.timings == {"prompt_ms": 10.0}
    # Only non-dicts ever seen -> timings stays None.
    url2 = server(tokens=8, timings_by_chunk={1: None, 2: [1, 2], 3: "x"})
    res2 = stream_chat_sync(url2, "mock", [{"role": "user", "content": "hi"}],
                            max_tokens=8, temperature=0.0)
    assert res2.ok
    assert res2.timings is None


def test_stream_chat_sync_timings_container_replace(server):
    """Spec A: nested dict/list are replaced as whole values (no deep merge/concat)."""
    url = server(tokens=8,
                 timings_by_chunk={1: {"unexpected_future_field": {"nested": [1, 2]},
                                       "samples": [1, 2]}},
                 timings={"unexpected_future_field": {"v": 2}, "samples": [9]})
    res = stream_chat_sync(url, "mock", [{"role": "user", "content": "hi"}],
                           max_tokens=8, temperature=0.0)
    assert res.ok
    assert res.timings["unexpected_future_field"] == {"v": 2}
    assert res.timings["samples"] == [9]


def test_http_error_without_chunks_has_no_timings(server):
    """Spec B-Schutz: HTTP error before first chunk -> no timings, no crash."""
    url = server(tokens=8, api_key="secret")
    res = stream_chat_sync(url, "mock", [{"role": "user", "content": "hi"}],
                           max_tokens=8, temperature=0.0, timeout=10.0)
    assert not res.ok
    assert "HTTP 401" in (res.error or "")
    assert res.timings is None


# --------------------------------------------------------------------------- #
# G1-Auflagen (Glimmer/Hy41): Semantik fest gepinnt + Negativfaelle
# --------------------------------------------------------------------------- #

def test_stream_chat_sync_timings_zero_overrides_earlier_contract(server):
    """G1/Spec A contract: last non-None wins per field, including 0/0.0/False."""
    url = server(tokens=8,
                 timings_by_chunk={1: {"predicted_ms": 42.0, "decode_windows": 3,
                                       "prompt_ms": 9.0}},
                 timings={"predicted_ms": 0.0, "decode_windows": 0,
                          "draft_n_accepted": False})
    res = stream_chat_sync(url, "mock", [{"role": "user", "content": "hi"}],
                           max_tokens=8, temperature=0.0)
    assert res.ok
    # 0/0.0/False are valid non-None values and must override (no falsy-filter).
    assert res.timings["predicted_ms"] == 0.0
    assert res.timings["decode_windows"] == 0
    assert res.timings["draft_n_accepted"] is False
    # untouched earlier field survives
    assert res.timings["prompt_ms"] == 9.0


def test_stream_chat_sync_timings_empty_dict_is_noop(server):
    """G1/Spec A: an empty timings dict carries no fields and must not delete existing ones."""
    url = server(tokens=8,
                 timings_by_chunk={1: {"prompt_ms": 10.0, "predicted_ms": 1.0}},
                 timings={})
    res = stream_chat_sync(url, "mock", [{"role": "user", "content": "hi"}],
                           max_tokens=8, temperature=0.0)
    assert res.ok
    assert res.timings == {"prompt_ms": 10.0, "predicted_ms": 1.0}


def test_stream_chat_sync_missing_done_no_timings_is_none(server):
    """M04 pin update: EOF without [DONE] is malformed/incomplete, timings stay None."""
    url = server(tokens=8, no_done=True)
    res = stream_chat_sync(url, "mock", [{"role": "user", "content": "hi"}],
                           max_tokens=8, temperature=0.0, timeout=10.0)
    assert not res.ok
    assert res.terminal_status == "protocol_error"
    assert res.partial is True
    assert "missing [DONE]" in (res.error or "")
    assert res.timings is None
    assert res.as_dict()["timings"] is None


def test_stream_chat_sync_missing_done_preserves_seen_timings(server):
    """M04 pin update: EOF without [DONE] is incomplete but keeps seen timings."""
    url = server(tokens=8,
                 timings_by_chunk={1: {"prompt_ms": 7.0, "predicted_ms": 3.0}},
                 no_done=True)
    res = stream_chat_sync(url, "mock", [{"role": "user", "content": "hi"}],
                           max_tokens=8, temperature=0.0, timeout=10.0)
    assert not res.ok
    assert res.terminal_status == "protocol_error"
    assert res.partial is True
    # Real seen timings must survive EOF-without-DONE; no fields invented.
    assert res.timings == {"prompt_ms": 7.0, "predicted_ms": 3.0}
    assert set(res.timings.keys()) == {"prompt_ms", "predicted_ms"}


def _run_single_sse_json_test(payload_chunks):
    """Serve one SSE stream with arbitrary JSON chunks; return stream_chat_sync result."""
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            self.rfile.read(length)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for obj in payload_chunks:
                self.wfile.write(
                    ("data: " + json.dumps(obj) + "\n\n").encode("utf-8"))
                self.wfile.flush()
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

        def log_message(self, *args):
            pass

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        base = f"http://127.0.0.1:{srv.server_address[1]}/v1"
        return stream_chat_sync(
            base, "mock", [{"role": "user", "content": "hi"}],
            max_tokens=8, temperature=0.0, timeout=10.0)
    finally:
        srv.shutdown()
        srv.server_close()
        t.join(timeout=5)


def test_stream_chat_sync_sse_error_with_timings_same_chunk_preserves_timings():
    """Glimmer edge: error and timings in the SAME SSE chunk."""
    res = _run_single_sse_json_test([{
        "choices": [{"delta": {"content": "hi"}, "finish_reason": None}],
        "timings": {"prompt_ms": 12.5, "predicted_ms": 4.0},
        "error": {"type": "server_error", "message": "boom same chunk"},
    }])
    assert not res.ok
    assert "SSE error event" in (res.error or "")
    assert "boom same chunk" in res.error
    # Code semantics (client.py): timings are merged before the error return.
    assert res.timings == {"prompt_ms": 12.5, "predicted_ms": 4.0}
    assert res.as_dict()["timings"] == {"prompt_ms": 12.5, "predicted_ms": 4.0}


def test_stream_chat_sync_sse_error_without_timings_is_none():
    """Glimmer edge: SSE error without any timings field -> honest None."""
    res = _run_single_sse_json_test([{
        "error": {"type": "server_error", "message": "boom no timings"},
    }])
    assert not res.ok
    assert "SSE error event" in (res.error or "")
    assert res.timings is None
    assert res.as_dict()["timings"] is None


def test_stream_chat_sync_multi_chunk_no_done_merges_last_non_none(server):
    """M04 pin update: timings merge stays, but missing [DONE] is incomplete."""
    url = server(
        tokens=4,
        no_done=True,
        timings_by_chunk={
            1: {"prompt_ms": 5.0, "predicted_ms": 1.0, "decode_windows": 2},
            2: {"prompt_ms": None, "predicted_ms": 7.0, "decode_windows": 0},
        },
    )
    res = stream_chat_sync(url, "mock", [{"role": "user", "content": "hi"}],
                           max_tokens=4, temperature=0.0, timeout=10.0)
    assert not res.ok
    assert res.terminal_status == "protocol_error"
    # Later non-None wins (including 0); explicit None does not delete.
    assert res.timings == {
        "prompt_ms": 5.0,
        "predicted_ms": 7.0,
        "decode_windows": 0,
    }


def test_stream_chat_sync_broken_stream_no_timings_is_none(server):
    """G1/Auflage 2+3: broken/aborted stream with no timings -> honest None."""
    url = server(tokens=8, abort_after_chunks=1)
    res = stream_chat_sync(url, "mock", [{"role": "user", "content": "hi"}],
                           max_tokens=8, temperature=0.0, timeout=10.0)
    assert not res.ok
    assert res.error is not None
    assert res.timings is None


def test_stream_chat_sync_hang_timeout_preserves_timings(server):
    """G1/Auflage 2+3: non-terminating stream (timeout) keeps already-seen timings."""
    url = server(tokens=8,
                 timings_by_chunk={1: {"prompt_ms": 10.0, "predicted_ms": 42.0}},
                 hang_after_chunks=1, hang_s=2.0)
    res = stream_chat_sync(url, "mock", [{"role": "user", "content": "hi"}],
                           max_tokens=8, temperature=0.0, timeout=0.5)
    assert not res.ok
    assert res.error is not None
    assert res.timings == {"prompt_ms": 10.0, "predicted_ms": 42.0}


def test_stream_chat_sync_hang_timeout_no_timings_is_none(server):
    """G1/Auflage 2+3: non-terminating stream with no timings -> honest None, no invention."""
    url = server(tokens=8, hang_after_chunks=1, hang_s=2.0)
    res = stream_chat_sync(url, "mock", [{"role": "user", "content": "hi"}],
                           max_tokens=8, temperature=0.0, timeout=0.5)
    assert not res.ok
    assert res.terminal_status == "timeout"
    assert res.partial is True and res.partial_updates >= 1
    assert res.error is not None
    assert res.timings is None


def test_stream_tool_only_is_semantic_without_answer_text(server):
    url = server(tokens=4, tool_only=True)
    res = stream_chat_sync(url, "mock", [{"role": "user", "content": "hi"}],
                           max_tokens=4, temperature=0.0, timeout=10.0)
    assert res.ok and res.terminal_status == "ok" and res.completed is True
    assert res.tool_only is True
    assert res.tool_call_chunks == 4
    assert res.tool_calls == [{"id": "call_1", "name": "lookup",
                               "argument_chars": 9}]
    assert res.answer_chars == 0 and res.reasoning_source == "none"
    assert res.ttft_ms is not None and res.ttft_ms > 0


def test_stream_length_is_generated_work_not_completed(server):
    url = server(tokens=4, finish_reason="length")
    res = stream_chat_sync(url, "mock", [{"role": "user", "content": "hi"}],
                           max_tokens=4, temperature=0.0, timeout=10.0)
    assert res.ok and res.terminal_status == "length"
    assert res.completed is False and res.partial is False


def test_stream_abort_timeout_malformed_error_statuses(server):
    abort = stream_chat_sync(server(tokens=4, finish_reason="abort"), "mock",
                             [{"role": "user", "content": "hi"}], max_tokens=4,
                             temperature=0.0, timeout=10.0)
    assert not abort.ok and abort.terminal_status == "cancelled"
    assert abort.partial is True and abort.partial_updates >= 1
    malformed = stream_chat_sync(server(tokens=4, malformed_eof=True), "mock",
                                 [{"role": "user", "content": "hi"}], max_tokens=4,
                                 temperature=0.0, timeout=10.0)
    assert not malformed.ok and malformed.terminal_status == "protocol_error"
    assert malformed.partial is True and malformed.partial_updates >= 1
    assert "malformed EOF" in (malformed.error or "")
    sse = stream_chat_sync(server(tokens=4, sse_error_after_chunks=1), "mock",
                           [{"role": "user", "content": "hi"}], max_tokens=4,
                           temperature=0.0, timeout=10.0)
    assert not sse.ok and sse.terminal_status == "protocol_error"
    assert sse.partial is True
    http = stream_chat_sync(server(http_error_status=500,
                                   http_error_body="upstream boom\nBearer secret-123"),
                            "mock", [{"role": "user", "content": "hi"}],
                            max_tokens=4, temperature=0.0, timeout=10.0)
    assert not http.ok and http.terminal_status == "transport_error"
    assert "HTTP 500" in http.error and "upstream boom" in http.error
    assert "secret-123" not in http.error and "\n" not in http.error
    assert http.events[-1]["kind"] == "end"


def _make_adapter():
    from betterbench.server_adapter import SCHEMA_ID
    return {
        "schema": SCHEMA_ID,
        "captured_at": "2026-12-30T14:30:00Z",
        "cell": {"id": "ex4-buf-rc1M", "arm": "A1", "tool": "betterbench"},
        "host": {"name": "P16", "bdf_host": ["0000:01:00.0"], "egpu_link": "thunderbolt4"},
        "guest": {"os": "Linux", "kernel": "6.8.0", "cpu": "AMD", "ram_gib": 128},
        "gpus": [{"index": 0, "name": "RTX PRO 6000 Blackwell", "uuid": "GPU-1234",
                  "bdf_guest": "0000:01:00.0", "bdf_host": "0000:01:00.0",
                  "vram_gib": 96, "driver": "620.70", "cuda": "13.5",
                  "power_limit_w": 600, "power_limit_source": "nvidia-smi",
                  "pcie": {"current": "5.0 x16", "max": "5.0 x16"},
                  "sampler": {"n": 312,
                              "power_draw_w": {"mean": 412.3, "max": 589.1},
                              "sm_mhz": {"mean": 1980, "peak": 2437},
                              "mem_mhz": {"mean": 2619, "peak": 2619}}}],
        "warm": {"verified": True,
                 "arc_gib": {"pre": 2.1, "post_warmup": 39.0},
                 "pagecache_gib": {"pre": 1.2, "post_warmup": 41.5},
                 "predicate": "arc_post>=arc_pre and pagecache_post>=pagecache_pre and warmup>=2"},
        "engine": {"binary_path": "/usr/local/bin/basalt", "binary_sha256": "a" * 64,
                   "binary_version": "0.1.0", "build_commit": "abc1234",
                   "pack_path": "/models/qwen4.pack", "pack_sha256": "b" * 64,
                   "quant": "NVFP4", "kv": "fp16", "load_s": 125.0,
                   "placement": {"gpu0_gib": 61.2, "ram_gib": 34.1, "file_gib": 12.0, "source": "serve-load-log"},
                   "engine_args": "--gpu 0 --ctx 4096 --model /models/qwen4.pack"},
        "engine_fields": {},
        "missing": [],
    }


def _make_decode_results():
    return {
        "schema": 3,
        "env": {"timestamp": "2026-12-30T14:30:00Z", "model": "Qwen4-35B-A3B", "revision": "bb-rev"},
        "single_stream": {
            "conv": [{"ok": True, "timings": {"predicted_n": 100, "predicted_ms": 1000.0,
                     "draft_n": 40, "draft_n_accepted": 30, "decode_windows": 20}}],
            "struct": [{"ok": True, "timings": {"predicted_n": 100, "predicted_ms": 2000.0,
                       "draft_n": 10, "draft_n_accepted": 5, "decode_windows": 5}}],
            "prose": [{"ok": True, "timings": {"predicted_n": 200, "predicted_ms": 1000.0,
                      "draft_n": 20, "draft_n_accepted": 0, "decode_windows": 10}}],
        },
    }


def test_prefill_sweep_wires_cold_first_timings(monkeypatch):
    """Spec T1: cold_first.timings aus c0.timings 1:1, kein row.timings, Mapper exportiert."""
    import asyncio
    from betterbench import runner
    from betterbench.client import RunResult
    from betterbench.config import Config
    from betterbench.server_adapter import map_community_row

    timings = {"prompt_per_second": 8000.0, "cache_n": 0, "prompt_ms": 2000.0,
               "unexpected_future_field": {"nested": [1, 2]}}

    async def fake(endpoint, model, msgs, **kw):
        return RunResult(ok=True, category="prefill", prompt_id="pp",
                         ttft_ms=10.0, prompt_tokens=16000, completion_tokens=1,
                         pp_tps=7777.0, token_source="server_usage", timings=dict(timings))

    monkeypatch.setattr(runner, "stream_chat", fake)
    rows = asyncio.run(runner.prefill_sweep("http://x/v1", "m",
                       Config(prefill_depths=[16000, 64000], prefill_runs=1,
                              prefill_warmup=0, max_model_len=70000),
                       log=lambda *a: None))
    assert len(rows) == 2
    for row in rows:
        assert "timings" not in row
        assert row["cold_first"]["timings"] == timings
        assert row["cold_first"]["timings"] is not timings
    results = _make_decode_results()
    results["prefill"] = json.loads(json.dumps(rows))
    out = map_community_row(results, _make_adapter(), submitter="tester")
    assert out["row"]["prefill_16k_tps"] == 8000.0
    assert out["row"]["prefill_64k_tps"] == 8000.0
    assert out["can_export"] is True


def test_prefill_sweep_without_timings_refuses_export(monkeypatch):
    """Spec T2: kein timings -> kein cold_first.timings-Key, Mapper-Refusal wie heute."""
    import asyncio
    from betterbench import runner
    from betterbench.client import RunResult
    from betterbench.config import Config
    from betterbench.server_adapter import map_community_row

    async def fake(endpoint, model, msgs, **kw):
        return RunResult(ok=True, category="prefill", prompt_id="pp",
                         ttft_ms=10.0, prompt_tokens=16000, completion_tokens=1,
                         pp_tps=7777.0, token_source="server_usage", timings=None)

    monkeypatch.setattr(runner, "stream_chat", fake)
    rows = asyncio.run(runner.prefill_sweep("http://x/v1", "m",
                       Config(prefill_depths=[16000], prefill_runs=1,
                              prefill_warmup=0, max_model_len=70000),
                       log=lambda *a: None))
    assert "timings" not in rows[0]["cold_first"]
    assert "timings" not in rows[0]
    results = _make_decode_results()
    results["prefill"] = json.loads(json.dumps(rows))
    out = map_community_row(results, _make_adapter(), submitter="tester")
    assert out["can_export"] is False
    for key in ("prefill_16k_tps", "prefill_64k_tps"):
        assert key in out["missing_required"]
        assert key not in out["row"]
    assert any("engine timings not recorded" in r for r in out["refusals"])
    assert any("not substitutable" in r for r in out["refusals"])


def test_prefill_sweep_mixed_timings_series(monkeypatch):
    """Spec T3: (a) erster Pass ohne timings -> Refusal; (b) erster mit, spaetere None -> erster bleibt."""
    import asyncio
    from betterbench import runner
    from betterbench.client import RunResult
    from betterbench.config import Config
    from betterbench.server_adapter import map_community_row

    seq_a = iter([None,
                  {"prompt_per_second": 9000.0, "cache_n": 0},
                  {"prompt_per_second": 9001.0, "cache_n": 0}])

    async def fake_a(endpoint, model, msgs, **kw):
        return RunResult(ok=True, category="prefill", prompt_id="pp",
                         ttft_ms=10.0, prompt_tokens=16000, completion_tokens=1,
                         pp_tps=7777.0, token_source="server_usage", timings=next(seq_a))

    monkeypatch.setattr(runner, "stream_chat", fake_a)
    rows_a = asyncio.run(runner.prefill_sweep("http://x/v1", "m",
                         Config(prefill_depths=[16000], prefill_runs=2,
                                prefill_warmup=1, max_model_len=70000),
                         log=lambda *a: None))
    assert "timings" not in rows_a[0]["cold_first"]
    results = _make_decode_results()
    results["prefill"] = rows_a
    out_a = map_community_row(results, _make_adapter(), submitter="tester")
    assert out_a["can_export"] is False
    assert any("engine timings not recorded" in r for r in out_a["refusals"])

    first = {"prompt_per_second": 8000.0, "cache_n": 0}
    seq_b = iter([dict(first), None, {"prompt_per_second": 9999.0, "cache_n": 0}])

    async def fake_b(endpoint, model, msgs, **kw):
        return RunResult(ok=True, category="prefill", prompt_id="pp",
                         ttft_ms=10.0, prompt_tokens=16000, completion_tokens=1,
                         pp_tps=7777.0, token_source="server_usage", timings=next(seq_b))

    monkeypatch.setattr(runner, "stream_chat", fake_b)
    rows_b = asyncio.run(runner.prefill_sweep("http://x/v1", "m",
                         Config(prefill_depths=[16000], prefill_runs=2,
                                prefill_warmup=1, max_model_len=70000),
                         log=lambda *a: None))
    assert rows_b[0]["cold_first"]["timings"] == first
    assert rows_b[0]["cold_first"]["timings"] != {"prompt_per_second": 9999.0, "cache_n": 0}
    results_b = _make_decode_results()
    results_b["prefill"] = rows_b
    out_b = map_community_row(results_b, _make_adapter(), submitter="tester")
    assert out_b["row"].get("prefill_16k_tps") == 8000.0


def test_prefill_sweep_passes_unknown_timings_raw(monkeypatch):
    """Spec T4: unbekannte/verschachtelte Felder 1:1, kein Key-Verlust, keine Client-Felder."""
    import asyncio
    from betterbench import runner
    from betterbench.client import RunResult
    from betterbench.config import Config

    timings = {"prompt_per_second": 8000.0, "cache_n": 0, "prompt_ms": 12.5,
               "unexpected_future_field": {"nested": [1, 2]}}

    async def fake(endpoint, model, msgs, **kw):
        return RunResult(ok=True, category="prefill", prompt_id="pp",
                         ttft_ms=10.0, prompt_tokens=16000, completion_tokens=1,
                         pp_tps=7777.0, token_source="server_usage", timings=dict(timings))

    monkeypatch.setattr(runner, "stream_chat", fake)
    rows = asyncio.run(runner.prefill_sweep("http://x/v1", "m",
                       Config(prefill_depths=[16000], prefill_runs=1,
                              prefill_warmup=0, max_model_len=70000),
                       log=lambda *a: None))
    got = rows[0]["cold_first"]["timings"]
    assert got == timings
    assert got["unexpected_future_field"] == {"nested": [1, 2]}
    for k in ("pp_tps", "ttft_ms", "wall_ms", "cached_share"):
        assert k not in got

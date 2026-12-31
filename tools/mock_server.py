"""A tiny, stdlib-only mock OpenAI-compatible streaming server for validating
BetterBench's timing accuracy — no GPU, no model, no extra deps.

Streams `n` tokens with a fixed TTFT and a fixed inter-token delay, and reports
usage in the final chunk. Used by the harness self-test (tools/self_test.py).

Run:  python tools/mock_server.py --port 8099 --ttft-ms 40 --itl-ms 10
Then: betterbench run --endpoint http://127.0.0.1:8099/v1 --model mock ...
"""
from __future__ import annotations

import argparse
import json
import socket
import struct
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def make_handler(ttft_ms: float, itl_ms: float, tokens: int, max_ctx: int = 0, *,
                 tokens_per_chunk: int = 1, stall_every: int = 0,
                 stall_ms: float = 0.0, usage_extra_tokens: int = 0,
                 no_usage: bool = False, reasoning: str = "off",
                 reasoning_tokens: int = 0, finish_reason: str = "stop",
                 api_key: str | None = None, burst: int = 1,
                 prefix_cache: bool = False, models_404: bool = False,
                 health_200: bool = False, no_prompt_tokens: bool = False,
                 count_tokens: int | None = None,
                 tokenize_tokens: int | None = None,
                 tokenize_field: str = "tokens",
                 tokenize_content_only: bool = False,
                 timings: dict | None = None,
                 timings_by_chunk: dict[int, dict] | None = None,
                 sse_error_after_chunks: int = 0,
                 abort_after_chunks: int = 0,
                 timings_tokens: bool = False,
                 timings_prefix_reuse: bool = False,
                 timings_cache_n: int | None = None,
                 timings_prompt_n: int | None = None,
                 timings_prefill_tps: float | None = None,
                 no_done: bool = False,
                 emit_role: bool = False,
                 tool_only: bool = False,
                 malformed_eof: bool = False,
                 http_error_status: int = 0,
                 http_error_body: str = "upstream error",
                 hang_after_chunks: int = 0,
                 hang_s: float = 0.0,
                 kv_used_tokens: int | None = None,
                 kv_capacity_tokens: int | None = None,
                 kv_refused: dict | int | None = None,
                 preempted: int | None = None,
                 preemptions: int | None = None,
                 expert_total: int | None = None,
                 expert_resident_bytes: int | None = None,
                 expert_lookups: dict | None = None,
                 vram_parts: dict | None = None,
                 expert_slots: int | None = None,
                 context_limited: bool | None = None,
                 elastic_kv_ceiling: int | None = None,
                 metrics_json_unavailable: bool = False,
                 metrics_error_status: int = 0,
                 metrics_delay_ms: float = 0.0,
                 replica: bool = False,
                 server_id: str | None = None,
                 process_start: int | None = None,
                 engine_loaded: bool | None = None,
                 engine_loading: bool | None = None,
                 engine_asleep: bool | None = None,
                 omit_replica_marker: bool = False):
    """Build the request handler.

    Beyond the fixed-timing defaults (one token per chunk, which is what the
    self-test's timing gate measures), the keyword knobs let a test reproduce
    the stream shapes real servers produce:

      tokens_per_chunk    pack N tokens into each SSE delta, as speculative
                          decoding does — the shape that has no per-token ITL
      burst               write N SSE messages in one flush, then pause for N
                          token times — single-token messages that still
                          arrive together, as some servers send them
      stall_every/_ms     inject a known long gap, so a tail assertion has a
                          ground truth
      usage_extra_tokens  report more completion_tokens than deltas sent (EOS),
                          the off-by-one that a strict 1:1 test misreads
      no_usage            omit the usage chunk entirely
      reasoning           "channel" (reasoning_content deltas) or "inline"
                          (a literal <think>...</think> inside content)
      finish_reason       force "length" for the truncated-mid-thought path
      api_key             if set, requests without a matching
                          'Authorization: Bearer <key>' header get an HTTP 401,
                          the way a gateway in front of a real server would respond
      prefix_cache        report `prompt_tokens_details.cached_tokens`: the
                          handler remembers every request it has seen and
                          credits the longest shared message prefix, the way a
                          real cache serves a replayed multi-turn history
      tokenize_content_only reject messages-based /tokenize requests with 400,
                          like Basalt's content-only endpoint
      timings_tokens       attach a timings block carrying cache_n, prompt_n,
                          prompt_per_second, predicted_n and predicted_ms;
                          without a prefix hit cache_n is 0
      timings_prefix_reuse track shared message prefixes for timings even when
                          prompt_tokens_details.cached_tokens is not requested
      timings_cache_n/_prompt_n explicit overrides for the timings fields
      timings_prefill_tps  optional prompt_per_second override; default derives
                          it from prompt_n and ttft_ms
      kv_used_tokens/_capacity_tokens  emit live.kv.used_tokens/capacity_tokens
                          (and the Prometheus gauges) only when set; capacity
                          omitted simulates an engine without kv_ceiling()
      kv_refused/preempted/preemptions/expert_total/vram_parts/expert_slots/
      context_limited/elastic_kv_ceiling  optional telemetry fields for
                          /metrics, /health and /v1/status
      metrics_json_unavailable  make GET /metrics (JSON) fail with 404 so a
                          collector exercises the ?format=prometheus fallback
      metrics_delay_ms    delay /metrics responses (timeout tests)
      replica/server_id/process_start  /v1/status identity markers; replica
                          makes the collector reject pool capacity
      engine_loaded/_loading/_asleep   /health + /v1/status + live.state
                          state flags for asleep/loading/unloaded gating
      omit_replica_marker omit the explicit replica boolean marker to
                          simulate a server without the HTTP marker
    """
    seen: list[list[tuple[str, str]]] = []   # past requests, as (role, content)
    created_start = int(time.time())

    def _state() -> str:
        if engine_loading is True:
            return "loading"
        if engine_asleep is True:
            return "asleep"
        if engine_loaded is False:
            return "unloaded"
        return "idle"

    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):  # silence
            pass

        def _preauthorized(self) -> bool:
            return api_key is None or \
                self.headers.get("Authorization") == "Bearer " + api_key

        def _unauthorized(self):
            # Drain the request body first. Answering 401 and closing on an
            # unread body leaves the client writing into a socket nobody is
            # reading: with a prefill-sized prompt it gets a connection reset
            # instead of the 401 it is being tested against.
            try:
                self.rfile.read(int(self.headers.get("Content-Length", 0)))
            except OSError:
                pass
            err = json.dumps({"error": {"message": "Invalid or missing API key",
                                        "type": "AuthenticationError", "code": 401}}).encode()
            self.send_response(401)
            self.send_header("Content-Type", "application/json")
            self.send_header("Connection", "close")
            self.send_header("Content-Length", str(len(err)))
            self.end_headers()
            self.close_connection = True
            if self.wfile.closed:
                return
            try:
                self.wfile.write(err)
            except OSError:            # client already gone; nothing to report on
                pass

        def do_GET(self):
            if not self._preauthorized():
                self._unauthorized()
                return
            from urllib.parse import parse_qs, urlsplit
            parts = urlsplit(self.path)
            route = parts.path.rstrip("/")
            query = parse_qs(parts.query)
            if route.endswith("/health") and (
                    health_200 or context_limited is not None
                    or engine_loaded is not None or engine_loading is not None
                    or engine_asleep is not None or replica
                    or server_id is not None):
                health = {
                    "status": "ok",
                    "model": "mock",
                    "loaded": True if engine_loaded is None else bool(engine_loaded),
                    "loading": bool(engine_loading) if engine_loading is not None else False,
                    "asleep": bool(engine_asleep) if engine_asleep is not None else False,
                }
                if context_limited is not None:
                    health["context_limited"] = bool(context_limited)
                if max_ctx:
                    health["max_context"] = max_ctx
                if not omit_replica_marker:
                    health["replica"] = bool(replica)
                if replica:
                    health["replicas"] = [{"gpu": 0}, {"gpu": 1}]
                if server_id is not None:
                    health["server_id"] = server_id
                body = json.dumps(health).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif route.endswith("/v1/status"):
                status = {
                    "service": "basalt", "model": "mock",
                    "loaded": True if engine_loaded is None else bool(engine_loaded),
                    "loading": bool(engine_loading) if engine_loading is not None else False,
                    "asleep": bool(engine_asleep) if engine_asleep is not None else False,
                    "started": int(process_start) if process_start is not None else created_start,
                    "context": {
                        "native": max_ctx or None,
                        "max_positions": max_ctx or None,
                        "elastic_kv_ceiling": elastic_kv_ceiling,
                    },
                    "concurrency": {
                        "serving": 1, "requested": 1, "running": 0,
                        "queued": 0,
                        "preempted": preempted,
                        "preemptions": preemptions,
                    },
                }
                if not omit_replica_marker:
                    status["replica"] = bool(replica)
                if replica:
                    status["replicas"] = [{"gpu": 0}, {"gpu": 1}]
                if server_id is not None:
                    status["server_id"] = server_id
                body = json.dumps(status).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif route.endswith("/metrics"):
                if metrics_delay_ms:
                    time.sleep(metrics_delay_ms / 1000.0)
                if metrics_error_status:
                    self.send_error(metrics_error_status)
                else:
                    fmt = (query.get("format") or [None])[0]
                    if fmt in ("prometheus", "prom", "openmetrics") or \
                            (not metrics_json_unavailable and fmt is None):
                        if fmt in ("prometheus", "prom", "openmetrics"):
                            lines = []
                            model_l = 'model_name="mock"'
                            if kv_used_tokens is not None:
                                lines.append(
                                    "basalt_kv_cache_used_tokens{%s} %s"
                                    % (model_l, kv_used_tokens))
                            if kv_capacity_tokens is not None:
                                lines.append(
                                    "basalt_kv_cache_capacity_tokens{%s} %s"
                                    % (model_l, kv_capacity_tokens))
                            if isinstance(kv_refused, dict):
                                for reason, val in sorted(kv_refused.items()):
                                    lines.append(
                                        'basalt_kv_refused_total{%s,reason="%s"} %s'
                                        % (model_l, reason, val))
                            elif isinstance(kv_refused, int):
                                lines.append(
                                    'basalt_kv_refused_total{%s,reason="admit"} %s'
                                    % (model_l, kv_refused))
                            if preempted is not None:
                                lines.append(
                                    "basalt_requests_preempted{%s} %s"
                                    % (model_l, preempted))
                            if preemptions is not None:
                                lines.append(
                                    "basalt_preemptions_total{%s} %s"
                                    % (model_l, preemptions))
                            if expert_total is not None:
                                lines.append(
                                    "basalt_experts{%s} %s"
                                    % (model_l, expert_total))
                            if expert_resident_bytes is not None:
                                lines.append(
                                    "basalt_ram_experts_bytes{%s} %s"
                                    % (model_l, expert_resident_bytes))
                            if isinstance(expert_lookups, dict):
                                for tier, val in sorted(expert_lookups.items()):
                                    lines.append(
                                        'basalt_expert_lookups_total{%s,tier="%s"} %s'
                                        % (model_l, tier, val))
                            if isinstance(vram_parts, dict):
                                for part, val in sorted(vram_parts.items()):
                                    lines.append(
                                        'basalt_gpu_memory_part_bytes{%s,gpu="0",name="mock-gpu",part="%s"} %s'
                                        % (model_l, part, val))
                            if expert_slots is not None:
                                lines.append(
                                    'basalt_gpu_expert_slots{%s,gpu="0",name="mock-gpu"} %s'
                                    % (model_l, expert_slots))
                            body = ("\n".join(lines) + ("\n" if lines else "")).encode()
                            self.send_response(200)
                            self.send_header("Content-Type",
                                             "text/plain; version=0.0.4")
                            self.send_header("Content-Length", str(len(body)))
                            self.end_headers()
                            self.wfile.write(body)
                        else:
                            engine = {"model": "mock", "max_context": max_ctx or 0}
                            if elastic_kv_ceiling is not None:
                                engine["elastic_kv_ceiling"] = elastic_kv_ceiling
                            if expert_total is not None:
                                engine["expert_total"] = expert_total
                            if expert_resident_bytes is not None:
                                engine["ram_experts_mib"] = int(
                                    expert_resident_bytes // (1 << 20))
                            if preemptions is not None:
                                engine["preemptions"] = preemptions
                            live = {"state": _state(), "kv": {}}
                            if replica:
                                live["replica"] = True
                            if preempted is not None:
                                live["preempted"] = preempted
                            if kv_used_tokens is not None:
                                live["kv"]["used_tokens"] = kv_used_tokens
                            if kv_capacity_tokens is not None:
                                live["kv"]["capacity_tokens"] = kv_capacity_tokens
                            if kv_refused is not None:
                                live["kv_refused"] = kv_refused
                            gpus = []
                            if vram_parts is not None or expert_slots is not None:
                                g = {"name": "mock-gpu"}
                                if vram_parts is not None:
                                    g["vram_parts"] = vram_parts
                                if expert_slots is not None:
                                    g["expert_slots"] = expert_slots
                                gpus.append(g)
                            doc = {"service": "basalt", "engine": engine,
                                   "live": live, "hardware": {"gpus": gpus}}
                            if not omit_replica_marker:
                                doc["replica"] = bool(replica)
                            if replica:
                                doc["replicas"] = [{"gpu": 0}, {"gpu": 1}]
                            if expert_lookups is not None:
                                doc["expert_lookups"] = expert_lookups
                            body = json.dumps(doc).encode()
                            self.send_response(200)
                            self.send_header("Content-Type", "application/json")
                            self.send_header("Content-Length", str(len(body)))
                            self.end_headers()
                            self.wfile.write(body)
                    else:
                        self.send_error(404)
            elif self.path.rstrip("/").endswith("/v1/models") and models_404:
                self.send_error(404)
            elif self.path.rstrip("/").endswith("/v1/models"):
                entry = {"id": "mock"}
                if max_ctx:                      # advertise context like vLLM does
                    entry["max_model_len"] = max_ctx
                body = json.dumps({"data": [entry]}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            else:
                self.send_error(404)

        def do_POST(self):
            if not self._preauthorized():
                self._unauthorized()
                return
            length = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(length) or b"{}")
            if http_error_status:
                err = http_error_body.encode("utf-8", "replace")
                self.send_response(http_error_status)
                self.send_header("Content-Type", "text/plain")
                self.send_header("Connection", "close")
                self.send_header("Content-Length", str(len(err)))
                self.end_headers()
                self.wfile.write(err)
                self.close_connection = True
                return
            if self.path.rstrip("/").endswith("/messages/count_tokens"):
                if count_tokens is None:
                    self.send_error(404)
                    return
                payload = json.dumps({"input_tokens": count_tokens}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
                return
            if self.path.rstrip("/").endswith("/tokenize"):
                if tokenize_tokens is None:
                    self.send_error(404)
                    return
                if tokenize_content_only and "messages" in body:
                    payload = json.dumps({
                        "error": {"type": "invalid_request_error",
                                  "message": "content: a string"}}).encode()
                    self.send_response(400)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)
                    return
                payload = json.dumps(
                    {tokenize_field: list(range(tokenize_tokens))}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
                return
            n = min(int(body.get("max_tokens", tokens)), tokens)
            # realistic prompt token count (~4 chars/token) so the prefill sweep
            # produces meaningful numbers under test
            in_chars = sum(len(str(m.get("content", "")))
                           for m in body.get("messages", []))
            prompt_tokens = max(1, in_chars // 4)
            # Emulate a prefix cache: the reuse a real server reports is the
            # longest message-prefix any earlier request established.
            cached_tokens = 0
            if prefix_cache or timings_prefix_reuse:
                cur = [(m.get("role"), str(m.get("content", "")))
                       for m in body.get("messages", [])]
                for hist in seen:
                    shared = 0
                    for pair0, pair1 in zip(hist, cur):
                        if pair0 != pair1:
                            break
                        shared += max(1, len(pair0[1]) // 4)
                    cached_tokens = max(cached_tokens, shared)
                cached_tokens = min(cached_tokens, prompt_tokens)
                seen.append(cur)
            # Emulate a limited-context server: reject over-long prompts the way
            # vLLM/OpenAI do, so the harness's ctx-skip logic can be tested.
            if max_ctx and prompt_tokens + n > max_ctx:
                msg = (f"This model's maximum context length is {max_ctx} tokens. "
                       f"However, you requested {n} output tokens and your prompt "
                       f"contains {prompt_tokens} input tokens, for a total of "
                       f"{prompt_tokens + n} tokens. Please reduce the length of the "
                       f"input prompt or the number of requested output tokens.")
                err = json.dumps({"error": {"message": msg, "type": "BadRequestError",
                                            "code": 400}}).encode()
                self.send_response(400)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(err)))
                self.end_headers()
                self.wfile.write(err)
                return
            # Connection: close + no Content-Length => client reads until EOF.
            # Simpler and more robust than hand-rolled chunked framing.
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Connection", "close")
            self.end_headers()

            pending: list[bytes] = []

            def sse(obj: dict, hold: bool = False):
                pending.append(("data: " + json.dumps(obj) + "\n\n").encode())
                if not hold:
                    self.wfile.write(b"".join(pending))
                    self.wfile.flush()
                    pending.clear()

            if emit_role:
                sse({"choices": [{"delta": {"role": "assistant"},
                                  "finish_reason": None}]})
            time.sleep(ttft_ms / 1000.0)
            per = max(1, tokens_per_chunk)
            n_think = min(reasoning_tokens, n) if reasoning != "off" else 0
            emitted = 0
            chunk_i = 0
            opened = False
            while emitted < n:
                k = min(per, n - emitted)
                # Which channel do the tokens in this update belong to?
                in_think = emitted < n_think
                if tool_only:
                    if chunk_i == 0:
                        args = '{"q":'
                    elif emitted + k >= n:
                        args = '"x"}'
                    else:
                        args = ""
                    if chunk_i == 0:
                        tc = {"index": 0, "id": "call_1", "type": "function",
                              "function": {"name": "lookup",
                                           "arguments": args}}
                    else:
                        tc = {"index": 0,
                              "function": {"arguments": args}}
                    delta = {"tool_calls": [tc]}
                else:
                    text = "x " * k
                    if reasoning == "channel" and in_think:
                        delta = {"reasoning_content": text}
                    elif reasoning == "inline":
                        if in_think and not opened:
                            text, opened = "<think>" + text, True
                        elif not in_think and opened:
                            text, opened = "</think>" + text, False
                        delta = {"content": text}
                    else:
                        delta = {"content": text}
                emitted += k
                chunk_i += 1
                held = burst > 1 and chunk_i % burst and emitted < n
                chunk_obj = {"choices": [{"delta": delta, "finish_reason": None}]}
                if timings_by_chunk and chunk_i in timings_by_chunk:
                    chunk_obj["timings"] = timings_by_chunk[chunk_i]
                sse(chunk_obj, hold=held)
                if sse_error_after_chunks and chunk_i >= sse_error_after_chunks:
                    sse({"error": {"type": "server_error", "message": "boom after timings"}})
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                    self.close_connection = True
                    return
                if abort_after_chunks and chunk_i >= abort_after_chunks:
                    self.wfile.flush()
                    # Abrupt RST so the client gets an exception (not clean EOF).
                    try:
                        self.connection.setsockopt(
                            socket.SOL_SOCKET, socket.SO_LINGER, struct.pack('ii', 1, 0))
                    except Exception:
                        pass
                    try:
                        self.connection.close()
                    except Exception:
                        pass
                    self.close_connection = True
                    return
                if hang_after_chunks and chunk_i >= hang_after_chunks:
                    self.wfile.flush()
                    # Simulate a non-terminating / stuck stream: keep the
                    # connection open without [DONE] so the client times out.
                    time.sleep(max(0.0, hang_s))
                    self.close_connection = True
                    return
                if emitted < n and not held:
                    gap = itl_ms * k * max(1, burst)
                    if stall_every and chunk_i % stall_every == 0:
                        gap += stall_ms
                    time.sleep(gap / 1000.0)
            if malformed_eof:
                self.wfile.flush()
                self.close_connection = True
                return
            finish_out = ("tool_calls"
                          if tool_only and finish_reason == "stop"
                          else finish_reason)
            last = {"choices": [{"delta": {}, "finish_reason": finish_out}]}
            if not no_usage:
                comp = n + usage_extra_tokens
                last["usage"] = {"completion_tokens": comp}
                if not no_prompt_tokens:
                    last["usage"].update({
                        "prompt_tokens": prompt_tokens,
                        "total_tokens": prompt_tokens + comp,
                    })
                if prefix_cache:
                    last["usage"]["prompt_tokens_details"] = \
                        {"cached_tokens": cached_tokens}
                if reasoning_tokens > 0 and reasoning != "off":
                    last["usage"]["completion_tokens_details"] = {
                        "reasoning_tokens": min(reasoning_tokens, comp)}
            timings_out = timings
            if (timings_tokens or timings_prefix_reuse
                    or timings_cache_n is not None
                    or timings_prompt_n is not None):
                if timings_cache_n is not None:
                    t_cache = timings_cache_n
                elif prefix_cache or timings_prefix_reuse:
                    t_cache = cached_tokens
                else:
                    t_cache = 0
                if timings_prompt_n is not None:
                    t_prompt = timings_prompt_n
                else:
                    t_prompt = max(0, prompt_tokens - t_cache)
                t_block = dict(timings or {})
                t_block.setdefault("cache_n", t_cache)
                t_block.setdefault("prompt_n", t_prompt)
                if "prompt_per_second" not in t_block:
                    if timings_prefill_tps is not None:
                        t_block["prompt_per_second"] = timings_prefill_tps
                    elif ttft_ms > 0:
                        t_block["prompt_per_second"] = t_prompt / (ttft_ms / 1000.0)
                    else:
                        t_block["prompt_per_second"] = 0.0
                t_block.setdefault("predicted_n", n)
                t_block.setdefault("predicted_ms", itl_ms * n)
                timings_out = t_block
            if timings_out is not None:
                last["timings"] = timings_out
            sse(last)
            if not no_done:
                self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
            self.close_connection = True

    return H


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8099)
    ap.add_argument("--ttft-ms", type=float, default=40.0)
    ap.add_argument("--itl-ms", type=float, default=10.0)
    ap.add_argument("--tokens", type=int, default=120)
    ap.add_argument("--tokens-per-chunk", type=int, default=1,
                    help="pack N tokens into each SSE update (speculative decoding)")
    ap.add_argument("--burst", type=int, default=1,
                    help="write N single-token updates per flush, then pause")
    ap.add_argument("--stall-every", type=int, default=0)
    ap.add_argument("--stall-ms", type=float, default=0.0)
    ap.add_argument("--usage-extra-tokens", type=int, default=0)
    ap.add_argument("--no-usage", action="store_true")
    ap.add_argument("--reasoning", choices=["off", "channel", "inline"], default="off")
    ap.add_argument("--reasoning-tokens", type=int, default=0)
    ap.add_argument("--finish-reason", default="stop")
    ap.add_argument("--prefix-cache", action="store_true",
                    help="report prompt_tokens_details.cached_tokens from the "
                         "longest prefix shared with an earlier request")
    ap.add_argument("--timings-tokens", action="store_true",
                    help="emit a timings block with cache_n/prompt_n")
    ap.add_argument("--timings-prefix-reuse", action="store_true",
                    help="report prefix reuse in timings cache_n")
    ap.add_argument("--timings-cache-n", type=int, default=None)
    ap.add_argument("--timings-prompt-n", type=int, default=None)
    ap.add_argument("--timings-prefill-tps", type=float, default=None,
                    help="override prompt_per_second in the timings block")
    ap.add_argument("--kv-used", type=int, default=None)
    ap.add_argument("--kv-capacity", type=int, default=None)
    ap.add_argument("--context-limited", action="store_true", default=None)
    ap.add_argument("--elastic-kv-ceiling", type=int, default=None)
    ap.add_argument("--replica", action="store_true")
    ap.add_argument("--engine-loading", action="store_true", default=None)
    ap.add_argument("--engine-asleep", action="store_true", default=None)
    ap.add_argument("--server-id", default=None)
    ap.add_argument("--process-start", type=int, default=None)
    ap.add_argument("--omit-replica-marker", action="store_true")
    a = ap.parse_args()
    srv = ThreadingHTTPServer(("127.0.0.1", a.port),
                              make_handler(a.ttft_ms, a.itl_ms, a.tokens,
                                           tokens_per_chunk=a.tokens_per_chunk,
                                           stall_every=a.stall_every,
                                           stall_ms=a.stall_ms,
                                           usage_extra_tokens=a.usage_extra_tokens,
                                           no_usage=a.no_usage,
                                           reasoning=a.reasoning,
                                           reasoning_tokens=a.reasoning_tokens,
                                           finish_reason=a.finish_reason,
                                           burst=a.burst,
                                           prefix_cache=a.prefix_cache,
                                           timings_tokens=a.timings_tokens,
                                           timings_prefix_reuse=a.timings_prefix_reuse,
                                           timings_cache_n=a.timings_cache_n,
                                           timings_prompt_n=a.timings_prompt_n,
                                           timings_prefill_tps=a.timings_prefill_tps,
                                           kv_used_tokens=a.kv_used,
                                           kv_capacity_tokens=a.kv_capacity,
                                           context_limited=a.context_limited,
                                           elastic_kv_ceiling=a.elastic_kv_ceiling,
                                           replica=a.replica,
                                           server_id=a.server_id,
                                           process_start=a.process_start,
                                           engine_loading=a.engine_loading,
                                           engine_asleep=a.engine_asleep,
                                           omit_replica_marker=a.omit_replica_marker))
    print(f"mock server on http://127.0.0.1:{a.port}  ttft={a.ttft_ms}ms itl={a.itl_ms}ms")
    srv.serve_forever()


if __name__ == "__main__":
    main()

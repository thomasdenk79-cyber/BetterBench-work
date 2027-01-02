# Local model reachability + tiny BetterBench pass — 2027-01-01

Read-only probe session (subagent), extended by owner mandate to tiny C1-only
BetterBench runs on the owner-confirmed free routes. All timestamps UTC.
Gateway: `http://192.168.0.123:4000/v1` (LiteLLM on p16, provider `litellm` in
`~/.config/opencode/opencode.jsonc`; API key read from the referenced key file,
never printed). BetterBench `26.12.3.0`, schema 3, corpus v1.0, worktree branch
`bench/bba-smartrun` @ `fa0d1f2`.

## 1. Preflight / gateway status (2027-01-01T18:08:58Z)

`ops-preflight.preflight_health()` verdict: `gateway_ok:true`, `nano_ok:true`,
`qwen_ok:false` (forwarder 30032 `ECONNRESET`), `guest_ok:false`
(guest_qwen_8081 exit 7). `guest_hy41_8080` loaded:true, queue_waiting:2.
`skew_hp_8089` expected-absent. Pause: `console-openrouter/prime-intellect/intellect-4:free`
(owner-pause 2026-12-30, no end date). `llm_status(include_cloud:true)`:
gateway_up:true, models `Mistral5-95B` up/q0, `hy41-flash` up/q2, `qwen` **down**,
`local-failover` up ("Hy>Nano>Qwen>beam-free; backend identity varies").
No local route paused.

## 2. Tiny chat probes (1 request/route, max_tokens=32, 10 s timeout, 18:10:39–18:10:56Z)

| Route (gateway id) | HTTP | Latency (approx, from ts deltas) | Model reported | Content | Notes |
|---|---|---|---|---|---|
| hy41-flash | 429 | <1 s | — | RateLimitError | guest PRO6000 has live queue (q=2); **not tested further** (production) |
| Mistral5-95B | 000 | 10 s timeout | — | — | gateway route timed out at probe time; **not tested / unavailable** |
| qwen | 200 | ~1 s | `muse-glimmer-1.5-30b` | None (32 reasoning tok) | backend mismatch: alias answered by muse backend; qwen forwarder down (llm_status state=down) |
| local-failover | 200 | ~2 s | `qwen4-4000` | "OK" | chain backend varied per status note |
| beam-free | 200 | ~1 s | `muse-glimmer-1.5-30b` | None (32 reasoning tok) | thinking model; 32-tok cap consumed by reasoning |
| iceman-free | 200 | ~2 s | `iceman-free` | None (29/32 reasoning tok) | same reasoning-cap behaviour |
| muse-glimmer-1.5-30b | 200 | <1 s | `muse-glimmer-1.5-30b` | None (32 reasoning tok) | — |
| deepseek-v4.1-flash | 200 | ~1 s | `deepseek-v4.1-flash` | "OK" | — |

Endpoint checks (read-only): gateway `/v1/models` → 8 ids exactly as above
(owned_by "openai"); `/health/liveliness` 200; `/health` 401; `/metrics` 401
(proxy-admin key required; normal key rejected). Direct endpoints **not chat-probed**
(production/owner-gated): hp `127.0.0.1:8088` `/health` 200 → `model: qwen4-4000`
(basalt service), loaded:true, images:false, ctx 1048576 — this is the Qwen4 prod
route, **not tested (owner-gated)**; guest `8080` Hy4.1 prod loaded:true q=2 —
**not tested (production)**; guest `18088` — connection refused (not running/free);
p16 `30032` qwen forwarder — connection reset (down).

## 3. Tiny BetterBench runs (C1-only, 18:13–18:15Z)

Profile: `tiny.json` + `tiny-prose-corpus/prose.jsonl` (2 prompts,
max_tokens=32), `--categories prose --warmup 1`, `runs_per_category=2`,
`run_concurrency=false` (single-stream C1; `concurrency_levels:[1]` in config),
prefill/cache sweeps off, timeout 45 s, compact report. Each run ≤ 60 s wall.
`server_meta` honest-missing reason recorded in every results.json:
*"server metadata not supplied (--server-meta missing); C1-only run without a
concurrency stage allowed (gate at C=1 trivially satisfied)"*. No `--trajectory`
(no Basalt server-meta/max_running evidence) — per mandate.

Command template (key redacted; real invocations used
`--api-key "$(cat ~/.config/opencode/secrets/luni-api-key)"`):

```
BETTERBENCH_NO_UPDATE_CHECK=1 .venv/bin/betterbench run \
  --config docs/evidence/local-models-20270101/tiny.json \
  --endpoint http://192.168.0.123:4000/v1 --model <id> --api-key <REDACTED> \
  --corpus docs/evidence/local-models-20270101/tiny-prose-corpus \
  --categories prose --warmup 1 --name <id>-tiny \
  --out docs/evidence/local-models-20270101/runs/<id>/results.json
```

| Route | Run (UTC) | Prefill tok/s | Decode agg tok/s | TTFT p95 ms | TPOT p95 ms | Results |
|---|---|---:|---:|---:|---:|---|
| beam-free | 18:13 (wall ~75 s incl. report render) | 364.8 | 73.2 | 463.6 | 13.82 | `runs/beam-free/results.json` (warm mode flagged `cold_contaminated`) |
| iceman-free | 18:14:10–18:14:16 | — | — | — | — | **failed**: HTTP 400 `top_k: cannot be represented by openai-responses` on all requests; `runs/iceman-free/results.json` |
| iceman-free (retry, no top_k: `tiny-notopk.json`) | 18:15:19 | — | — | — | — | reachable; 32 completion tok all reasoning → `no content chunks received`, ok:false; **no measurable metrics in this profile**; `runs/iceman-free-retry/results.json` |
| muse-glimmer-1.5-30b | 18:14:16–18:14:24 | 762.0 | 70.3 | 234.2 | 14.89 | `runs/muse-glimmer-1.5-30b/results.json` |
| deepseek-v4.1-flash | 18:14:24–18:14:31 | 204.1 | 83.0 | 260.2 | 12.14 | `runs/deepseek-v4.1-flash/results.json` |
| local-failover | 18:14:31–18:14:45 | 20.1 | 54.8 | 2015.6 | 18.77 | `runs/local-failover/results.json` (backend identity varies; low prefill consistent with chain overhead) |

Route→backend mapping caveat: `beam-free` and `qwen` aliases were answered by
`muse-glimmer-1.5-30b` at probe time; `local-failover` by `qwen4-4000`. Numbers
above describe the *gateway route as observed*, not a guaranteed fixed backend.

## 4. Can BetterBench bench each route today?

| Route | Verdict | Isolation needed |
|---|---|---|
| deepseek-v4.1-flash, muse-glimmer-1.5-30b, beam-free, local-failover (gateway) | yes (tiny pass done) | none for tiny C1; full bench should avoid hy41-flash's live queue window |
| iceman-free (gateway) | not benchable as-is: openai-responses rejects `top_k`; reasoning-only output exhausts 32-tok cap → needs no-top_k config + larger max_tokens | none |
| hy41-flash | no — 429, live production queue (q=2) | isolated window required |
| Mistral5-95B (gateway) | no — timed out at probe time | re-probe later |
| qwen | no — forwarder down; alias misrouted to muse backend | fix route first |
| hp 8088 Qwen4 prod, guest 8080 Hy4.1 prod | not tested (owner-gated production) | isolated port/window required |
| guest 18088 | not running (refused) | free if needed |

## 5. Limitations

- One tiny pass per route; 2 measured prompts/category, 32-token cap — numbers
  are smoke-level, not publishable (report itself flags `cold_contaminated` for
  beam-free).
- Latencies in §2 are approximations from per-request timestamps (no `bc` on
  host); §3 numbers come from results.json.
- Gateway backend identity for aliases varies (status note + observed model ids);
  no server-meta/max_running evidence was available, so no trajectory claims.
- `/metrics` unavailable with the normal key (admin-only); no queue depth beyond
  llm_status/preflight values.
- No repo code changed; nothing committed (orchestrator commits). Evidence files:
  this README, `tiny.json`, `tiny-notopk.json`, `tiny-prose-corpus/`, `runs/*/`.

## 6. Follow-up: iceman-free with `--no-top-k` and 512-token reasoning budget

2027-01-02 (after Lane B added `run --no-top-k`): rerun against the same free
gateway route with corpus `tiny-prose-corpus-512/` (`max_tokens: 512`) and
`--no-top-k`. It succeeded and recorded the omission honestly in
`request_compatibility.top_k_reason`:
*"--no-top-k: omitted from every chat-completions payload for openai-responses
compatibility; no replacement value was invented"*.

| Route | Run | Prefill tok/s | Decode agg tok/s | TTFT p95 ms | TPOT p95 ms | Results |
|---|---|---:|---:|---:|---:|---|
| iceman-free (`--no-top-k`, 512 tok) | 2027-01-02 | 12.4 | 92.4 | 3061.3 | 11.02 | `runs/iceman-free-notopk-512/results.json` |

Still a tiny 2-prompt C1 smoke run (`server_meta` missing reason recorded; no
`--trajectory`); it proves the compatibility flag and that iceman-free becomes
benchable with a reasoning-sized token budget, not a publishable benchmark.

## 7. Siemens provider model-tier check (2027-01-02)

Direct `https://api.siemens.com/llm/v1/models` lists many models, but the
provider account is not entitled to all of them. Live tiny probe results:

- `deepseek-v4.1-flash` -> HTTP 200 (benchable; tiny run above).
- `nemotron-nano-3-30b`, `glm-5.4`, `kimi-k3`, `mistral-large-4` -> HTTP 402
  `gold_only` (`requires the gold tier or higher`); not benchable with this
  account. A tiny BetterBench run against `nemotron-nano-3-30b` recorded the
  honest HTTP 402 errors in
  `runs/siemens-nemotron-nano-3-30b/results.json` (no metrics fabricated).

The gateway free routes (`beam-free`, `iceman-free`, `muse-glimmer-1.5-30b`,
`local-failover`, `deepseek-v4.1-flash`) remain usable as documented above.
OpenRouter/Nemotron free quota was not routed through this gateway in this
pass; no result is claimed for it.

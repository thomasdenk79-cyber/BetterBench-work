# Standard profiles (Stufe A)

Profiles (all load with `Config.load`):

- `config/standard.json` — default corpus (8 categories), prefill
  2000–64000, concurrency base C1/C2/C4.
- `config/standard-all.json` — one run over `config/standard-corpus/`
  (raw, conv, struct, prose), plus prefill and concurrency.
- `config/general-standard.json` — canonical General/Standard trajectory
  profile over `config/general-standard-corpus/` (prose/struct/conv/code/raw),
  blocks switching every 40k tokens, 200k trigger, `compaction_staggered`
  admission with fill ratio 0.25. Block rotation is driven by the declared
  context-growth threshold (`block_increment_tokens: 40000`); it changes the
  prompt category without truncating output, shortening requests or reducing
  work, so throughput/latency measurements stay comparable across types.
- `config/standard-parity.json` — conv/struct/prose parity only
  (no concurrency, no prefill).
- `config/standard-raw.json` — raw long-decode only (greedy, no nonce).

`config/standard-corpus/raw.jsonl` is the single long neutral prompt
(`raw-long-neutral-v1`, 10000 max tokens) previously kept only in
`luni-base/scripts/bench/raw-corpus/`.

## Auto-scaling C8/C12

With `auto_concurrency_scale: true`, `concurrency_levels` is the base
sweep and `concurrency_scale_levels` ([8, 12] in the profiles) are
attempted only while scaling stays good: after the last base level and
after C8, `aggregate_tps(level) / aggregate_tps(C1)` must be at least
`concurrency_scale_min_efficiency` (0.80 in the profiles), otherwise the
sweep stops. A level-1 baseline is required. Without auto-scaling the
sweep runs exactly `concurrency_levels` (the global default stays
[1, 2, 4, 8]).

## Client ms/window and passes/s

The engine verify window is not visible over HTTP. The report therefore
uses a client window = one stream delivery: `ms/window` is
Σ decode wall / Σ (deliveries − 1), `passes/s` = 1000 / ms-per-window,
labelled `client_stream_delivery` everywhere. Engine `ms/window`,
`passes/s`, server GPU/power and draft acceptance are never derived
from HTTP timings; they stay `None` / `nicht geliefert`.

## p95 / TPOT

Every cell carries TTFT p95 and TPOT p50/p95. TPOT is derived per run
as `1000 / decode_tps` (first token belongs to TTFT). p95 is gated in
`sample_gate` with the same `n·tail >= 5` rule (needs n >= 100).

## Report detail

`--report-detail=full|standard|compact` (config `report_detail`,
unified default `full`; `standard` and `compact` are explicit
reductions):

- full — native tables plus §1–§6 (setup/machine, client system
  sampler per phase, cold/warm, core table, details, honesty box).
- standard — §3 cold/warm + §4 core table + §6 honesty box.
- compact — §4 core rows plus the full-report pointer.

Cold = first request after start (own block, never averaged into
warm). Warm requires `warmup >= 2` and `prefill_warmup >= 2`;
`cold_contaminated` is `True` on a cache hit on an intended-cold
phase, a failed warmup precondition, or a server adapter reporting
`warm_verified=false`; missing server verification remains
`client_preconditions_only`, not contamination. The single system
sampler reads the *client* machine (loadavg, CPU%, memory/swap/zram,
ZFS arcstats, diskstats IO, nvidia-smi GPU where available) with
config default `system_sampling=true` and
`system_sample_interval_s=1.0` (1.0 s poll interval; changed from the
superseded 0.5 s Stufe-A default). GPU/PCIe remain client-local
unless a server adapter supplies them; PCIe tx/rx is `not supplied`.
Engine expert-VRAM hit and PLE-RowCache values come from explicit
server-response fields, a server adapter or `--engine-log`
(`source=engine_log`, normalized to 0–100); absent values stay
`not supplied`.

Schema decision: the merged target keeps results schema **3**
additively (`machine`, `server_adapter`, `system`, `cold`, `cold_warm`,
`engine_fields`); the superseded local-only Stufe-A `cold`/`engine`
shapes were never published, and legacy schema-3 envelopes without
these blocks remain valid and renderable.

## ABBA

`betterbench ab --abba` runs exactly A1/B1/B2/A2 (each block one pass
over the corpus, `abba_repetitions` times), reports the four raw
blocks, B−A and drift. Interleaved paired A/B is unchanged.

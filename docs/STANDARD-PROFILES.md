# Standard profiles (Stufe A)

Profiles (all load with `Config.load`):

- `config/standard.json` — default corpus (8 categories), prefill
  2000–64000, concurrency base C1/C2/C4.
- `config/standard-all.json` — one run over `config/standard-corpus/`
  (raw, conv, struct, prose), plus prefill and concurrency.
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
default `standard`):

- full — core tables plus machine/setup block, client system sampler,
  engine metrics and cold/warm.
- standard — core tables plus cold/warm.
- compact — single-stream + concurrency only.

Cold = first request after start (own section, never averaged into
warm). Warm requires `warmup >= 2`; otherwise cells are marked
`cold_contaminated`. The system sampler reads the *client* machine
(loadavg, CPU%, memory/swap, ZFS arcstats if present on the client,
diskstats IO). GPU/PCIe are reported as `n/a (client≠server)` /
`n/a (eGPU/TB)`. Engine expert-VRAM hit rate and PLE-RowCache values
come only from `--engine-log`; otherwise `nicht geliefert`.

## ABBA

`betterbench ab --abba` runs exactly A1/B1/B2/A2 (each block one pass
over the corpus, `abba_repetitions` times), reports the four raw
blocks, B−A and drift. Interleaved paired A/B is unchanged.

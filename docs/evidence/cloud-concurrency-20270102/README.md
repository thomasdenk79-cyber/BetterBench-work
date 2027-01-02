# Cloud concurrency sweep C1..C8 — beam-free and iceman-free, 2027-01-02

**Status: executed, 12/12 requests ok at every level on both routes.**
Owner instruction: benchmark Beam and Iceman (instead of overloaded Siemens
DeepSeek) and measure tokens from C1..C8.

## Setup

- Gateway: `http://192.168.0.123:4000/v1` (LiteLLM); routes `beam-free` and
  `iceman-free`; key passed on the wire only (never recorded).
- Config `concurrency.json`: `run_concurrency=true`,
  `concurrency_levels=[1..8]`, `concurrency_requests=12` per level,
  `auto_concurrency_scale=false`, `timeout_s=300`, `top_k=null`,
  `weights.prose=1.0`, `system_sampling=false`, only `--concurrency` phase.
- Corpus `docs/evidence/local-models-20270101/tiny-prose-corpus-512`
  (2 short prose prompts, `max_tokens=512`), `--no-top-k` for the
  openai-responses compatibility already documented for iceman-free.
- **Server-capacity caveat (honest):** the cloud provider does not expose
  `max_running`. `external-cloud-meta.json` therefore declares the sweep
  ceiling `max_running=8` as a *client-declared* value (`max_running_basis`,
  run `--note` and `--comment` record this); it is not a verified provider
  capacity, and provider queueing/rate-limit effects are inside the measured
  wall times. The gate would otherwise refuse C>1.
- Both routes ran sequentially (not simultaneously) with the same config,
  seed and corpus.

## Results (from `results.json` `concurrency[]`)

The report table column `Decode agg tok/s` is the per-stream decode rate
(`aggregate_decode_tps`); the aggregate throughput owner asked for is
`aggregate_tps` (= `end_to_end_tps`, decode tokens / wall_s).

### beam-free

| C | ok/req | wall_s | aggregate tok/s | per-stream decode tok/s | TTFT p95 ms |
|---:|---:|---:|---:|---:|---:|
| 1 | 12/12 | 11.63 | 56.8 | 167.7 | 1246.6 |
| 2 | 12/12 | 6.54 | 86.3 | 85.2 | 724.4 |
| 3 | 12/12 | 3.74 | 149.5 | 138.2 | 660.9 |
| 4 | 12/12 | 2.96 | 180.5 | 177.4 | 1147.8 |
| 5 | 12/12 | 2.70 | 246.4 | 143.6 | 661.2 |
| 6 | 12/12 | 2.83 | 243.5 | 164.6 | 1245.6 |
| 7 | 12/12 | 1.99 | 359.1 | 147.4 | 788.4 |
| 8 | 12/12 | 1.87 | **383.5** | 188.3 | 863.2 |

### iceman-free

| C | ok/req | wall_s | aggregate tok/s | per-stream decode tok/s | TTFT p95 ms |
|---:|---:|---:|---:|---:|---:|
| 1 | 12/12 | 60.26 | 38.8 | 109.6 | 3640.7 |
| 2 | 12/12 | 31.30 | 72.1 | 108.4 | 5321.3 |
| 3 | 12/12 | 23.89 | 98.1 | 109.4 | 4201.7 |
| 4 | 12/12 | 20.26 | 142.7 | 89.7 | 3931.8 |
| 5 | 12/12 | 14.86 | 161.0 | 113.5 | 4965.5 |
| 6 | 12/12 | 13.14 | 168.4 | 107.5 | 4258.3 |
| 7 | 12/12 | 12.36 | 218.3 | 93.2 | 3542.3 |
| 8 | 12/12 | 10.64 | **231.2** | 102.2 | 3799.4 |

Observations: aggregate throughput rises with concurrency (beam C8 ~6.8x C1,
iceman C8 ~6.0x C1), but per-stream decode speed does **not** scale and stays
noisy (beam ~85–188 tok/s, iceman ~90–114 tok/s); TTFT p95 is multi-second on
iceman (reasoning-heavy) and sub-1.5 s on beam. Beam yielded shorter outputs
(~54 decode tok/request) than iceman (~180–240 tok/request, reasoning budget
up to 512). Cloud route backend identity/noise caveats from
`docs/evidence/local-models-20270101/README.md` still apply.

## Files and hashes

- `concurrency.json`, `external-cloud-meta.json`
- `beam-free/results.json` — SHA-256
  `25be511397d68cbbce7c8a88a11abab1496b68c4afc8bb55b55da55fc75f55b9`
- `iceman-free/results.json` — SHA-256
  `c2ab2ba50cb90dfc9524f7c58f3cfa8cd900b16ec8da56b44a7c8b419da2c82e`
- `beam-free/results.{json,html}` and `iceman-free/results.{json,html}`

## Limits

- Cloud transport measurement only; no GPU/server-side power or verified
  engine metrics; `max_running=8` is a declared sweep ceiling, not provider
  capacity. 12 requests/level (single-window cloud noise), tiny 2-prompt
  corpus, not publishable; no matched hardware A/B/ABBA.
- DeepSeek at Siemens was not benchmarked in this pass per owner instruction
  (overloaded); earlier cloud ABBA evidence remains separate.

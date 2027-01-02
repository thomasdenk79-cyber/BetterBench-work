# Live SLO-goodput evidence — RTX 3500 Ada GPU1, 2027-01-02

**Status: executed successfully** in a short second isolated window on Ada GPU1
(GPU0/Hy4.1 untouched; `qwen4-ada` systemd off). Purpose: live proof of the
additive P0-6 SLO-goodput fields, kept strictly separate from contract
`useful_completions_per_s`.

## Setup

- Isolated `qwen4-ada-bench` on guest port `18088` (`--gpu 1 --max-running 1
  --max-queue 2 --kv int8 --kv-pool auto --spec 8 --ple-io ram`), hp tunnel
  `18089 -> guest 18088`.
- Fresh live `server-meta.json` (`max_running=1`, freshness ok).
- Profile `trajectory-slo.json`: same C1 mini live profile as
  `docs/evidence/power-window-20270102/` plus declared
  `slo: {ttft_ms: 1000, tpot_ms: 10, e2el_ms: 2500}`.
- Run completed with `status=complete`, 12 measurements (10 productive, 2
  compactions), 1 session.

## Result (`report-slo.json`, fairness block)

| Field | Value |
|---|---:|
| `slo_declared` / `slo_thresholds` | `true` / `{ttft_ms:1000, tpot_ms:10, e2el_ms:2500}` |
| `slo_qualified_turns` / `slo_evaluated_turns` | **6 / 10** |
| `slo_miss_turns` / `slo_error_turns` / `slo_missing_metric_turns` | 4 / 0 / 0 |
| `slo_goodput_per_s` | **0.1652 /s** (shared wall clock) |
| `slo_attainment_pct` | **60.0 %** |
| `ttft_ms` attainment | 80.0 % (8/10 met, threshold 1000 ms) |
| `tpot_ms` attainment | 100.0 % (10/10 met, threshold 10 ms) |
| `e2el_ms` attainment | 60.0 % (6/10 met, threshold 2500 ms) |
| `useful_completions_per_s` | `null` + reason (quality probes fail/unknown) |

Per-metric rows report consistent denominators
(`evaluated = met + missed`, `evaluated + missing + error = turns_total`,
`denominator_check=true`). SLO goodput is independent of quality verification
and does not replace `useful_completions_per_s`.

## Files

- `report-slo.{json,md,html,provenance.json}` — same normalized model
- `measurements.csv`, `rollups.csv` — additive sidecars
- `trajectory-slo.json`, `server-meta.json`
- Cleanup verified: isolated serve stopped, port `18088` closed, tunnel closed,
  GPU1 returned to 38 MiB / 0 %.

## Limits

- One C1 mini-threshold run (not 50k/200k); no matched A/B/ABBA arm; no power
  sidecar in this second run (energy evidence is in `power-window-20270102/`).
- SLO thresholds were chosen to exercise both passing and failing turns on this
  tiny run; they are a demonstration, not an owner service-level target.

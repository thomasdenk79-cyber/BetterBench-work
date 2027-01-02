# Live NVML counter-delta + 1-Hz cross-check — Ada GPU1, 2027-01-02

**Status: executed successfully** in a short isolated window on Ada GPU1
(GPU0/Hy4.1 production untouched; `qwen4-ada` systemd off; port `18088`
closed and GPU1 returned to 38 MiB / 0 % after cleanup). Purpose: live proof
of the additive P0-2 counter path (`betterbench/power_counter.py` +
`tools/g2/power_counter_sidecar.py`) against the hardened 1-Hz trapezoid
integration and `power-attach --counter-log`.

## Setup

- Isolated `qwen4-ada-bench` on guest port `18088` (`--gpu 1 --max-running 1
  --max-queue 2 --kv int8 --kv-pool auto --spec 8 --ple-io ram`), hp tunnel
  `18089 -> guest 18088`; fresh live `server-meta.json` (`max_running=1`).
- Same C1 declared-outcome profile as `docs/evidence/live-useful-ada-20270102/`
  (`[prose, struct, conv]`, 2 turns/block, 2 cycles, 12/12 quality verified,
  9 useful completions). Run completed `status=complete`, 14 measurements
  (12 productive, 2 compactions).
- Both sidecars ran concurrently on the guest with GPU1 UUID
  `GPU-0b9d76fe-7b25-d7af-6165-babbeb1ef35b`, `--until-file`:
  - hardened 1-Hz `power_sidecar.py` (GPU1-filter `nvidia-smi` wrapper):
    **36 samples, 0 gaps, 0 failed queries**;
  - standalone `power_counter_sidecar.py` (`nvmlDeviceGetTotalEnergyConsumption`
    via ctypes on `libnvidia-ml.so.1`): **36 samples, 0 gaps, 0 failed queries**;
  - `power_counter.csv` header `timestamp,uuid,energy_mJ_total`, 36 data rows,
    no resets/duplicates/skipped rows.

## Result (`report-attached.json`)

| Field | Value |
|---|---:|
| 1-Hz trapezoid `power_energy.total.energy_j` | **2015.59 J** (coverage 1.0) |
| Counter-delta `power_counter.energy.total.energy_j` | **2169.69 J** (method `counter_delta`, coverage 1.0, no reset) |
| Cross-check `relative_diff_pct` | **+7.65 %** (absolute diff +154.10 J) |
| Cross-check comparability | `comparable=true`, both coverage 1.0, duration 22.218 s each |
| Counter series | 36 samples, 1 UUID, `reset_detected=false`, `rows_skipped=0` |
| Fairness (unchanged trapezoid basis) | `energy_j=2015.59`, `energy_per_output_token_j=5.492`, `energy_per_useful_task_j=223.95`, `useful_completions_total=9` |

The counter result is clearly labelled `method="counter_delta"` and stored
separately; it never overwrites the 1-Hz trapezoid `power_energy` or fairness
energy fields. The +7.65 % difference is an observed live measurement (the
1-Hz trapezoid samples `power.draw` once per second, while the counter
integrates the GPU's own energy counter), not an error: both values and their
provenance are reported side by side, and the same normalized model renders
the counter rows in HTML and Markdown (`report-attached.{html,md}`).

Static offline check on `report-attached.html`: 0 external `src`/`href`
resources, 4 `<details>` data tables, 1 animated GIF with motion control and 4
rendered `NVML Counter` rows (structural check, not human/vision signoff).

## Artifacts and hashes

- `report-attached.json` — SHA-256
  `481ad908ea08602c54062a919de01bcf8e09e40b52b3833189fc667d9795a0ab`
- `power.csv` — SHA-256
  `17cc6645da9fff84b6a8a96b7085d61f57cb928eda8da2e9ec3cb83eba0ab8e7`
- `power_counter.csv` — SHA-256
  `ee9fe53e8e303125a7936687bcbf6e008b521783725c160becbd1bf5cc9619ca`
- `server-meta.json` — SHA-256
  `6f1facb8d3eb6275196dab8fbc6773a08efd5a2eccb25d510b4bfc15b2fe1994`
- `report.{json,md,html,provenance.json}` (pre-attach), `README.md`

## Limits

- One tiny C1 declared-outcome run (~22 s window), GPU1 board-power boundary
  only; no multi-GPU/reset/wrap live case, no 50k/200k, no matched A/B/ABBA
  arm. Reset/wrap and multi-GPU missing-GPU behavior remain unit-tested.
- `power_counter` is rendered additively in JSON, HTML and Markdown; the
  `measurements.csv` / `rollups.csv` sidecars keep their per-measurement /
  per-rollup trapezoid columns and do not add counter columns.

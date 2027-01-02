# Live useful-completion + energy-per-useful-task evidence — Ada GPU1, 2027-01-02

**Status: executed successfully** in a short isolated window on Ada GPU1
(GPU0/Hy4.1 untouched; `qwen4-ada` systemd off). Purpose: live proof of the
owner-approved P0-1 `declared_outcome` verifier together with the hardened
power sidecar and non-null `energy_per_useful_task_j`.

## Setup

- Isolated `qwen4-ada-bench` on guest port `18088` (`--gpu 1 --max-running 1
  --max-queue 2 --kv int8 --kv-pool auto --spec 8 --ple-io ram`), hp tunnel
  `18089 -> guest 18088`; fresh live `server-meta.json` (`max_running=1`).
- Profile `trajectory-useful.json`: C1 mini live thresholds, blocks
  `[prose, struct, conv]`, `turns_per_block=2`, `max_cycles_per_agent=2`,
  `quality_probes.verifier="declared_outcome"` with explicit
  `by_category` expectations:
  - prose: expected term `ALPHA` (`normalized_contains`);
  - conv: expected term `BRAVO` (`normalized_contains`);
  - struct: expected JSON state `{"status":"ok","count":2}`.
- Corpus `corpus/{prose,conv,struct}.jsonl`: tiny explicit prompts requesting
  the declared answer. This is an outcome-verifier demonstration, not a
  realistic agent workload.
- Hardened 1-Hz sidecar on guest with GPU1-filter wrapper and exact UUID,
  `--query-timeout 8 --max-retries 2 --until-file`: **41 samples, 1 UUID,
  gaps=0, failed_queries=0, stop=until-file**.

## Result (`report-attached.json`)

- `status=complete`, 14 measurements (12 productive, 2 compactions), 1 session.
- Quality/outcome: **12/12 productive turns `quality_verified=true`** with
  `outcome_check.status="passed"` and `declaration_source=
  quality_probes.declared_outcome.by_category`; no `_filler`/category
  inference.
- Useful work: **`useful_completions_total=9`** (3 productive turns honestly
  labeled `not_useful` with reason `context_off_target`);
  **`useful_completions_per_s=0.3880 /s`**.
- Energy (GPU1 board, matched coverage `1.0`):
  - `energy_j = 2129.09 J`
  - `energy_per_output_token_j = 4.763 J/tok`
  - **`energy_per_useful_task_j = 236.57 J`** (2129.09 / 9 useful tasks)
  - `energy_reason=null`, `energy_denominator` records gross J, useful count,
    productive tokens and ISL/OSL distributions; non-GPU energy remains
    `not_measured` with caveat.

## Artifacts and hashes

- `report-attached.json` — SHA-256
  `8b32c6a93864174e6ecb88f3b3c72aa637448dc5e90019260c0fb08923d01c3c`
- `power.csv` — SHA-256
  `dcf06e42fbe2246b6bb8b84a09e9f5cfddede6f7b597aedda00e3a7fba40a0c0`
- `report-attached.{html,md,provenance.json}`, `report.{json,html,md,...}`
  (pre-attach), `measurements.csv`, `rollups.csv`, `server-meta.json`

## Cleanup and limits

- Cleanup verified: isolated serve stopped, port `18088` closed, tunnel closed,
  GPU1 returned to 38 MiB / 0 %; GPU0 untouched.
- Tiny explicit outcome prompts (not 50k/200k, not a realistic agent corpus);
  one C1 run; no matched A/B/ABBA arm; energy covers GPU1 board power only.
- The declared-outcome verifier was explicitly approved by the owner; fact
  probes remain a separate diagnostic.

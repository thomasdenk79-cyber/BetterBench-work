# SMART-RUN contract

Contract for the `smart-run/1` protocol and its supporting steps. The source of
truth is `bundles/memory/betterbench-acceleration-audit-opus.md` (§BBA-1 to
§BBA-10); design context is `bundles/memory/betterbench-2-smart-run-design.md`.
This document states the implemented rules without inventing
benchmark numbers. Mock tests prove wiring and honesty rules, not GPU
performance.

**Limits at a glance:** the mock end-to-end chain proves wiring, resume and
validation only — it is **not** GPU, warm-engine or cache-reuse evidence; see
[Limits](#limits) for the full boundary.

## Chain and commands

1. **Plan** — `cell_plan.plan_cells()` / `betterbench plan` (read-only): groups
   cells by load key, rotates cells inside a group, places control cells at
   start and end, preserves ABBA blocks, and rejects inadmissible buffered
   cells with a reason. No engine start/stop, SSH or systemctl.
2. **Calibration** — `betterbench smart-run --calibrate-only` (BBA-5): warmup,
   then cold 4k and 16k prefill probes with 128 output tokens; rates come only
   from engine `timings`, probes never enter `sessions[]` or `cells[]`.
3. **Run** — `betterbench smart-run` (BBA-3/-4): growing loop emitting one
   `smart-run/1` document (`run` → `sessions[]` → `measurements[]`, plus
   `cells[]` at the root). Checkpoint per completed session (BBA-6).
4. **Resume** — `--resume` after an interrupt/timeout: only with equal profile
   hash, model, endpoint, binary SHA-256 and pack SHA-256; missing identity
   refuses resume. A fresh warmup runs first and `run.resumed` is `true`.
5. **Validation** — `validate_smart_run(doc)` returns a list of defects;
   `[]` means valid.

## Tier profiles

Strict loader (`smart_profile.py`): unknown keys and a missing rationale are
errors; `Config.load()` is unchanged. Profile `ple_io` defaults to `direct`
for solo references; it declares the serve mode only and does not prove the
loader read path.

| Profile | Stages | Output tokens | Replicates |
|---|---:|---:|---:|
| compact | 1k, 4k, 16k | 256 | 5 |
| standard | 1k, 4k, 16k, 64k | 512 | 5 |
| full | 1k, 4k, 16k, 64k, 250k | 1024 | 3 to 5 |

`replicates_max: 1` is allowed and sets the CV gate to `not_supplied`.
`request_timeout_s` in the configs (600/900/1200 s) is an uncalibrated
assumption; the run gate requires `request_timeout_s > 2 × longest expected
TTFT` from calibration. Parity corpora and their output limits are untouched.

Profile selection is declarative; it must not start engines or change runtime
state by itself. The contract-level tier names are:

- `full`: complete profile (all required evidence/gates enabled).
- `standard`: default profile for normal runs.
- `fast`: reduced profile for quick checks; it must not weaken mandatory gates.
- `remote_profile`: profile for remote/worker execution constraints.

## States and statuses

- `engine_state`: `first_after_load` | `process_warm` | `unknown`
- `prefix_state`: `cold` | `incremental` | `not_reused` | `unknown`
- `storage_state`: `verified_warm` | `unverified` | `unknown`
- Cell/gate status: `pass`, `screening_pass`, `smoke_only`, `not_supplied`,
  `fail`, `incomplete`, `aborted`, `not_attempted_upstream_invalid`
- Thermal label: `warm_verified` or `unknown thermal state`

A missing value is `null` plus an entry in `missing[]`; it is never zero or
estimated from client clocks. `RC-fill` is per cell only the literal
`not_supplied_until_basalt_change`; a cumulative number may exist at most once
under `run`. PLE-hot is only a snapshot (`pre`/`post`/`delta`,
`scope: "snapshot"`); without `pre`, `delta` stays empty.

## Loop and evidence rules

- Loop order is fixed: replicate (outer) → category (middle, rotated one
  position per replicate) → stage (inner, ascending).
- Each `(replicate, category)` session gets its own nonce, so S1 is
  prefix-cold even on a warm engine. Assistant replies are replayed
  byte-for-byte on the next turn.
- Target growth aims at the stage context target; deviation above 5 % marks
  the measurement `context_off_target`.
- Prefix proof: S1 is `cold` only when `cache_n == 0` (non-zero is the
  `anomaly_s1_prefix_reuse` status); from S2, `incremental` only when
  `cache_n >= 0.95 × prompt_tokens of the previous stage`, below that
  `not_reused`, without `cache_n` `unknown`.
- Prefill rate column: S1 uses `prefill_tps`; S2+ uses
  `incremental_prefill_tps` for the new `prompt_n` part, never
  `prefill_16k_tps` or `prefill_64k_tps`.
- Warm proof: same engine instance ID (canonical `pid:<pid>@<start_time>`
  from the server adapter) and at least 2 warmup passes whose last two decode
  rates differ by at most 5 %; otherwise `unknown` / `unknown thermal state`.
  ARC/pagecache evidence alone never proves a warm engine.
- CV: sample CV (`ddof=1`) per metric over replicates of one cell, separately
  for decode and prefill rate; all replicates must share one `prefix_state`.
  Acceptance requires ≥5 runs and CV ≤5 %; early stop before 5 only when both
  CV ≤2.5 %; 3 stable runs yield `screening_pass`, never `pass`.
- Cascade: a failed stage marks higher stages of the session
  `not_attempted_upstream_invalid`; one retry with a new nonce from S1 is
  visible with both attempts; engine crash stops with `aborted`.

## Formulas (calibration)

From engine `timings` only, per probe:
`prefill_s = prompt_n / prompt_per_second`,
`decode_s = predicted_ms / 1000` (or `predicted_n / predicted_per_second`),
`fixed_s = wall_s − prefill_s − decode_s`.
Across probes:
`prefill_tps = Σ prompt_n / Σ prefill_s`,
`decode_tps = Σ predicted_n / Σ decode_s`,
`fixed_s = max(0, mean(fixed_s))`.
Per stage: `estimated_s = fixed_s + target / prefill_tps + output_tokens / decode_tps`.
Total: sum of stages × replicates × categories. Fixed cost is never scaled by
a rate; stages above the largest calibrated context (16k) are marked
`extrapolated: true`. Missing timings yield `estimate_unavailable`. An
estimate above `--max-minutes` starts no session (no silent trimming); the
estimate is re-computed after each calibration stage.

## Buffered discipline

Two axes are recorded separately: serve `--ple-io buffered|direct|ram`, and
the loader read path proven from the engine log (`using OS page cache` or
`O_DIRECT`; without the log line the path is `unknown`, not `direct`).

Buffered is allowed only for buffered-entitled topics (`ple_io_mode`,
`statfs_direct`, `#5134`) or `buffered_entitled: true`, or with a complete
`buffered_exception` naming `reason`, `task_id`, `cells` (named cells only)
and a non-expired `expires_at`. A topic is required; rejected cells are
reported with a reason and never silently removed. This discipline applies to
buffered topics/cells only and is not a justification for buffered runs
elsewhere. A non-buffered cell that the loader heuristic still loads buffered
gets `loader_path_violation`; its load time is invalid, and decode values are
usable only when all arms had the same loader path. A buffered
exception/entitlement requires task/owner proof (task id and required fields);
missing or expired proof is rejected. For non-buffered topics, buffered cells
are rejected, never silently dropped.


## Gates

- **G1**: baseline/identity gate (warm-proof / identity evidence before
  comparison claims).
- **G2b**: CV/stability gate; unstable cells are not accepted as final.
- **B4b lock**: In the 2026-12-30 planning baseline "B4b remains blocked/locked";
  render-timing and peer-group aggregation fields are now implemented and tested
  (`b4b_metadata.json`, `measurements.json["b4b"]`). The lock remains only for
  owner visual signoff and real-hardware evidence; do not claim acceptance from
  synthetic fixtures.

Gate outcomes must be reported as facts (`pass`/`fail`/`blocked`/`unknown`), not
as inferred success.

## End-to-end flow (BBA)

1. Plan cells (pure planning, read/emit only; no engine start/stop, no SSH).
2. Run admitted cells per plan and profile.
3. Evaluate gates and persist evidence.
4. Stop or escalate only by explicit gate/policy decision.

## Tool rule boundaries (BBA-10)

Each cell has exactly one `tool`. BetterBench answers HTTP, context and peer
questions; `basalt-bench` answers native window times and upstream
comparisons. Both together require `tool_comparison: true`, a separate load
per tool and a balanced alternating category order; odd category counts or a
missing swap are rejected. Otherwise the document states
`tool_comparison_allowed: false`. This is not called "ABBA logic"; the two
tools cannot share one warm engine: `basalt-bench` starts its own engine per
measurement, so a second-tool warm-engine advantage does not come from shared KV
state (OS cache may still help). Starting `basalt-bench` is out of scope for the
planner.

## Peer boundaries (BBA-11)

- `summary.agg_output_tps` is `sum(completion_tokens) / common wall seconds`
  (first request start to last request end), never the engine-timing ratio.
- `summary.engine_mean_single_request_rate_tps` is the engine-timing ratio
  `1000 × Σ predicted_n / Σ predicted_ms`: a mean single-request rate, **not**
  aggregate throughput (the definition field
  `engine_mean_single_request_rate_definition` travels with the output).
- Scaling requires the same `pair_id`, stage, valid cells, the slot rule, and
  identical `template_sha256` and `parameters` between candidate and baseline.
  Missing or differing compatibility fields refuse scaling with a reason; no
  defaults are invented.
- `queue_slots` models max-queue and is not inferred: before a real Ada peer
  run, `--max-queue 2` must be supplied explicitly as `queue_slots: 2` in the
  target, otherwise the queueing check sees only running slots.
- `summary.scaling.allowed`, `summary.scaling.statement` and
  `run.scaling_allowed` are only a **coarse queueing screen**
  (`client_count <= summed running slots`), not an authorized scaling verdict.
  The authoritative gate is `assess_scaling()` (same `pair_id`, stage, valid
  cells, slot rule, `template_sha256` and `parameters`). The definition travels
  in `summary.scaling.definition`, `summary.scaling_definition` and
  `run.scaling_definition`; field names stay unchanged for compatibility.
- BBA-11 evidence so far is mock-only; real two-host/GPU runs are still open
  and peer execution belongs to the Task 107/108 gate.

## Limits

- **Mock boundary (BBA-13).** The mock end-to-end chain
  (`tests/test_smart_run_e2e.py`) proves wiring, checkpoint resume, identity
  gates, validation and the deterministic mock projection without a GPU. It is
  **not** a GPU measurement, **not** a warm proof (no real engine instance ID
  `pid:<pid>@<start>` in the mock), **not** a cache-reuse proof on a persistent
  server (determinism is tested with two fresh server instances; the same seed
  on the same server process would give real S1 cache hits /
  `anomaly_s1_prefix_reuse`), and **not** an acceptance result. B4 evidence in
  `docs/evidence/b4-20261231/` is synthetic fixture data, not a live run. Open gates
  before acceptance: G1, G2b, G2, engine instance ID, load/IO path,
  `attempt_index`/cascade.
- The E2E test proves the structural resume chain (fresh warmup request,
  remaining sessions, identity gates). A real process kill (SIGKILL) and a real
  server-side warmup failure are mock limits, not a full recovery proof; the
  failed resume warmup path is fail-closed via a simulated failure and aborts
  before any resumed session.
- Resume warmup visibility: a successful resume warmup does not set
  `engine_state` or `thermal_label` (no new schema fields were invented);
  those fields still come from adapter evidence (`unknown` /
  `unknown thermal state` without it). A failed resume warmup aborts the run
  (`resume warmup failed`) instead of producing cells.
- I3 integration (attempt/cascade): `run_growing()` now carries `attempt_index`
  per session/cell (0 at start, +1 per repeat) and `attempt_nonces` lists the
  nonces of all attempts. A non-context-limit stage error or a mid-cell
  `engine_instance_id` change triggers `decide_after_stage_failure()` with the
  fixed `MAX_SESSION_RESTARTS = 1` budget: the session restarts from S1 with a
  fresh nonce, and after budget exhaustion the gate/cascade status stays
  honest (`incomplete`/`fail`/`not_attempted_upstream_invalid`). Mid-cell
  instance changes never form an acceptance cell (`instance_change_detected`,
  `acceptance_eligible: false`); higher stages after an upstream stop are
  emitted as cascade cells. Remaining limits: no per-attempt gate snapshot
  (the cell carries the final gate plus `attempt_index`/`attempt_nonces` and
  `sessions[]` shows each attempt); a failed stage with zero measurements has
  no cell (schema requires a measurement unless the cell is a cascade cell);
  and a detected restart does not re-send an explicit warmup request. An
  aborted cascade after stage errors (for example `incomplete` with
  `retry_budget_exhausted` across two nonces) is not a CV verdict; the
  `cascade_reasons` field distinguishes `stage_failed` from a measured CV.
- `cell_plan.py` takes planner-native cells (`topic` plus 9 load-key fields).
  Translating `smart-run/1` cells to planner input is not implemented because
  `smart-run/1` cells carry `category`/`stage`, not `topic`; callers must
  supply planner-native cells.
- Incremental prefill is a separate measure and cannot feed the cold-prefill
  community export (`cache_n == 0` is required there). Export (`BBA-15`) is
  blocked; the provenance-gate connection (`BBA-14`) is not part of this
  branch.
- Calibration stages above 16k are extrapolated until real stages complete.
  Real runs still need adapter warm/identity evidence, measured fixed costs,
  and the G1/G2/G2b gates before acceptance claims.

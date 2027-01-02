# CONTRACT-INTERFACE — Owner Contract field and interface specification

**Binding for implementation.** This document is the single interface contract for the
confirmed OWNER CONTRACT gaps G1–G11. Two implementation agents must code against these exact
names, types, units, provenance and null rules. It does not authorize broad redesign, a second
runner, or production changes. Source of authority remains `AGENTS.md` (OWNER CONTRACT); metric
semantics remain `docs/MEASUREMENT-V4.md`, `docs/ARCHITECTURE.md`, `docs/SESSIONS.md` and
`docs/TELEMETRY.md`. Implementation lanes are fixed in §12.

## 0. Global rules

- **Units:** durations in `ms` unless a field name ends in `_ns` or `_s`; tokens are integer token counts; bytes are integer bytes; rates are `..._per_s`; energy is `J`.
- **Null rule:** every nullable value is either a value or `null` plus one entry in the nearest
  `missing[]` / `<field>_reason`. Never use `0`, `0.0`, empty string or an inferred proxy for
  an unmeasured value.
- **Tri-state quality:** `quality_verified` is `true`, `false` or `null`. `null` requires a
  reason. It is never inferred from `_filler`, category `raw`, client history, aggregate VRAM or
  nominal context.
- **Provenance:** server-derived values carry `source`, `clock_id`, `t_ns` (or `start_monotonic_ms`/`end_monotonic_ms` for trajectory turns) and `reason` when null. Client and server timelines are never mixed.
- **One normalized model:** HTML and Markdown render the same normalized document; no second
  measurement implementation, no renderer-private metric.
- **Backward compatibility:** new fields are additive unless this document says otherwise.
  Readers select by schema/version and never rewrite originals.

## 1. G1 — Quality / retention

### 1.1 Configuration

```json
{
  "quality_probes": {
    "enabled": true,
    "probe_turns": [1, 3],
    "positions": ["early", "middle", "recent", "tool"],
    "verifier": "captured_model_text",
    "redaction": "excerpt_120"
  }
}
```

- `quality_probes.enabled`: boolean, default `false`.
- `probe_turns`: non-empty array of positive turn ordinals within a block; required when enabled.
- `verifier`: enum `captured_model_text | none | declared_outcome | outcome_verifier`.
  `none` makes every probe `unknown`. `declared_outcome`/`outcome_verifier` is the
  owner-approved additive outcome verifier (2027-01-02): it verifies only a declared
  expected outcome/reference/state for an explicitly declared corpus/fixture task
  (never inferred from prompt category, never from `_filler`). Fact probes remain a
  separate diagnostic; see §13.1.
- A probe is injected only into declared PROSE/corpus turns. `_filler` turns carry no probe and no `quality_verified`.

### 1.2 Probe and measurement fields

Per turn measurement:

| Field | Type | Meaning |
|---|---|---|
| `quality_verified` | `bool \| null` | `true` only when all required probes passed against real captured model text after compaction |
| `quality_verified_source` | `string \| null` | `"captured_model_text"` or named verifier id; null when unknown |
| `quality_reason` | `string \| null` | Required when `quality_verified` is null |
| `retained_facts` | `object \| null` | Probe result object; null only when no probe was declared for the turn |

`retained_facts`:

```json
{
  "probed": 2,
  "passed": 1,
  "failed": 1,
  "unknown": 0,
  "reason": null,
  "probes": [
    {
      "probe_id": "fact-001",
      "fact": "redacted or local fact text",
      "position": "middle",
      "status": "passed",
      "observed_excerpt": "short captured excerpt",
      "reason": null
    }
  ]
}
```

Probe status enum: `passed | failed | unknown`.

### 1.3 Useful completion, time and energy

- `useful_turn`: boolean, true only when `quality_verified is true`, terminal status is successful,
  and the turn is not cancelled/refused/truncated.
- `useful_completions_total`: integer count of useful turns. May be `0` even when unmeasured.
- `useful_completions_per_s`: `useful_completions_total / wall_s` or `null` with reason when
  `wall_s` is missing, no verifier exists, or no useful turns were verified.
- `productive_output_tokens_per_s`, `compaction_summary_tokens_per_s`, `prefill_tokens_per_s`,
  `all_tokens_per_s`: rates with matched denominators; null with reason when denominator is zero or unknown.
- `energy_per_useful_task_j`: `energy_j / useful_completions_total` only when
  `useful_completions_total > 0` and energy coverage is `>= 0.999999`; otherwise `null` with reason.
- `fairness_index_useful_rate`: null, not `0`, when no verified useful rates exist.

## 2. G2 — Blocks

### 2.1 Configuration

| Field | Type | Default | Rule |
|---|---|---|---|
| `turns_per_block` | positive int | `1` | Repeated real turns per block. `<=0` is a config error |
| `blocks` | array of string or object | `["prose","struct","conv","raw"]` | String shorthand maps to category. Object form: `{id, category, fixture?, turns_per_block?, weight?, mode?}` |
| `block_increment_tokens` | positive int | `50000` | Example default only |
| `initial_context_tokens` | non-negative int | `0` |  |
| `hard_limit_tokens` | positive int | model-derived | `H = min(configured, verified model window, verified per-request cap)` |
| `reserve_output_tokens` | positive int | required | `R` |
| `reserve_summary_tokens` | positive int | required | `S` |
| `requested_trigger_tokens` | positive int | `200000` | `effective_trigger = min(requested, H - max(R,S))` |
| `compact_to_tokens` | positive int | `16384` | Must be `< effective_trigger` |
| `corpus_dir` | string \| null | null | Declared corpus root, e.g. `config/standard-corpus` |
| `fixture` | string \| null | null | Declared fixture id, e.g. Odyssey for prose where Basalt fixture is used |

- Workload must be declared. `_filler` may be used only as transport padding after a declared corpus/fixture prompt; it is never the measured workload by itself.
- Duplicate Odyssey weight or missing corpus category is a config error.

### 2.2 Measurement fields

Per turn measurement adds:

| Field | Type | Meaning |
|---|---|---|
| `agent_id` | string | Stable logical session id |
| `session_id` | string | Current generation/session instance |
| `cycle` | non-negative int |  |
| `block` | non-negative int | 1-based global block ordinal per agent; within-cycle index is `((block - 1) % len(block_specs)) + 1` |
| `block_id` | string | Declared block id |
| `category` | string | Workload category |
| `turn` | positive int | Strictly increasing per agent across generations, including compaction turns |
| `turn_kind` | enum | `productive \| compaction` |
| `generation` | non-negative int | Increments on successful compaction |
| `target_context_tokens` | int \| null | Pre-send target |
| `prompt_tokens` | int \| null | Actual server usage |
| `delta_context_tokens` | int \| null | `max(0, prompt_tokens - previous_prompt_tokens)` or null with reason |
| `previous_prompt_tokens` | int \| null | Previous prompt token count in the same generation |
| `postflight_headroom_ok` | bool \| null |  |
| `context_off_target` | bool |  |

`delta_context_tokens` is `null` with reason when `prompt_tokens` or `previous_prompt_tokens` is null. It is never zeroed for missing data.

### 2.3 Compaction fields

`compactions[]` entry:

| Field | Type | Meaning |
|---|---|---|
| `turn` | positive int | Compaction turn ordinal |
| `generation_before` | int |  |
| `generation_after` | int |  |
| `pre_tokens` | int \| null | Measured pre-compaction prompt tokens |
| `post_tokens` | int \| null | Measured or configured post-compaction context |
| `post_tokens_source` | enum | `measured \| configured_target \| unknown` |
| `post_tokens_reason` | string \| null | Required unless measured |
| `compact_to` | int | Configured target |
| `discarded_tokens` | int \| null | `max(0, pre_tokens - post_tokens)` when both known |
| `summary_input_tokens` | int \| null |  |
| `summary_output_tokens` | int \| null |  |
| `status` | enum | `succeeded \| failed \| skipped` |
| `reason` | string \| null |  |
| `event_seq` | int | Monotonic recorder seq |

Post-compaction context must not be assumed to be `compact_to_tokens`; if only the configured target is known, `post_tokens_source = configured_target` and the next turn's delta is `null` with reason `"post-compaction prompt count not measured"`.

### 2.4 Aggregation

- Per-block, per-request, per-agent, per-category and per-C rollups use the same normalized measurement list.
- Wall time comes from the shared recorder clock only.
- Compaction tokens are excluded from productive throughput.
- Overlapping turns never use summed per-request durations as aggregate throughput.

## 3. G3 — Capability / RAW

### 3.1 Configuration

```json
{
  "capability_provider": {
    "kind": "basalt",
    "endpoint": "http://127.0.0.1:8080",
    "raw_capability": {
      "verified": true,
      "evidence_kind": "native_exact",
      "evidence": {
        "argv": ["basalt-bench", "-t", "conv,struct,prose", "--spec-off"],
        "engine_version": "string",
        "checkpoint_digest": "sha256:...",
        "config_digest": "sha256:..."
      },
      "reason": null
    }
  },
  "spec_control_arm": "arm-b-spec-off"
}
```

- `capability_provider`: object or string label. Declarative only. No CLI flag may silently enable RAW.
- `raw_capability.verified`: boolean, default `false`.
- `evidence_kind`: enum `native_exact | api_timing`.
- `spec_control_arm`: string arm id or null.

### 3.2 Output fields

Run-level:

| Field | Type | Meaning |
|---|---|---|
| `capability_decision` | object | `{state, reason, verified, evidence_kind, spec_mode, spec_control_arm}` |
| `raw_spec_mode` | enum | `spec_off_verified \| unsupported \| unknown \| default` |
| `spec_control_arm` | string \| null |  |

Measurement-level: `spec_mode`.

Rules:
- `state = verified` only when `raw_capability.verified is true` and evidence is present and internally consistent.
- `spec_mode = spec_off_verified` only for `category == "raw"` and `state == verified`.
- Category `raw` never implies spec-off by itself.
- `unsupported` RAW turns are excluded from aggregates and labeled `spec_mode = "unsupported"`.
- `spec_control_arm` must resolve to a matched arm with the same resolved profile hash, seed, corpus and config except the spec toggle. Mismatched hashes reject the comparison.

## 4. G4 / G6 — Telemetry and report

### 4.1 Server KV taxonomy

Normalized sample fields (only when emitted; otherwise null with reason):

| Field | Type | Meaning |
|---|---|---|
| `kv_allocated_tokens` | int \| null |  |
| `kv_reserved_tokens` | int \| null |  |
| `kv_used_tokens` | int \| null |  |
| `kv_capacity_tokens` | int \| null |  |
| `kv_free_tokens` | int \| null | Measured or derived |
| `kv_free_derived` | bool |  |
| `kv_free_reason` | string \| null |  |
| `kv_active_tokens` | int \| null | Only when emitted |
| `kv_retained_tokens` | int \| null | Only when emitted |
| `kv_pinned_tokens` | int \| null | Only when emitted |
| `kv_reclaimable_tokens` | int \| null | Only when emitted |
| `kv_active_blocks` | int \| null |  |
| `kv_retained_blocks` | int \| null |  |
| `kv_pinned_blocks` | int \| null |  |
| `kv_reclaimable_blocks` | int \| null |  |

`kv_free_tokens / kv_capacity_tokens` are computed only when units, scope and positive capacity match. Values above 1 are anomalies, not clamped.

### 4.2 Expert demand hit rate (flow)

Use counter deltas, never stock VRAM:

| Field | Type | Meaning |
|---|---|---|
| `expert_lookups_total` | object | Stock counters by tier `{gpu, peer, ram, ssd}` |
| `expert_lookups_delta` | object | Delta over the poll interval by tier |
| `expert_eligible_lookups_delta` | int \| null |  |
| `expert_demand_hit_rate` | number \| null | `delta(gpu) / delta(eligible)` |
| `expert_demand_n_known` | int |  |
| `expert_demand_n_unknown` | int |  |
| `expert_demand_n_eligible` | int |  |

Rules: counter reset/wrap (`delta < 0`), zero eligible delta, stale sample or ambiguous scope yields `null` with reason. Never negative or `1.0` by default.

### 4.3 Tiered residency and PLE

| Field | Type | Meaning |
|---|---|---|
| `expert_resident_gpu_bytes` | int \| null |  |
| `expert_resident_peer_bytes` | int \| null |  |
| `expert_resident_ram_bytes` | int \| null |  |
| `expert_resident_ssd_bytes` | int \| null |  |
| `ple_logical_bytes` | int \| null |  |
| `ple_allocated_bytes` | int \| null |  |
| `ple_mapped_bytes` | int \| null |  |
| `ple_resident_unique_bytes` | int \| null |  |
| `ple_ssd_only_bytes` | int \| null |  |

Mapped bytes are not residency. Replicas add physical allocation, not logical coverage.

### 4.4 Lifecycle events

Telemetry document includes an `events[]` array. Each event:

| Field | Type | Meaning |
|---|---|---|
| `event_id` | string |  |
| `kind` | enum | `eviction \| reload \| preemption \| resize \| refusal \| recompute` |
| `started_ns` | int |  |
| `ended_ns` | int \| null |  |
| `duration_ms` | number \| null |  |
| `before_used` | int \| null |  |
| `after_used` | int \| null |  |
| `before_capacity` | int \| null |  |
| `after_capacity` | int \| null |  |
| `reason` | string \| null |  |
| `source` | string |  |

Timing is emitted only when the server emits it; no client interpolation.

### 4.5 Trajectory time series and report consumption

- `measurements[].telemetry` contains the normalized fields above.
- `run.telemetry` contains the provider document.
- HTML and Markdown consume one normalized model and render:
  - KV / expert / compaction series
  - raw/spec
  - per-block, per-category, per-C tables
  - per-agent tables
  - errors
  - recommendation
- Missing values render as `not supplied (reason)`, never as zero or an invented series.

## 5. G5 — Client RunResult propagation

`betterbench/client.py:RunResult` already carries `ttft_ms`, `ttfa_ms`, `wall_ms`,
`update_gaps_ms`, `raw_delivery_gaps_ms`, `chunking`, `tokens_per_update`, `n_chunks`,
`decode_wall_ms`, `reasoning_tokens`, `answer_tokens`, `reasoning_source`, `finish_reason`,
`terminal_status`, `completed`, `partial`.

Trajectory `_valid_measurement` must copy these fields into each measurement. Fairness must then
reduce them with these rules:
- `ttfa_ms` summary: value or null with reason; include `ttfa_n`.
- ITL/update-gap summary: reduce all turn gap arrays together with `n_gaps` and `n_turns`; never
  take a mean of per-agent means.
- `itl_ms` is reported only when `chunking == "per_token"`; otherwise null with reason.
- `wall_s` is shared recorder wall time, never summed per-request durations.

## 6. G7 — SystemSampler in trajectory

`_cmd_smart_trajectory` must construct `sysmetrics.SystemSampler`, start it before the run, stop
it after, and store `doc["system"]`. `run_trajectory` must accept and propagate it or wrap the
run in start/stop. Sampler phase tags must include at least `trajectory`.

Sampler output fields: CPU utilization (system and process tree), CPU seconds, RAM, swap, page
faults, SSD bytes/s, IOPS, latency, queue, PCIe bytes/s, topology, sampling interval,
missing reasons. Client hardware is never labeled as server hardware.

## 7. G8 — Admission, hold/rotation and CLI

### 7.1 Admission policy

- `admission_policy`: enum `compaction_triggered | compaction_staggered | initial | staggered | time | pressure`.
- Default (resolver): `compaction_triggered` for legacy profiles; the canonical
  `general-standard` profile (`config/general-standard.json`) declares
  `compaction_staggered` with `admission_fill_ratio: 0.25`.
- `compaction_triggered`: admit the next agent only on the first successful compaction of the
  most recently admitted agent.
- `compaction_staggered`: do **not** admit directly at compaction; wait until the most
  recently admitted agent has completed its first successful compaction **and** its
  context fills to `admission_fill_ratio * effective_trigger_tokens` (default ratio
  `0.25`, i.e. 50k of a 200k trigger). This keeps session sizes realistically
  staggered instead of starting all sessions at ~0 and growing to 200k together.
- Alternatives are explicit and never silently substitute for the default.
- `run.admission_policy`, `run.admission_fill_ratio` and
  `run.admission_fill_threshold_tokens` are echoed in the document.

### 7.2 Hold / rotation

- `hold_policy`: enum `hold | rotate`.
- `hold`: no new logical ids; existing agents continue cycling.
- `rotate`: retire an ended agent and create a replacement with a new monotonic id and nonce;
  record the rotation.
- `trigger_event_seq`: recorder seq of the compaction that triggered admission.
- `trigger_agent_id`: id of the agent whose compaction triggered admission.
- Rotation before the last-admitted agent's first compaction is rejected.

### 7.3 CLI and output

- `--profile` overrides use documented precedence and are persisted in resolved config/hash.
- Canonical trajectory profile: `general-standard` (`config/general-standard.json`):
  blocks prose (Odyssey fixture), struct, conv, code, raw; `turns_per_block=3`;
  `block_increment_tokens=40000` (switch type every 40k); `requested_trigger_tokens=200000`;
  `compact_to_tokens=16384`; `cx=4`; `admission_policy=compaction_staggered` with
  `admission_fill_ratio=0.25`. `--trajectory`/`--trajectory general-standard` selects it;
  `trajectory-general` remains a legacy alias file.
- `--out` writes at least `.json`, `.html`, `.md` and a provenance sidecar.
- Provenance sidecar fields: profile hash, server meta, telemetry artifact path, synthetic flag,
  git commit, corpus hash, capability decision, power log path.
- `--no-html` writes Markdown only; existing `--out` path semantics are preserved.
- Additive SOTA flags (2027-01-02): `smart-run --csv/--csv-out DIR` and
  `power-attach --csv/--csv-out DIR` write `measurements.csv` + `rollups.csv`
  from the same normalized document; `run/smart-run --no-top-k` omits `top_k`
  from chat-completions payloads for openai-responses compatibility and records
  the omission in `request_compatibility.top_k_reason` + resolved profile hash.
  Default behavior is unchanged when the flags are absent.

## 8. G9 — Cancellation and OOM

- `cancel_event` and callable `cancel_flag` are accepted by `run_trajectory`.
- Cooperative stop never aborts an in-flight `stream_chat`.
- `asyncio.CancelledError` from `stream_chat` is caught, completed measurements are retained,
  tasks are cancelled and gathered, `run_ended` is emitted, and `validate_smart_run` returns `[]`.
- Pre-start cancellation yields `status = "skipped"` and zero HTTP calls.
- OOM/refusal detection uses explicit signals: HTTP 429/507/503, `basalt_kv_refused_total`,
  `CUDA out of memory`, or refusal text. A generic context error is not an OOM.
- First refusal latches `admin_lock`; no further `session_admitted` events occur.
- CLI wires SIGINT to `cancel_event`. No process kill is used.

## 9. G10 — ABBA and Pareto

- ABBA order is exactly `A1, B1, B2, A2` per cycle.
- Strict matching requires corpus hash, config hash, hardware note, arm identity and block identity.
- Missing `A2` or `B2` yields `null` plus reason. No unweighted mean fallback.
- Pareto uses one chosen X metric (`prefill tok/s` or `decode tok/s`) across all variants.
  Variants lacking it are listed in `pareto_missing`, not mixed.
- Pareto Y metric is `energy_per_token_j` if any run has it, else `mean_power_w` if available,
  else null.
- Stage energy/token uses matched denominators; no unweighted arm mean fallback.
- Additive ABBA statistics (2027-01-02): complete A1,B1,B2,A2 cycles are paired
  per cycle; report 95% CI on paired differences, noise floor
  `max(|A1-A2|/A, |B1-B2|/B)` and explicit `inconclusive` when too few cycles,
  CI crosses zero or spread exceeds the noise floor. Incomplete metric cycles
  set all means/deltas/CI to `null` plus reason (no partial-cycle means).

## 10. G11 — Report layout and screenshot evidence

- Single report order: executive overview first (model, checkpoint, engine, hardware, what was
  tested, key metrics, comparisons, critical limits, recommendation with evidence), then
  category/C table, time series, KV/expert/compaction, raw/spec, energy/W/Pareto/ABBA,
  per-agent, setup/provenance/errors. Compact setup below results.
- Synthetic status is visible in header and provenance.
- 390 px rendering: adaptive tick count/spacing, no adjacent SVG tick overlap below 2 px, y labels
  not clipped, effective tick font at least 10 px, axis captions present.
- Screenshot evidence covers populated and missing-data reports at 1600, 1024 and 390 px using
  Playwright or documented Edge/CDP fallback. Evidence lives under `docs/evidence/`, never `/tmp`.
- `visual_review.md` records per-viewport pass/fail, reviewer and tool version. No certification
  from HTML source or test totals alone.
- Additive accessibility (2027-01-02): every loop-forever animated GIF carries a
  visible keyboard-accessible Pause/Play control (`>=24x24 px`, `aria-pressed`),
  starts on a static first frame without JS, and respects reduced-motion via CSS;
  every SVG chart has a `<details>` data-table/text equivalent. HTML remains a
  single offline file with zero external resources.

## 11. Test oracle summary

Minimum oracles for implementation review:
- G1: injected fact survives compaction; `quality_verified` true only with captured text;
  missing verifier gives null rates and null energy, never zero.
- G2: `turns_per_block=3` produces repeated real turns and growing `prompt_tokens`; monotonic
  turn ordinals; `delta_context_tokens` null on missing prompt count.
- G3: unverified spec-off claim downgrades to `unknown`; RAW excluded when unsupported.
- G4: demand hit rate from counter deltas; missing counters give null with reason.
- G5: `ttfa_ms` and gap fields propagate from client result to fairness summary.
- G7: trajectory document contains `system` with honest missing reasons.
- G8: default admission remains compaction-triggered; `--out` emits HTML/MD/provenance.
- G9: cancellation before start skips with zero calls; OOM distinct from context limit.
- G10: incomplete ABBA cycle gives null, not a mean fallback.
- G11: populated and missing-data screenshots at 390 px with no tick collision.

## 12. File ownership plan

| Lane | Owns | Must not edit |
|---|---|---|
| Lane T | `betterbench/trajectory.py`, `betterbench/cli.py`, `config/trajectory-general.json` | Lane S files, tests |
| Lane S | `betterbench/server_kv.py`, `betterbench/fairness.py`, `betterbench/b4_report.py`, `betterbench/html_report.py`, `betterbench/report.py` | Lane T files, tests |
| Test lane | `tests/**`, `docs/evidence/**`, visual review notes | Production code except test fixtures |
| Docs lane | `docs/CONTRACT-INTERFACE.md`, `docs/CONTRACT-STATUS.md`, backlog docs | Production code |

Shared read-only inputs: this document, `AGENTS.md`, measurement/architecture/session/telemetry docs,
corpus and config schemas. A lane needing a new field must update this document first, then its
owned code. No two lanes may edit the same file. Lane T owns CLI flags and trajectory config;
Lane S owns report schema and rendering. Tests are owned only by the test lane.

## 13. SOTA additive extensions (2027-01-02)

These fields extend the contract additively after owner approval of P0-1 (outcome/state
verifier) on 2027-01-02. All `null` rules from §0 still apply; no field is zero-filled.
Research mapping and sources: `docs/evidence/SOTA-RESEARCH-20270101.md`.

### 13.1 Quality outcome verifier and `pass^k`

- `quality_probes.verifier` additionally accepts `declared_outcome | outcome_verifier`.
- `quality_probes.declared_outcome` (and per-block `outcome`/`expected_outcome`, or
  declared corpus JSONL outcome metadata) may declare `expected` / `reference` /
  `reference_outcome` / `expected_terms` / `target`, optional `expected_state`/`state`,
  `regex`, `match` (`normalized_contains | all_terms | any_term | exact`) and selectors
  `by_prompt_id | by_block_id | by_fixture | by_category`. Declarations are explicit;
  they are never inferred from prompt category or `_filler`.
- Measurement additive fields: `declared_task_key` (only when a real declaration exists,
  otherwise `null`), `outcome_check` (status/reason/basis/source/declaration_source,
  expected/matched/missing terms, match/state/regex checks, observed excerpt).
  `quality_verified` / `quality_verified_source` / `retained_facts` remain the tri-state
  quality fields; fact probes stay separate.
- Fairness/summary additive fields: `pass_pow_k`, `pass_pow_k_k`, `pass_pow_k_reason`,
  `pass_pow_k_groups`, `pass_pow_k_all_passed`, `pass_pow_k_unknown_groups`,
  `pass_pow_k_by_k`, `pass_pow_k_basis`, `pass_pow_k_known_only`,
  `pass_pow_k_known_only_groups`, `pass_pow_k_known_only_reason`. If any group is
  unknown, headline `pass_pow_k` is `null` + reason; a known-only value may be shown
  only with its explicit known denominator. Fewer than 2 repetitions -> `null` + reason.
  With mixed group sizes the headline uses the largest declared `k`; unknown groups
  at smaller `k` remain visible in `pass_pow_k_by_k` and `pass_pow_k_unknown_groups`.

### 13.2 Multi-engine telemetry mapping

- `server_kv.py` declaratively maps `engine_metric_map` for `basalt | vllm | sglang | dcgm`
  onto the existing normalized fields plus additive fields: `engine`, `engine_metric_map`,
  `field_sources`, `metric_types`, `field_reasons`, `validity`, `requests_running`,
  `requests_queued`, `requests_swapped`, `kv_cache_usage_ratio`, `prefix_cache_queries_total`,
  `prefix_cache_hits_total`, `prefix_cache_hit_rate` (+ `_basis`/`_reason`),
  `kv_block_evictions_total`, `kv_block_reuses_total`, `kv_block_lifetime_mean_s`,
  `kv_block_idle_mean_s`, `kv_block_reuse_gap_mean_s`, `gpu_framebuffer_*`, `gpu_power_w`,
  `gpu_energy_mj_total`, `gpu_util_pct`, `gpu_temp_c`, `field_aggregation`, `gpu_count`.
- `# TYPE` semantics (counter vs gauge vs histogram) and `model_name`/`engine`/`tp_rank`
  scope guards are applied; ambiguity -> `null` + reason. Expert-tier/PLE counters are
  never invented for engines that do not emit them.
- Multi-series aggregation is explicit in `field_aggregation[field] = {aggregation, rows,
  gpu_count[, by_label, reason]}`: bytes/power/energy may sum; temperature/util use `max`;
  ambiguous ratios -> `null` + reason. Stale samples null all additive fields and record
  reasons; stale values are never displayed as fresh.
- Trajectory `_observe_telemetry` propagates all additive fields to snapshots/measurements.

### 13.3 Compaction prefix-cache disruption and critical-path share

- Compaction entries add `prefix_cache_hit_rate_pre`, `prefix_cache_hit_rate_post`,
  `prefix_cache_hit_rate_drop` (+ `_reason`), `prefix_cache_pre_source`,
  `prefix_cache_pre_basis`, `prefix_cache_post_basis`, `prefix_cache_hit_rate_drop_basis`,
  `prefix_cache_counters_pre`, `prefix_cache_counters_post`, `prefix_cache_counter_delta`
  (`queries_delta`, `hits_delta`, `hit_rate`, `window`, `basis`/`reason`),
  `compaction_wall_ms`, `compaction_critical_path_share` (+ `_reason`).
- Disruption is derived from monotonic counter deltas between the pre sample and the first
  post-compaction sample (or an explicitly reported interval rate). The difference of two
  cumulative server-lifetime ratios is never presented as disruption. Reset/wrap, zero
  queries, hits > queries or missing counters -> `null` + reason.
- `compaction_critical_path_share` is the union of compaction intervals divided by the
  measured session wall window/span, never a sum of overlapping turn durations. Without
  interval evidence -> `null` + reason with basis.
- Fairness/summary mirrors `prefix_cache_compactions_total`, pre/post/drop, `drop_max`,
  `compaction_critical_path_share` (+ `_reason`/`_basis`).

### 13.4 SLO goodput and energy transparency

- Config `slo: {ttft_ms?, tpot_ms?, e2el_ms?}` is declarative and optional; no threshold
  gates or failure policy. Errors count as SLO misses.
- Fairness/summary additive fields: `slo_declared`, `slo_thresholds`, `slo_goodput_per_s`
  (+ reason), `slo_attainment_pct` (+ reason), `slo_qualified_turns`, `slo_evaluated_turns`,
  `slo_error_turns`, `slo_miss_turns`, `slo_missing_metric_turns`, `slo_by_metric`
  (`threshold_ms`, `turns_total`, `evaluated`, `met`, `missed`, `missing`, `error`,
  `attainment_pct`, `attainment_pct_evaluated`, `denominator_check`), `slo_basis`,
  `slo_reason`. These stay strictly separate from contract `useful_completions_per_s`.
- Energy transparency (fairness): `gross_energy_j`, `energy_per_output_token_j` (matched
  productive output-token denominator; `excluded_from_aggregates` turns such as
  unsupported RAW are excluded), `isl_tokens_distribution`, `osl_tokens_distribution`,
  `isl_tokens_median`, `osl_tokens_median`, `energy_boundary` (`gpu_board`),
  `non_gpu_energy` (`not_measured`), `energy_non_gpu_caveat`, `energy_denominator`.
  Non-GPU energy is not measured, not zero.

### 13.5 Report, CSV and claim type

- One normalized model feeds HTML, Markdown and CSV. CSV sidecars `measurements.csv` and
  `rollups.csv` carry explicit `*_reason` columns; missing values are never silently
  dropped. Rollups include `unknown_turns`, `compactions`, `refusal_events`,
  `cancellation_events`, `energy_j` (+ reasons) and read actual model values.
- Executive overview adds `claim_type` (`controlled_comparison | native_exact | api_timing
  | strong_elicitation`), `claim_type_reason`, `budget_limits`, `budget_limits_reason`.
  Default is honestly `api_timing`; `native_exact` only with verified evidence.
- SOTA quality/telemetry section renders P0-1/P0-3/P0-4/P0-6/P1-9 fields from the same
  normalized model with null+reason everywhere.

### 13.6 Optional NVML cumulative-energy counter path (`power_counter.csv`)

- Separate additive artifact, never mixed with the 8-column 1-Hz CSV contract or the
  trapezoid `power_energy` fields. Header `timestamp,uuid,energy_mJ_total` (UTC-Z),
  producer may write `INVALID_COUNTER_GAP` markers (skipped and counted).
- Standalone producer `tools/g2/power_counter_sidecar.py` (stdlib + ctypes NVML,
  `--uuids --out --interval --duration/--until-file`): reads
  `nvmlDeviceGetTotalEnergyConsumption` raw mJ per UUID, writes gap markers on failed
  query ticks, fails closed before opening output on identity/init errors and publishes
  atomically (existing output immutable).
- `betterbench power-attach --counter-log CSV` (alongside required `--power-log`)
  attaches `power_counter = {series, energy, crosscheck_vs_trapezoid}` and records
  `counter_log_path` in provenance. `energy` windows carry `method="counter_delta"`,
  `basis` (NVML mJ delta with linear boundary interpolation), per-GPU delta/coverage,
  `coverage_fraction` (clipped to sample span; no extrapolation; worst-GPU rule: a
  missing/reset GPU contributes `0.0` coverage), and `reason`.
- Reset/wrap (counter decrease strictly overlapping the window) -> `energy_j=null`
  with reason `counter reset/wrap in window`; a reset ending exactly at `start` or
  starting exactly at `end` does not poison the window. Partial/missing GPU ->
  `null` with `gpus_missing`. Duplicate `(uuid,timestamp)` rows keep the first and
  are counted.
- `crosscheck_vs_trapezoid` reports `comparable`, `absolute_diff_j`,
  `relative_diff_pct` or `reason`; comparable only when both windows have full
  coverage and equal duration, and it never overwrites either energy value.
- SOTA report view exposes the block as `sota.power_counter` and renders its
  rows in HTML and Markdown only when `power_counter` is present; existing
  `power_energy`, fairness fields and CSV sidecar columns stay trapezoid-based.

### 13.7 Owner report fields and basalt-bench side-by-side comparison

- **E2E / FT2T:** concurrency rows record per-request `wall_ms` (client request start
  to stream end) and `decode_wall_ms` (first token to last token delivery);
  `report.single_rows`/`concurrency_rows` expose `e2e_p50_ms`, `e2e_p95_ms`,
  `ft2t_p50_ms`, `ft2t_p95_ms` (null when absent). The unchanged golden HTML stays
  byte-identical; Markdown tables append E2E/FT2T columns, and B4 overview renders
  the shared normalized latency table (`deltas: single_stream`/`concurrency`,
  nearest-rank p95). B4 `overview.latency` is the same model for HTML and Markdown.
- **Provider / model / version:** `run --provider` and `smart-run --provider`
  store `env.provider` / `run.provider`; reports show provider (or `not supplied`
  + reason), model name, BetterBench version and git revision. Smart-run and
  trajectory documents now record `betterbench_version` and the client `machine`
  block (`tools.betterbench`).
- **PC info / engine params / swapping:** `overview.client_pc` (client host, CPU
  model/logical CPUs, GPU names + power limit when available from the system
  sampler, mean 1-min load + CPU %, swap used mean/min/max/delta, memory free) and
  `overview.server_pc` (server host/CPU/GPU names, per-GPU power limit/draw/VRAM
  snapshot, 1m/5m/15m load snapshot from server-adapter metadata). Missing values
  stay null with reasons. `overview.engine_params` exposes `pool_workers`,
  `engine_flags`, `kv_cache_caps`, `spec_flags`, `max_running`, `max_queue`, `kv`,
  `ple_io`, etc. `overview.swapping` combines client swap growth delta with
  server `requests_swapped` (null + reason when telemetry lacks it).
- **parity comparison:** `betterbench compare-basalt-bench --betterbench RESULTS
  --native NATIVE_JSON [--json] [--out PATH]` (`basalt_compare.py`) parses native
  `basalt-bench -o json` and BetterBench parity results (`compat` or derived via
  `compat.build_compat`), compares per-fixture and weighted decode t/s plus
  prefill rows, and renders both values side by side. It always records
  `matched_ab_claim: false` and states the method difference (client HTTP vs
  engine-internal native + fresh engine process); missing values stay null with
  reasons. Differing category sets set `category_sets.same: false` plus a
  weighted-comparison caveat. `scripts/run-parity-both.sh` supports
  `PHASE=betterbench|native|compare|all` and refuses the native phase without
  `CONFIRM_NATIVE_GPU_FREE=1`.

# Universal execution plan v1

Extends [DESIGN](DESIGN.md) and [METHODOLOGY](METHODOLOGY.md). For new measurements [v4](MEASUREMENT-V4.md) takes precedence. [Evidence](AUDIT-LEDGER.md) at 60c4f2e. All names below are proposed interfaces. No second CLI, benchmark driver, scheduler per engine or name-based execution dispatch.

## Resolution

cli.cmd_run and cmd_ab → config.resolve_plan(config, profile, explicit_args, corpus_index, capabilities) → immutable RunPlan → runner.run_plan(plan, adapter, sink, clock). Keep existing public coroutines as compatibility entry points compiling a subset. Extract single request work from _one, prefill_sweep.one, run_session and paired_ab.call into a common execute_step. One event loop per run, one bounded executor for blocking HTTP, no nested asyncio.run or executor replacements per phase. Native benchmark is an opaque ordered block handled by adapter.invoke, comparable only at its emitted granularity. Preserve native results, no second implementation.

Priority low to high: Config defaults, supplied legacy config, selected profile defaults, phase overrides, workload overrides (legacy Prompt.temperature wins over legacy run temperature), explicitly supplied CLI fields, scoped --set phases.ID.path=JSON last. Conflicting explicit values at same priority fail. Exact fixture invariants checked after resolution, incompatible overrides require switching comparison class. Objects merge by field, lists replace, null clears nullable fields only. Explicit false valid. Reject unknown keys, duplicate JSON keys/IDs, nonfinite numbers and method names. Legacy files warn on unknowns, whitelist dataclass fields. Keep --quick existing fill behavior for legacy calls only, reject ambiguous simultaneous profile shorthand. Legacy decode, concurrency, prefill and cache flags compile in existing order, cache last. No corpus required for synthetic-only phases. Keep old scoring weights separate from traffic weights.

Canonical effective JSON UTF-8 sorted keys, compact separators, normalized units and explicit defaults, finite decimal representation, full SHA256 via env.py (not content_hash short ID). Hash ordered selections, generator versions and seed, synthetic descriptors, corpus and template digests, validator versions and adapter semantics. Separately record realized trace digest, run nonce namespace, build manifest digest and capability decisions. Credentials supplied out of band. Hash semantic redacted inputs, exclude wall times and paths to output. Redact URLs, notes, headers, stderr and free text before export.

## Example future profile (contract illustration)

```json
{
 "profile_version":1,"id":"pressure-example","seed":17,
 "defaults":{
   "transport":"chat","mode":"dynamic","order":"weighted",
   "workloads":[{"ref":"v1/code","weight":3},{"ref":"v1/reasoning","weight":1}],
   "load":{"levels":[1,2,3,4],"sessions":4,"start":"staggered","interval_s":3,"arrival":"closed","keep":"active"},
   "context":{"start":50000,"target":200000,"max":245760,"compact_at":200000,"compact_to":32000,"cycles":2,"overflow":"skip"},
   "generation":{"max_output":1024,"tool_reserve":2048,"thinking":"off","spec":"inherit","temperature":0.2,"grammar":null,"template":"manifest"},
   "budget":{"turns_per_session":80,"session_output":60000,"phase_output":200000,"duration_s":1800,"repeat":1,"loop":true,"stop":"first"},
   "cache":"warm","telemetry":{"interval_ms":500,"providers":["pool","gpu","expert"]},
   "export":{"series":true,"summary":true}
 },
 "phases":[
  {"id":"seed","load":{"levels":[1],"sessions":1},"budget":{"turns_per_session":1}},
  {"id":"grow","continue_from":"seed","pressure":{"targets":[0.5,0.75,0.9],"hold_s":20,"timeout_s":300,"on_missing":"skip"}},
  {"id":"release","continue_from":"grow","actions":[{"op":"compact","selector":"oldest"},{"op":"end","selector":"newest"}],"budget":{"turns_per_session":1}},
  {"id":"recover","continue_from":"release","load":{"levels":[1],"keep":"idle_retained"},"budget":{"duration_s":60}}
 ]
}
```

All counts positive integers except explicit zero warmup, zero cycles or zero start. levels positive ordered list, no built-in maximum. sessions total available, level limits simultaneous requests. In independent sweeps reset between levels. In continued trajectories levels admit up to the requested active count and preserve prior sessions, actions run once on entry, selection by stable ID on ties. A level increase starts available sessions only, explicit rotate may create replacements with new IDs. Pressure targets apply in order across the trajectory, independent of level count, advance level at each reached target or documented timeout, remaining levels use remaining budget. A target unmet at final level ends censored. Hold time starts only after actual stable occupancy. Record actions versus observations including non-release.

Support ordered, shuffle without replacement per cycle, and weighted with replacement (finite nonnegative weights, positive total). Workload resolves to corpus version/category/id or synthetic generator with overrides. Mode replay uses frozen ordered requests, offsets, tool results and supplied histories with output validation. Dynamic regenerates history. Timing-independent choices indexed by (seed, phase, repeat, session, turn, draw purpose) using versioned PRNG and stable sorted candidates. Precompute planned decisions lazily by index, log realized ordering. Independent fresh cache nonce namespace separate from PRNG. Exact workloads disable nonce. Do not promise identical dynamic outputs or wall-dependent schedules.

## Scheduler and budgets

```text
resolve and validate all references, capabilities, capacities and budgets
for arm block, repeat, phase in resolved order:
    restore or initialize session registry and counters
    mark warmup and measurement boundary
    while eligible admissions or pending work:
        consume completions and timers, settle reservations, update pressure
        apply transitions and stop rules, persist committed turn boundaries
        choose next due session fairly among ready sessions
        reserve context, output and phase budget atomically before submission
        submit through bounded transport or wait for next event
    drain or cancel with deadline, close series, checkpoint and reduce
finally close streams, join workers and collectors, publish partial status
```

No busy wait. One outstanding turn per session. Synchronous barrier, sequential after predecessor, or staggered offsets. Closed loop resubmits after completion plus think time, open loop schedules fixed, exponential or trace arrivals on absolute time, records lag and bounded queue overflow, never quietly converts overload to closed loop. Use round-robin within due groups and sequence as tie-breaker. Record blocked/failed slots. Lower C drains excess without killing active turns. Share warmup only within identical build/model/template/cache/placement strata with explicit permission. Isolate cold trials, never warm their prefix by a probe. No automatic server mutation.

Dry-run resolves without sending prompts. Show expanded phase/arm counts, context headroom, expected and upper input/output tokens, estimated storage, capacity unknowns and costs. For each phase bound attempts by repeats × sum over levels of admitted sessions × turn cap plus warmups, compactions, retries and separate action allowances. Bound generated tokens by minimum of applicable turn, session and phase caps, include tools as input. For time-only loops show unknown count and rate-based scenarios. Estimate duration using matched historical TTFT and decode distributions, simulated slot availability and ordered barriers, label assumptions, no fixed promise. Reject unbounded soak unless explicit manual cancellation mode with checkpoint interval. Stop on first exhausted applicable cap, explicit all-of soft goals never override safety caps. Reserve maximum generation before dispatch, refund evidenced unused tokens, hold unknown usage at maximum. Record actual overrun and drain separately. Unknown model capacity blocks unsafe growth.

## Templates are data under config/profiles/

|Template|Declarative choices|
|---|---|
|basalt-exact|native block, pinned three fixtures, original order/warmup and cache contract, optional separate grammar|
|basalt-scalability|same native block over supported levels, separate homogeneous API sweeps for text fixtures|
|sglang-serving|fixed trace, explicit backend and matching traffic convention per [source review](UPSTREAM-REVIEW.md)|
|raw|spec off with capability proof, otherwise unsupported, pair with identical spec-on workload|
|quick-agent-mix|one short homogeneous pass per selected category plus weighted mix C1/2/3/4, exploratory tails|
|full-agent-mix|same primitives, independent repeats, long sessions and quality checks, optional C6/8/12/16 or arbitrary positives|
|sustained|duration/repeat and rotation overrides, bounded ongoing collection|
|elastic-kv-pressure|continued seed, ramp, hold, release, recovery, regrow and matched pool arms|
|paired-ab|arm ordering and shared trace, native ABBA or balanced API pairs, no independent scheduling code|

Allow conv, prose/Odyssey once, struct, code, SQL, review, debugging, file_edit, reasoning, tool replay, summarization and compaction in homogeneous or mixed phases. Keep Odyssey distinct from generic prose examples by fixture ID. No implicit duplicate weights. Comparison modes engine isolation (same weights/quant, workload, cache, sampling, resources), quant isolation (same engine), and best deployment (declared differing stack). Report deviations and reject incompatible ranking.

## Recovery

Extend runs.allocate_run_dir and cli._atomic_write. Stream immutable numbered events segments with schema, epoch, last sequence and checksum. Flush, fsync, rename within directory, then atomically replace index and checkpoint, sync directory where supported. Cursor stores plan, manifest and trace hashes, committed segment offsets, budget reservations, IDs, RNG counters, active generation, pending attempts, phase and arm. No raw history in public artifacts. Dynamic resume needs opted-in protected local state or reproducible reconstruction, otherwise mark nonresumable and start a fresh labeled block. Verify digests and complete segment boundaries, ignore orphan tail, deduplicate by attempt and seq, mark unresolved attempts interrupted. New clock epoch, revalidate cache and placement, rebuild separately, never join monotonic times across processes. Restart interrupted ABBA block wholly. On cancellation stop admissions, close sockets with bounded timeouts, retain partial results and release resources even on collector errors. Next see SESSIONS and TELEMETRY.

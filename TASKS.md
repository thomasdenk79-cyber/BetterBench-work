# Implementation backlog · 54 tasks

Status reconciled against HEAD `1cafba7` on 2027-01-01. The original 54 rows remain the
dependency plan; their statuses are no longer "all open". See
`docs/CONTRACT-STATUS.md` and the reconciliation section below. Binding sequence after owner
approval. [Review](REVIEW.md) · [metrics](docs/MEASUREMENT-V4.md) · [plan](docs/ARCHITECTURE.md) ·
[sessions](docs/SESSIONS.md) · [telemetry](docs/TELEMETRY.md) · [external fixtures](docs/PRESSURE-EVIDENCE.md)
at 8efefee. Definitions, pseudocode, units and null behavior in these documents are part of each task.

Rows are topologically ordered, dependencies are AND. S approximately half to one engineering day, M one to two, estimates exclude hardware queues. Paths relative to betterbench/ except root docs, config, tests, tools, pyproject.toml and root Markdown. New symbols/files are planned. Test column X means add or extend tests/test_X.py and run python -m pytest -q tests/test_X.py. Each row is one independently reviewed commit with failing fixture first, regression command, recorded outcome and owner. Different agents touching the same file serialize edits or rebase and rerun. No edits to adjacent engine repositories.

|ID|Needs|Size|File and interface|Change|Test|Acceptance oracle|
|---|---|---|---|---|---|---|
|M01|-|S|cli.py main, cmd_ab, _load|Use absent sentinel for max_pairs and mde, Config defaults only if absent|auth|config=2 sends at most four measured calls, explicit CLI=1 overrides, absent uses 200|
|M02|-|M|client.py RunResult, _Timeline.add|Store monotonic event bounds and seq in ns via injected clock|measurement_core|role, simultaneous updates, usage trailer and failed response preserve order and end|
|M03|M02|M|client.py _finalize, runner.py _effective_tokens|Validate channel counts, provenance and first bundle per v4|measurement_core|bool, negative, zero, missing, n=10 b=4 and unknown b never promote chunks|
|M04|M02|M|client.py stream_chat_sync, tools/mock_server.py make_handler|Parse terminal and tool frames, sanitize errors and expose partial status|reasoning_split|tool only, EOS, length, abort, timeout, malformed EOF, SSE error after 200 and 500 retained|
|M05|M03 M04|S|client.py delivery_gaps, report.py run_gaps_ms|Separate legacy grouping from raw delivery and native ITL|chunk_gaps|0.4 ms updates retained, fused events have no token ITL|
|M06|M03 M04|M|metrics.py reduce_intervals, runner.py concurrency_sweep|Compute paired populations, span, union, E2E, occupancy|windows|C1/2/4/16 and staggered oracle in MEASUREMENT-V4, failures change drain only|
|M07|M06|M|metrics.py reduce_steady|Select bounds, bucket timed counts and expose coverage|windows|ties, gaps, burst on boundary, missing deltas, no plateau all follow contract|
|M08|M05 M07|M|__init__.py RESULTS_SCHEMA, config/results.schema.json, schema_check.py validate_results|Define v4 envelope and normalized v1–3 read view, gate writer until integrated|migration|roundtrip v4, preserve original bytes, reject invalid clock, bool schema and nonfinite fields|
|M09|M08|S|cli.py cmd_compare, gallery.py compare_band and pair rendering|Drop positional inference, retain descriptive deltas|gallery|reordered arrays and deleted pass never produce CI or winner|
|M10|M01 M05|M|runner.py paired_ab, metrics.py paired_compare|Persist pair IDs, order, attrition and metric-specific eligibility|ab_sign|one missing gap preserves throughput, mismatched and duplicate pairs rejected|
|M11|M10|M|metrics.py _t_crit, paired_ci_halfwidth_pct|Implement fixed block inference, validate reference quantiles, label adaptive exploratory|pair_band|df=1 at .95 ≈12.706, reject unsupported confidence, one block insufficient|
|P01|M01 M08|M|config.py Config.load, config/profile.schema.json|Strict v1 typed phases and legacy whitelist|profiles|unknown field/method, nonfinite, zero levels, duplicate ID rejected, default and deep_prefill accepted|
|P02|P01|M|cli.py _phase_overrides, config.py resolve_plan|Compile legacy run/ab switches and scoped overrides|phase_selection|false vs absent, array replace, cache last, synthetic-only, conflicting overrides and legacy quick|
|P03|P02|M|env.py corpus_content_hash, corpus.py Prompt, prefill.py and multiturn.py descriptors|Port selected #11 descriptors/seed/order and digest plan|measurement_core|same effective config same full digest, changed synthetic depth/order changes hash, no credentials|
|P04|P03|S|cli.py cmd_run, config.py estimate_plan|Dry-run request, token, storage and timing envelope|profiles|count ABBA and compactions, time-only unknown, zero HTTP and zero output directory|
|P05|P02 M04|M|adapters/base.py describe/count/invoke/observe, client.py probe_endpoint|Versioned capability results, generic chat defaults|capabilities|absent grammar and unverified RAW unsupported, HTTP credentials scoped|
|P06|P05 P03|M|adapters/chat.py count, client.py get_model_context|Port #11 count_tokens/tokenize logic gated by capabilities|token_count|transient retry, permanent negative scoped to model/template, flat text approximate, no timed probes|
|P07|P03|M|corpus.py load_corpus, config/workloads/ and docs/CONTRIBUTING_PROMPTS.md|Add versioned SQL, review, debug, tool, compaction fixtures and validators|workloads|v1 hash unchanged, duplicate Odyssey rejected, faulty answer fails expected assertion|
|P08|P07|M|runner.py iter_steps|Indexed seeded order and independent nonce namespace|schedule|reordered completions preserve intended draws, zero weight excluded, exact IDs unchanged|
|P09|P08 P05 M06|M|runner.py run_plan, _one, single_stream, prefill_sweep|Unify dispatch and bounded executor, reuse cold prefill|concurrency_executor|one scheduler spy for legacy single, prefill and sweep, no starvation beyond default thread cap|
|P10|P09|M|runner.py admission_events|Barrier, stagger, sequential, closed and timed open arrivals|schedule|fake clock checks lag, overflow, actual peak, fairness and lower-level drain|
|P11|P10 P04|M|runner.py reserve_budget, settle_budget|Atomic per-session and phase reservations, stop/drain|budgets|two simultaneous requests cannot overspend, unknown charged, timeout marks partial|
|P12|P11 M08|M|runs.py append_segment, cli.py _atomic_write|Persist hashed immutable segments then checkpoint|atomic_write|crash before and after rename leaves recoverable prefix and excludes orphan|
|P13|P12|M|runs.py resume_cursor, runner.py run_plan|Validate epochs, cancel and restore committed frontier|resume|reject changed plan, no duplicate attempt, interrupted arm restarted, workers joined|
|P14|P09 M11|M|runner.py paired_ab, config.py arm_blocks|Lower ABBA and balanced pairs to plan, separate compatibility API|ab_sign|four ordered observations form one block, missing build evidence prevents native claim|
|T01|P09 M08|M|telemetry/base.py Provider, Sample, sink|Versioned lifecycle, bounded writer, explicit source|collector|slow consumer records drops, close twice safe, transport exceptions leave no live worker|
|T02|T01|M|telemetry/clock.py align, delta|Offset, drift, interpolation limits, wrap/reset|clock|asymmetric delay, restart, duplicate, known-width wrap and gap flagged|
|T03|T01 P03|S|env.py fingerprint, telemetry/manifest.py collect|Separate client/server manifests and provenance|manifest|remote unknown never inherits client GPU, dirty tree and redaction survive export|
|T04|T02 T03|M|telemetry/gpu.py sample_nvml|Per-device clocks, power limits, energy, PCIe and topology|gpu|fake UUID pair, 100000 mW × 2 s = 200 J, gaps excluded, no inferred P2P|
|T05|T02 T03|M|telemetry/linux.py sample_process|Linux system and process tree CPU/memory|host|PID reuse, guest and RSS overlap, 2 core-seconds/s gives 200% and 25% on eight cores|
|T06|T05|M|telemetry/linux.py sample_storage|Physical disks, process logical I/O, ARC counters|storage|partition and parent counted once, 2 sectors=1024 bytes, ARC hit without SSD read|
|T07|T02 T03|M|telemetry/windows.py sample_host|Native process, memory and PDH disk counters|windows|fake inaccessible process and missing sensor yield null, imports optional on Linux|
|T08|P05 T02|M|adapters/basalt.py observe|Read documented Prometheus gauges by scope and refusal reason|basalt_metrics|mirror test_kv_metrics.py missing capacity, lifetime peaks, preempted and idle exclusions|
|T09|T08|M|telemetry/pool.py snapshot, transition|Map optional physical bytes, block flags, resize and stall events|pool|shared page once, resize with constant use, no token-to-byte guess|
|T10|T02 T03|M|telemetry/tiers.py attribute_demand|Exclusive tier and byte-weighted counters per family|tiers|mixed ranges, 1/1 plus 0/9 = 1/10, unknown coverage and zero denominator|
|T11|T10|S|telemetry/tiers.py settle_prefetch|Generation-scoped useful, wasted and outstanding bytes|tiers|two uses one transfer, eviction and unfinished fence conserved|
|T12|T10|M|telemetry/ple.py logical_coverage|File interval union, copies and encoding evidence|ple|replicated RAM/VRAM, sparse compressed file, mapping alone unknown, backing remains|
|T13|P05 P14 T03|M|adapters/basalt.py invoke_native, docs/BASALT-BENCH-COMPARABILITY.md|Import pinned native blocks and fixture ID digests|basalt_parity|three unconstrained plus optional grammar, seed/nonce, power, placement and exit mismatch flagged|
|T14|P06 P10|M|adapters/sglang.py describe, adapters/chat.py invoke|Reference traffic mapping, generic vLLM evidence only|serving|replay duration, TPOT and separate retokenized counts, unmatched boundary prevents parity|
|S01|P06 P11|M|multiturn.py init_session, prepare_turn|Rendered per-agent token budgets and disjoint seed material|multiturn|template overhead, actual count mismatch, independent prefix vs intentional sharing|
|S02|S01 M04 P07|M|multiturn.py commit_turn, client.py RunResult|Reassemble tool arguments, reasoning and ordered replay privately|tool_replay|fragmented IDs, outstanding result, unsupported reasoning and malicious tool text never execute or leak|
|S03|S02 P13|M|multiturn.py transition, runner.py concurrency_sweep and cache_sweep bridge|Registry for retained, active, resumed and rotated histories|sessions|C1→2→3→4 stagger, idle retained without residency, one in-flight per ID, restart new epoch|
|S04|S03|M|multiturn.py compact, prepare_turn|Preflight and transactional live or frozen replacement|compaction|128-token oracle, two cycles continue same ID, rollback invalid summary, no endless retry|
|S05|S04 P07|S|multiturn.py evaluate_retention|Fact probes and productive work separation|compaction|lost middle fact detected, pending tool preserved, replay has no invented summary latency|
|S06|S03 T09|M|runner.py admission_events, telemetry/pool.py pressure_state|Generic target band, dwell, timeout and hysteresis|pressure|40/100→80/100→80/160 resets dwell, stale capacity suspends, cap refusal checkpoints|
|S07|S06 S05 T10|M|metrics.py recovery_windows|Join pressure, expert displacement, release and recovery|pressure|delayed recovery, censored window and restart, replay same offered load, allocator release on fault|
|S08|S07 P14 T13 T14|M|config/profiles/*.json, pyproject.toml force-include|Ship nine data templates in ARCHITECTURE, all resolved by same runner|profiles|wheel and source dry runs, rename template IDs without changing dispatch, no engine fork|
|R01|M07 M09 S05|M|report.py single_rows, concurrency_rows, cache_rows and sample_gate|Shared v4 reducers, fairness, scale and denominators|sample_gate|n=499/500 p99, no C1, idle zero, unknown cache and unaligned row IDs|
|R02|R01 P14|M|report.py render_markdown/render_ab_markdown, cli.py cmd_report|Render measurement, arm and workload provenance|report_render|legacy and v4 goldens, separate RAW/spec, cold/warm, failed and unsupported|
|R03|R02 S07|M|html_report.py render_sections, gallery.py mismatch_chips, session.py|Mirror tables and pressure timeline, escape and limit served files|gallery|no CI for unrelated files, missing sensors and HTML payload safe, private cursor inaccessible|
|R04|T04 T06 T07 T11 T12 S07|M|telemetry/export.py write_cbo_summary, schema_check.py|REV17 reference and aggregate export with optional providers|cbo_export|roundtrip hash, attempt and generation, censored drops, absent codec aggregate-only, no prompts|
|I01|R03 R04 S08|M|cli.py cmd_run/cmd_ab, tests/test_integration.py|Enable v4 after end-to-end migration and recovery|integration|all templates through run_plan, SIGINT, OOM, legacy replay and bounded soak pass|
|I02|I01 M11|M|tools/self_test.py null_test, tests/test_inference.py|Fixed-seed coverage and instrumentation ABBA harness|inference|null distributions, drift, block attrition and collector cost recorded, adaptive claims disabled until validated|
|I03|I02|M|docs/METHODOLOGY.md, README.md, CHANGELOG.md, docs/DESIGN.md|Update examples, version boundary and publication checklist|integration|execute documented mock commands, record optional hardware skips and independent review, no stale parity statement|

## Integration and rollback

1. Land M corrections independently. Keep schema 3 archive fixtures, v4 behind explicit development selection until I01. No dual measurement implementations. If incompatible, revert dependent commits in reverse topological order, retain immutable results with their reader.
2. P tasks reuse #11 selectively, confirm upstream head before each port. Keep compatibility signatures and existing test expectations unless correcting documented defects. Roll back template data separately from scheduling. Schema or trace digest change invalidates checkpoints.
3. T tasks can proceed with fake providers. Unsupported native builds, deficient permissions, absent REV17 or unavailable device prevent live evidence only. Disable provider on error, keep null reasons and partials. S tasks depend on observation contracts, not actual GPU installation. Disable feedback on missing denominator. Never silently rerun a different profile.
4. R tasks share one summary. Keep old renderer fixtures. For I01 run python -m pytest -q and python tools/self_test.py from root, then install wheel in clean environment and repeat dry-run examples. No performance threshold for merge. Document absolute, relative, standalone and cumulative effects and reasons for any slowdown.
5. I02–03 follow [verification matrix](docs/VERIFICATION.md). Local/free/cheap implementation first, independent reviewer and tester per commit, premium only with authorization. No automatic PR submission.

## Status reconciliation (HEAD 1cafba7)

Legend: **B+T** = built and unit/mock-tested; **B+U** = built but unverified on live hardware;
**M** = genuinely missing; **P** = partial; **S** = superseded or redundant planned work.

| Task IDs | Status | Evidence / note |
|---|---|---|
| M01, M02, M03, M04, M05, M11, P12, R01 | B+T | Commits `72d1d18`/`61f8da4`, `379895c`/`b560f29`, `f3f22c7`/`1c15352`, `4bda63c`, `9d78cb8`/`a51ef7c`, `781bb7d`, `2cc0299`, `ac57131`; tests `test_measurement_core.py`, `test_chunk_gaps.py`, `test_sample_gate.py` |
| M06, M07 | M | `reduce_intervals` / `reduce_steady` not present in `betterbench/metrics.py` |
| M08, M09, M10 | P | v4 envelope and normalized v1-3 reader not implemented; paired identity still partial |
| P01-P04 | P | `smart_profile.py` strict profile exists, but universal `Config.load` strict v1 and dry-run envelope are not complete |
| P05-P11, P13-P14 | M/P | Capability, token counting, workloads, scheduler, budgets, resume mostly planned; partial adapters exist |
| P12 | B+T | Atomic temp names fixed (`2cc0299`) |
| T01-T07 | P | Telemetry package and host/GPU/storage collectors partially present; fake providers only |
| T08-T14 | P/M | Basalt metrics mock path exists; demand hit rate, tiered residency, PLE deltas missing |
| S01-S08 | M/P | Stateful turns, compaction, retention, pressure control are design docs; B3 trajectory implements a narrower admission/compaction loop |
| R02-R04 | P | B4 HTML/MD rendering exists; telemetry export and gallery live evidence partial |
| I01-I03 | M | Integration, null-test and docs publication not started |
| B3 trajectory tasks (T1-T20 in tests) | B+T | Commit `81f5de8`; `betterbench/trajectory.py` (1165 lines) and `tests/test_trajectory_acceptance.py` |
| B4 report tasks | B+T (synthetic) | Commits `1cbb322`, `b4_report.py`; evidence is synthetic fixture data only |
| OC gap package G1–G11 (2027-01-01 working tree) | B+T (synthetic/mock) | `docs/CONTRACT-INTERFACE.md`, `docs/CONTRACT-STATUS.md`, `tests/test_owner_contract_gaps.py` (26), `tests/OWNER-CONTRACT-TESTPLAN.md`; full suite 897 passed |

Do not treat a mock pass or a profile/template as live evidence. Hardware benchmark claims remain
owner-gated.

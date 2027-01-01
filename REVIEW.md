# Architecture review · 2026-12-30 (reconciled 2027-01-01)

Audit base 13c08f914c39efd049c4e361b4bf3d3157018e59, bench/p1p2-20261228. Planning baseline retained, but implementation has since landed on `bench/bba-smartrun` HEAD `1cafba7`. The gap matrix below is historical where B3/B4 commits supersede it; see `docs/CONTRACT-STATUS.md`. Upstream [#11](https://github.com/GGZ14/BetterBench/pull/11) still overlaps measurement work and must be rechecked before submission. No tracked CI workflow in these 76 paths.

## Reuse before development

Preserve c932a33 and 4499aec (accounting/provenance), P3–6 fresh prefill bodies and truthful cache labels, P7 fixtures, P8–12 matching populations, P13–19 temperature, dirty revision, A/B sources and schema 3. Do not merge the independently restacked series wholesale. Compare git diff HEAD...origin/bench/upstream-pr-20261228 and direct two-tip diff before selective ports. At 21b79d45 the latter has extra tests/test_basalt_parity.py and substantially more test_measurement_core coverage. Take 007b43f synthetic descriptors, def94b3 transient retry semantics, 088d169 category_order, Prompt.seed and build_compat, 43c5b21 CLI hash tests and 21b79d4 prompt counting as reference. Scope probes to declared adapters and exact rendered inputs. Never time a fallback HTTP probe inside a request or assume a text flattening matches chat. Reconcile conflicting grammar claims against source. Preserve existing CLI, packaged config/corpus via hatch force-include and old golden readers.

## Gap matrix

P0 invalidates conclusions, P1 required coverage, P2 optional depth. S ≤1, M 2–3, L 4–5 engineering days per investigation area, split in TASKS. U general upstream, A optional adapter, Lc local study. Last column names prerequisite.

|Evidence in betterbench unless qualified|State and impact|Priority / size / fit|Needs|
|---|---|---|---|
|runner.concurrency_sweep:164–190|Defect in interpretation. Σ(n−1)/Σduration is duration-weighted individual speed, equivalently token-weighted harmonic speed. Two simultaneous 101-token streams over one second yield 100 here vs 200 incremental t/s. E2E already has shared wall.|P0 M U|event clock|
|client._Timeline, _finalize:331–401, runner._effective_tokens|Partial. Usage or chunks, even invalid truthy counts can reach arithmetic. Subtracts one regardless of first grouping. Sub-ms delivery merging can erase real updates. Prompt/TTFT is a proxy. Non-reasoning remainder can include tools.|P0 M U|typed evidence|
|client.stream_chat_sync:480–535|Partial. capture_text retains content only. Require terminal evidence on EOF, distinguish tool-only success, abort and length.|P0 M U|stream fixtures|
|metrics.paired_compare, _t_crit, runner.paired_ab:364–405|Partial. Alternating order and common messages good. Gap availability filters throughput, repeated CI looks, unsupported confidence silently uses .95, approximate small-df critical values.|P0 M U|pair identity|
|cli.cmd_compare:382, gallery:464, docs/METHODOLOGY cross-run|Defect. Surviving positional passes lack randomization and identity. Disclaimer cannot validate CI.|P0 S U|comparison policy|
|report.py, html_report._tables, gallery, tests/data/report_golden.html|Partial. Preserve sample flags, source and mismatch chips. Shared summary needed for scale, fairness, tails and timing domains.|P1 M U|v4 reader|
|__init__.RESULTS_SCHEMA, schema_check.validate_results, config/results.schema.json|Present v3 subset warns on archive, only client_http_stream timing. No nested event invariants.|P0 M U|evidence model|
|config.Config.load, cli._load/_phase_overrides, cmd_run|Partial. Unknown keys ignored, hasattr includes methods. Fixed phase switches, default C1/2/4/8, deep_prefill adds 128k/250k. No resolved plan.|P1 M U|strict profile|
|runner.single_stream/_one/concurrency_sweep|Partial. Flat modulo selection, weights do not schedule arrivals. gather creates whole batch, executor sized to maximum, entropy RNG unsuitable for trace identity.|P1 L U|plan|
|corpus.Prompt/with_nonce, config/bb-basalt-bench-fixtures.json|Partial. Three text fixtures, nonce on, concurrency off, inherited top-p/k. Missing SQL, review, debug and tool trajectories in corpus/v1. Markdown parity overstates equivalence.|P1 M A|adapter evidence|
|prefill.make_prefill_messages, runner.prefill_sweep, multiturn.make_session_turns/run_session|Partial. Approximate filler, genuine assistant replay at :92 but missing structured history, growing budgets, retained state, compaction and recovery.|P1 L U|token accounting|
|env.fingerprint/corpus_content_hash, client.probe_endpoint|Present client attribution. Missing server clock, per-device series, tier denominators, actual pool and expert events.|P1 L A|collector|
|runs.allocate_run_dir, cli._atomic_write|Present final writes, missing durable cursor and bounded trace segments.|P1 M U|plan IDs|
|session.py gallery server, update.start, tools/mock_server.py|Keep loopback reports, release opt-out and ephemeral mock. No collector lifecycle or secret-safe series serving contract.|P2 S U|export|
|tools/self_test.py, tests/test_ab_sign.py, test_pair_band.py|Present mock timing and null smoke. One pass cannot establish sequential coverage or remote overhead.|P1 M Lc|fixed design|

Local python tools/self_test.py passed timing and both null checks, 24 pairs, decode Δ −2.17% CI [−5.50,+1.16]%, median gap +0.05% [−0.94,+1.05]%. Mock only. Next reconcile external patches and test ledger, then design and dependency plan.

## Reconciliation note (HEAD 1cafba7)

- B3 commit `81f5de8` implements the canonical General/Standard trajectory and supersedes
  assumptions that the client timeline and trajectory runner were only partial.
- B4 commits `1cbb322`, `80cbf34` and later implement report rendering and evidence; evidence is
  synthetic fixture data only.
- Gap-matrix rows for `client._Timeline` and paired comparison are partially addressed by M02-M05/M11,
  but `reduce_intervals`/`reduce_steady` remain missing.
- Concurrency sweep interpretation remains open: `runner.concurrency_sweep` still needs v4 event-clock
  reduction.
- Mock/test passes are not live evidence. See `docs/CONTRACT-STATUS.md`.

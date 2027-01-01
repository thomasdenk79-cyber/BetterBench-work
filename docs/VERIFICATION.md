# Final review and handoff · 2026-12-30

Input HEAD `1cafba7` (reconciled 2027-01-01). [Baseline tests](AUDIT-LEDGER.md) and [gap matrix](../REVIEW.md). Architecture and planning baseline retained; implementation has landed partially on `bench/bba-smartrun`. 54 tasks in [TASKS](../TASKS.md) are reconciled in `docs/CONTRACT-STATUS.md`; they are not all open. M01 and M02 independent roots. All dependencies point backward, final integration I01 then I02 and I03.

## Additional executed baseline probes

Python in checkout, synthetic inputs only. These are regression specifications attached to the named rows.

* M01: patch cli.cmd_ab to capture parsed args, invoke cli.main with ab, two localhost endpoint arguments, model mock and --no-update-check. No pair flags yields max_pairs=200, mde=1.0 instead of absent. Tests passing today do not check actual call count.
* M05: client.delivery_gaps([.4,.4,.4,.4]) returns [] on baseline. Preserve raw series of four observations for v4.
* M11: metrics._t_crit(1,.95) returns 9.7105837752, materially below 12.7062. Use exact tabulation or validated quantile implementation. cfg.conf unsupported values require explicit error.
* R01: report.concurrency_rows with one row level=1, requests=2, ok=1, aggregate_tps=5, ttft_ms=[123], seed_ttft_ms=[123], replay_ttft_ms=[] emits multiturn true and ttft_p50=123, decode_med=0. Seed-only success can masquerade as warm latency. New replay n=0 must show null, seed 123 only. Update sample_gate, Markdown and HTML together.
* P12: cli._atomic_write already fsyncs temporary file then os.replace. Its PID-only temporary name requires serialized writes per destination or unique temp suffix. Test two writer completions and cancellation. R03 preserve session.py listed-slug restriction.
* Parsed example profile as JSON, validated topological IDs and diff whitespace. Profile is a future contract, not executable on current Config.load.

## Future acceptance sequence

|Stage|Procedure and evidence|
|---|---|
|Every row|Run its pytest file first and after change, adjacent legacy tests, git diff --check. Record branch/head, task, exact commands, versions, pass/fail, limitations and reviewer. Keep failed traces sanitized.|
|Measurement|Use injected monotonic clock and tools/mock_server.py tokens_per_chunk, stall_every, usage_extra_tokens, no_usage, reasoning, finish_reason. Add first-bundle and abrupt EOF controls. Check exact interval arithmetic before network tolerances. Compare normalized JSON, Markdown, HTML and gallery.|
|Plan|Use fake transport and clock. Cover all nine profiles, CLI overrides, legacy cache-only, arbitrary C, changed seed, corrupted resume, simultaneous reservations, scheduled overload and repeated soak. Assert bounded pending work, retained raw segments and zero thread/socket leaks.|
|Telemetry|Use fake NVML, proc, diskstats, PDH, Prometheus and REV17 samples. Simulate clock drift, missing replica, PID reuse, wrap, drop, resize, pinned blocks, compressed file, prefetch cancellation and pressure recovery. Confirm counter conservation and unknown reasons.|
|Agent|Execute [small thresholds](SESSIONS.md), tool failure, session rotation, false prefix, pressure refusal before and after SSE and interrupted compaction. Compare exact trace replay with dynamic continuation separately.|
|Inference|Run python tools/self_test.py plus seeded independent null simulations, e.g. 10,000 experiments per design. Report rejection proportion and binomial interval versus nominal alpha, power under predefined changes and sensitivity to shared-session drift. Validate precision stopping separately or retain descriptive output. Do not retry until a convenient result.|
|Packaging|python -m pytest -q, build a wheel via python -m pip wheel --no-deps . in an isolated build directory, install in clean environment, exercise betterbench --help and profile dry runs outside checkout. Check packaged corpus, config, schemas, template references, redaction and legacy reports.|
|Hardware optional|Native Linux and Windows without WSL. Inventory RTX PRO 6000 96 GB, RTX PRO 4000 16 GB and RTX 3500 Ada 12 GB independently where available. Peer arm only on actually connected and verified devices. No cross-notebook P2P assumption. Start C1 smoke then C2/3/4, higher levels on request and capacity. Confirm model limit before 50,000 seed, grow to 200,000 only with verified headroom, compact twice, recover, regrow. Capture refusal as observation.|
|Publication|Record fixed load and feedback runs separately. Per patch and cumulative ABBA evidence per [Basalt requirements](UPSTREAM-REVIEW.md), matched SGLang traffic replay, collector off/on, gates for quality and provenance. Report uncertainty, raw evidence and operational benefit of enabling slower intermediate work. No blanket speed threshold.|

## Decisions still external

No proof of a separate Elastic Bench binary, active BasinKV implementation or auto support on an arbitrary build. Leave unverified arms unsupported. Actual server permissions, deployable REV17 codec, chosen hardware topology, exact model/tokenizer, authorized private resume storage and statistical power target must be supplied by each deployment. None blocks mock-first implementation. Use 50K/200K as example context counts, never default output quotas. Disable private persistence unless explicitly configured. Existing comparative docs are historical where superseded by the review.

## Start prompt after approval

> Read AGENTS.md and the linked contracts on bench/p1p2-20261228. Fetch and compare #11 against current code before porting. Start M01 with a counted-call regression, independently prepare M02 clock fixtures. Follow TASKS.md dependencies, one reviewed commit per ID. Extend current runner only. Preserve legacy readers and cold prefill. Record tests, SHAs, limitations and next ready IDs after each commit. Prefer local/free/cheap workers, independent test and review, no premium without approval. Use simulated counters first. Do not mutate engines, publish PRs or claim live evidence without explicit scope.

## Commit trail

* 3295f1465a9af965a197e2451cfc93f1b708d960 — REVIEW.md
* 85f9f3a1e918edd649092a63c90d699f7be43c1e — docs/UPSTREAM-REVIEW.md
* cbfaf1f0099100bf8d3e7aab17df5cb556338071 — docs/MEASUREMENT-V4.md
* 60c4f2e10a0253ee808563b7d6e622885695205b — docs/AUDIT-LEDGER.md
* 4b0b93452c8caf6e906b3a1291fe375cc60ab212 — docs/ARCHITECTURE.md
* 1a33e29975aa020d8f20cedb29d50aedb1c4b4d0 — docs/SESSIONS.md
* 604553ab5a5e86a604b4ef27235453ac0641f8ed — docs/TELEMETRY.md
* 8efefeeeb3b744ab99d663eee599c5f4d6e1a36e — docs/PRESSURE-EVIDENCE.md
* 285605063a0f8c859bc10273755868d12bb55a8c — TASKS.md

# CONTRACT-STATUS — clause-to-code status (working tree on HEAD 1cafba7)

Status legend: **B+T** = built and unit/mock-tested; **B+U** = built but unverified on live
hardware; **P** = partial; **M** = genuinely missing; **S** = superseded/redundant planned work.

The G1–G11 gap package is implemented in the working tree, covered by
`tests/test_owner_contract_gaps.py` (OC-Q/B/C/T/M/P/X/A/V), and verified by the full suite
(`897 passed`). All evidence below is **synthetic/mock only**; no real GPU, server telemetry,
power or quality verification has been run.

| Clause / gap | Status | Built evidence (file:symbol) | Not proven / owner decision |
|---|---|---|---|
| G1 quality/retention | B+T (synthetic) | `trajectory.py:_verify_probe_facts`, `_quality_measurement_fields`, `_honest_useful_rates`; `fairness.py:usefulness_of` non-live source taxonomy; tests OC-Q-01..04 | No real fact-probe corpus or human quality signoff; anti-hallucination stem is heuristic |
| G2 blocks | B+T (synthetic) | `trajectory.py:resolve_trajectory_config`, `_normalize_blocks`, `_declared_prompt`, `_agent_loop`, `_do_compaction`; canonical `config/general-standard.json` (`profile: general-standard`, `compaction_staggered`, `admission_fill_ratio: 0.25`, blocks prose/struct/conv/code/raw, 40k increments, 200k trigger, corpus `config/general-standard-corpus/`; legacy `config/trajectory-general.json` and basalt parity `config/standard-corpus/` kept) | No real 50k/200k hardware run; declared corpus is short fixture prompts plus `_filler` padding |
| G3 capability/RAW | B+T (synthetic) | `trajectory.py:_capability`, `_evidence_consistent`, `_resolve_spec_control_arm`; `cli.py:_load_capability_provider`, `--capability-provider`, `--spec-control-arm`, `--raw-spec-off`; tests OC-C-01..04 | No verified native spec-off evidence; matched control-arm execution across runs still owner-gated |
| G4 server KV taxonomy | B+T (mock) | `server_kv.py:normalize_sample`, `_taxonomy_pick`, `_events_from`; `parse_metrics_json`, `parse_prometheus_text`; tests OC-T-01..03 | Prometheus series names for new fields are inferred, not verified against a live Basalt `/metrics` |
| G4 demand hit rate | B+T (mock) | `server_kv.py:_expert_demand` (counter-delta flow, `status=="ok"` gate, epoch/server reset, `vram→gpu` normalization); `_provider_payload`; `trajectory.py:_demand_telemetry_fields`; tests OC-T-01, OC-T-05 | No live counter stream; `demand_hit_rate` remains null+reason when unavailable |
| G4 lifecycle events | B+T (mock) | `server_kv.py:_events_from`, `events[]` in `export_document`; `b4_report.py:_telemetry_model`, `_telemetry_html/md` | Real server events/timings require a live Basalt run; none fabricated |
| G4/G6 report consumption | B+T (synthetic) | `b4_report.py:_telemetry_model`, `_telemetry_series`, `_trajectory_model`, `_trajectory_category_c_*`, `_trajectory_details_*`, `_trajectory_recommendation_*`; tests OC-V-01..05 | Synthetic fixtures only; final human/vision signoff pending |
| G5 latency propagation | B+T (synthetic) | `trajectory.py:_valid_measurement` (all RunResult fields); `fairness.py:_ttfa_summary`, `_itl_summary`; tests OC-M-01..03 | No live hardware timing; negative TTFT/gaps are null+reason |
| G7 SystemSampler | B+T (synthetic) | `trajectory.py:_system_document`, `cli.py:_cmd_smart_trajectory` (`scope: client_machine`, phase `trajectory`, `--no-system-sampling`) | Client machine only; server CPU/RAM/SSD/PCIe remain unknown |
| G8 admission alternatives | B+T (synthetic) | `trajectory.py:resolve_trajectory_config`, `_check_alternative_admission`, `_maybe_rotate`; `cli.py` flags; tests OC-P-01..05 | Alternatives never substitute the default; real rotation under load unverified |
| G8 CLI profile/out | B+T (synthetic) | `cli.py:_cmd_smart_trajectory` (`--profile` precedence, `--out` json/md/html/provenance, `--no-html`); tests OC-P-03 | Real provenance (server meta, telemetry artifact) still requires a real run |
| G9 cancellation/OOM | B+T (synthetic) | `trajectory.py:_classify_refusal`, `end_session` (`cancellation_observed`), `_measured_call`; `cli.py` SIGINT → cooperative `cancel_event`; tests OC-X-01..04 | CLI signal path not exercised against a real engine; no process kill |
| G10 ABBA/Pareto | B+T (synthetic) | `b4_report.py:build_abba_diff` (exact A1,B1,B2,A2, identity keys, no mean fallback); `runner.py:summarize_abba_blocks`; tests OC-A-01..03 | Real ABBA arms require live runs; identity hashes currently optional where absent |
| G11 report layout | B+T (synthetic) | `b4_report.py:_svg_axes`, `_thin_tick_indices`, `render_run_overview_html/md`; `html_report.py` 26px mobile tick font; `docs/evidence/oc-visual/visual_review.md` | Edge/CDP pixel+DOM inspection only; human/vision re-sight pending; comparison mobile long ticks unverified |
| B3 trajectory | B+T | `trajectory.py`, `tests/test_trajectory_acceptance.py` T1–T20 | Synthetic mock streams only |
| B4 report | B+T (synthetic) | `b4_report.py`, `tests/test_b4_report.py`, `tests/test_report_fields.py`; `docs/evidence/b4-20261231/`, `docs/evidence/oc-visual/` | No real GPU run for synthetic fixture evidence; live Ada evidence reports render measured PC/engine fields and honestly mark missing client machine fields |
| Basalt parity comparison | B+T (synthetic) | `basalt_compare.py`, `cli.py:cmd_compare_basalt_bench`, `tests/test_basalt_compare.py`, `docs/BASALT-BENCH-COMPARABILITY.md` | Live side-by-side run requires a coordinated GPU window; native baseline exists from 2027-01-01 |
| OC gap package (G1–G11) | B+T (synthetic/mock) | `trajectory.py`, `cli.py`, `config/trajectory-general.json`, `server_kv.py`, `fairness.py`, `b4_report.py`, `html_report.py`, `runner.py`, `machine.py`; `tests/test_owner_contract_gaps.py` (26), `tests/OWNER-CONTRACT-TESTPLAN.md` (38 IDs) | Live 50k/200k trajectory, real telemetry/power and final vision signoff remain owner-gated |

## Regression evidence (2027-01-01, working tree)

- `python -m pytest -q tests/test_owner_contract_gaps.py` → **26 passed** (2 visual included).
- `python -m pytest -q tests/test_trajectory_acceptance.py` → **20 passed** (T1–T20).
- `python -m pytest -q tests/test_fairness_metrics.py tests/test_server_kv.py tests/test_b4_report.py tests/test_abba_extend.py tests/test_config_gate_paths.py tests/test_power_energy.py` → all green.
- `python -m pytest -q` (full suite) → **897 passed** in 207.64 s.
- `git diff --check` → clean.
- Visual evidence: `docs/evidence/oc-visual/measurements.json`, `visual_review.md`, 9 PNGs
  (Edge 159.0.4402.72 CDP fallback); first `.b4-chart-card` top 404/419/496 px at 1600/1024/390,
  effective tick font ≥ 10.10 px, 390 px tick overlap 0 px, 0 external requests, 0 page overflow.

## What is not proven

- No real 50k/200k context trajectory or hardware benchmark has been run.
- No real quality verifier, fact corpus, human quality signoff or live engine spec-off evidence.
- Server KV taxonomy fields, lifecycle events and demand counters are inferred from documented
  Basalt metric names; no live `/metrics` cross-check.
- All B4/OC screenshots and report numbers are synthetic fixture data.
- Playwright is unavailable in `.venv`; Edge/CDP fallback was used. Human/vision re-sight pending.
- Real rotation under load, CLI SIGINT against an engine, and live power/VRAM remain owner-gated.

## Architect hardening pass (2027-01-01, working tree on top of 06b9a81)

Scope: P0/P1 fixes from the live-evidence over-review (no runner redesign, no
production/engine changes, no live hardware starts). Additive internal fields
only (`useful_rate_c_reason`, `decode_rate_c_reason`,
`productive_output_tokens_per_s_reason`, `compaction_summary_tokens_per_s_reason`,
`prefill_tokens_per_s_reason`, `run.wall_offset_reason`); CONTRACT-INTERFACE
field names remain unchanged.

- **Power sidecar hardening** (`power_sidecar.py:run_sidecar`,
  `_query_with_retry`, `SidecarTimeout`; `cli.py:cmd_power_sidecar`):
  default per-call timeout 6 s (`--query-timeout`), bounded timeout retry
  (`--max-retries`, default 2). Identity/format/rc errors still fail closed
  immediately (never retried) and first-sample timeout still fails before any
  CSV exists. Exhausted polling/final timeouts write a real
  `INVALID_POWER_GAP, <UTC-Z>, gap_s=<s>` marker and keep the CSV instead of
  destroying the whole window; no zero-fill and no interpolation.
- **Power integration** (`power.py:energy_windows`, `_gap_intervals`,
  `_covered_segments`, `_integrate_segments`): energy is integrated only over
  measured sub-intervals outside `INVALID_POWER_GAP` (no trapezoid bridging a
  gap); multi-GPU coverage is the worst GPU (min), not the best (max); a window
  fully inside a gap is `energy_j=null` with reason and coverage 0.
- **Clock-domain discipline** (`trajectory.py:_Recorder.telemetry_clock_id`,
  `cli.py:_cmd_smart_trajectory`, `cmd_smart_run`): recorder events stay
  `monotonic_ns:seam` (relative); server telemetry providers now use
  `monotonic_ns:absolute` (absolute). Removed the silent
  `started_wall - time.monotonic()` fallback for missing
  `run.wall_origin_monotonic_s`; missing offset yields
  `wall_offset_s=null` + `run.wall_offset_reason` and null stage windows with
  a reason. Smart-run non-trajectory captures wall+monotonic at one instant.
- **New `betterbench power-attach RUN_JSON --power-log CSV [--out] [--no-html]`**
  (`cli.py:cmd_power_attach`, `_saved_power_groups`): repeatable post-run
  path that reuses the document's own epoch windows, attaches the CSV, returns
  honest `no power samples overlap window` / invalid-window reasons, recomputes
  fairness, preserves specific usefulness reasons via
  `trajectory._honest_useful_rates`, updates the provenance `power_log_path`,
  and re-renders HTML+MD from the same normalized model. It never invents a
  wall offset. The run-dir trajectory path still re-attaches power idempotently
  inside `_write_default_run` (same source groups; no second measurement).
- **Report / normalized-model fixes** (`report.py:effective_env`,
  `provenance_warnings`; `html_report.py:render_sections/render_html`;
  `b4_report.py:load_provenance`, `build_run_b4`, `_trajectory_model`,
  `_fairness_core_rows`): model/endpoint/corpus hash/revision now resolve from
  `env` → `run` → provenance sidecar (fixes live reports showing
  `Modell: not supplied`, endpoint `?` and false "corpus hash missing" while a
  `report.provenance.json` existed); `load_provenance` finds
  `<stem>.provenance.json`/`<name>.provenance.json`; per-C table no longer
  duplicates `C1` and `1` or reports "scaling_by_concurrency entry missing";
  every null rate/energy row carries its reason in HTML and Markdown.
- **Usefulness honesty** (`fairness.py:fairness_summary`,
  `trajectory.py:_honest_useful_rates`): observed concurrency level with zero
  verified useful turns now has `useful_rate_c=null` + reason instead of
  `0.0000`; rate null reasons are explicit and `_honest_useful_rates` no
  longer overwrites a more specific reason or claims "source absent" when
  `quality_verified` was explicitly false/unknown.

### Targeted test evidence (2027-01-01)

- `.venv/bin/python -m pytest -q tests/test_power_sidecar.py tests/test_power_clock_hardening.py` → **22 passed**
- `.venv/bin/python -m pytest -q tests/test_b4_report.py tests/test_report_render.py tests/test_peer_run_evidence.py tests/test_trajectory_acceptance.py tests/test_owner_contract_gaps.py tests/test_fairness_metrics.py tests/test_server_kv.py tests/test_power_energy.py tests/test_abba_extend.py tests/test_config_gate_paths.py tests/test_gallery.py tests/test_storage_contract.py` → **228 passed**
- `.venv/bin/python -m pytest -q tests/test_smart_run_e2e.py tests/test_smart_schema.py tests/test_peer_load.py tests/test_ab_sign.py tests/test_b1_command_warm_cold.py tests/test_g2_window.py tests/test_resolve_out.py` → **74 passed**
- New regression tests: transient timeout retry + gap marker + final-sample
  timeout retention + identity-no-retry + CLI knobs (`test_power_sidecar.py`);
  gap non-interpolation, worst-GPU coverage, clock-domain distinctness,
  missing-offset refusal, `power-attach` end-to-end / out-of-window /
  missing-offset, out-sidecar provenance loading, per-C dedup, null-with-reason,
  scaling useful-rate null (`test_power_clock_hardening.py`).

### Remaining limits after hardening

- No live GPU/engine run was started (owner-gated); live `power-attach` on the
  stored Ada evidence is not performed here, and the earlier misaligned
  `report-c1.json`/`report.json` attempts remain as labelled historical
  evidence until the orchestrator reruns `power-attach` with the correct CSV.
- `nvidia-smi` timeout under real guest contention is mitigated by retries and
  honest gaps but not proven live; a single gap makes
  `energy_per_useful_task_j` null per coverage ≥ 0.999999.
- Report `host`/`sampling`/`corpus version` remain legacy-envelope unknowns for
  smart-run documents; human/vision re-sight of the new report rendering is
  still pending.

## SOTA additive extensions + adversarial hardening (2027-01-02, working tree on top of fa0d1f2)

Owner approved the only contract-semantics item (P0-1 outcome/state verifier) on
2027-01-02; all other items are additive and documented in
`docs/CONTRACT-INTERFACE.md` §13. Research mapping/sources:
`docs/evidence/SOTA-RESEARCH-20270101.md`.

- **Adversarial hardening (13 defects fixed, `tests/test_adversarial_hardening.py`)**:
  power-sidecar negative/non-finite rejection, lock-free signal stop, gap-marker
  closing, final-sample timeout bound, knob bounds, unique pid+nonce temp +
  exclusive `os.link` publish; power gap interval union and per-GPU coverage;
  wall/monotonic domain guard in `_saved_power_groups`; `power-attach` staged
  bundle and source-sidecar update; fairness single-source usefulness
  (`fairness.usefulness_of`) in reports/rollups.
- **P0-1 outcome verifier + `pass^k`** (`trajectory.py`, `fairness.py`):
  additive `declared_outcome|outcome_verifier` enum, explicit declarations only
  (never `_filler`/category inference), `outcome_check`/`declared_task_key`,
  tri-state quality/fact probes kept separate. `pass^k` headline is `null`+
  reason when any group is unknown; known-only value has explicit denominator.
- **P0-3 multi-engine telemetry** (`server_kv.py`, `trajectory.py`,
  `b4_report.py`): declarative `basalt|vllm|sglang|dcgm` metric map, `# TYPE`
  semantics, scope/TP guards, `field_sources`/`metric_types`, KV-block
  diagnostics, explicit multi-GPU `field_aggregation` (sum bytes/power/energy,
  max temp/util; ambiguous ratios null+reason), stale samples null all additive
  fields, and `_observe_telemetry` propagates them without fabricating values.
- **P0-4 compaction prefix-cache disruption + critical-path share**
  (`trajectory.py`, `fairness.py`): disruption from monotonic counter deltas
  between pre and first post-compaction sample (`counter_delta` basis), never
  difference of cumulative lifetime ratios; critical-path share is the union of
  compaction intervals over measured wall window/span, never summed durations;
  absent evidence -> `null` + reason.
- **P0-5 ABBA statistics** (`b4_report.py`, `metrics.py`): paired cycles with
  95% CI, noise floor, explicit `inconclusive`; incomplete cycles set means/
  deltas/CI to `null` + reason (no partial means); strict A1,B1,B2,A2 identity
  preserved.
- **P0-6 SLO goodput + P1-9 energy transparency** (`fairness.py`,
  `b4_report.py`): declarative `slo` thresholds, separate `slo_goodput_per_s`/
  `slo_attainment_pct` with consistent per-metric denominators; gross energy,
  matched `energy_per_output_token_j` excluding `excluded_from_aggregates`,
  ISL/OSL distributions/medians, `energy_boundary=gpu_board`,
  `non_gpu_energy=not_measured` caveat.
- **P1-7/P1-8/P2-10** (`b4_report.py`, `html_report.py`, `report.py`,
  `cli.py`): static-first loop-forever GIFs with visible keyboard-accessible
  Play/Pause (`>=24x24 px`, `aria-pressed` semantics, reduced-motion/no-JS
  fallback), `<details>` data tables under SVG charts, single-file offline
  HTML (0 external resources); `--csv/--csv-out` sidecars `measurements.csv`/
  `rollups.csv` with explicit `*_reason` columns from the same normalized
  model; `claim_type` + budget line; `run/smart-run --no-top-k` omits `top_k`
  and recomputes the resolved profile hash/provenance.
- **Live free-route validation** (`docs/evidence/local-models-20270101/`):
  tiny C1 smoke runs on Siemens DeepSeek 4.1 Flash, Siemens Glimmer, Beam,
  Iceman (with `--no-top-k` + 512-token reasoning budget), and local-failover;
  smoke-level only, not publishable benchmarks.

### Verification (2027-01-02)

- DeepSeek 4.1 Flash over-review found blockers; all P0/P1 blockers were fixed
  and re-reviewed. Final DeepSeek recheck: **APPROVE** (both residual P1s
  confirmed fixed, no regressions). Hy41 adversarial pass fixed 13 defects
  (30 tests).
- `.venv/bin/python -m pytest -q` -> **1008 passed in 236.04 s** after the
  counter HTML/Markdown rendering (`46f3504`; 992 baseline + 11
  `tests/test_power_counter.py` + 5 `tests/test_power_counter_sidecar.py`);
  DeepSeek review of `46f3504`: **APPROVE**.
- General/Standard canonical profile (`84a6cff`, `1aad04c`): blocks
  prose/struct/conv/code/raw, 40k rotation, `compaction_staggered`
  (`admission_fill_ratio: 0.25`); separate `config/general-standard-corpus/`
  keeps the basalt parity corpus untouched. Owner report fields (E2E/FT2T,
  provider/model/version, client+server PC info, engine params, swapping) and
  `compare-basalt-bench` + `scripts/run-parity-both.sh` (`02af003`):
  `.venv/bin/python -m pytest -q` -> **1015 passed in 237.92 s** (new
  `test_report_fields.py` 3 tests, `test_basalt_compare.py` 3 tests,
  parity prefill config); offline comparison verified against the native
  baseline JSON. Trajectory measurements now also feed the E2E/FT2T table
  (productive non-compaction rows per category + all) and provenance supplies
  the BetterBench version when a document lacks the top-level field
  (`cbef8a5`); live-counter reports refreshed, full suite -> **1016 passed in
  238.17 s**. DeepSeek review of `02af003`/`cbef8a5` found 7 issues, all fixed
  in `ca39a8b`: parity `prefill_warmup: 2`, visible `Reason` columns and
  explicit zero/missing reasons in the comparison, native weighted values
  only on complete fixture evidence, exact model-match check, and a
  `CONFIRM_NATIVE_GPU_FREE=1` guard before the native step; additional tests
  (`880f02d`, `ca39a8b`) and template version bump (`66b3d1a`): full suite ->
  **1021 passed in 236.78 s**. Additional owner-field matrix test (`1fdc957`)
  and phase-separated both-tool script with GPU-free guard test (`2319a72`),
  phase-specific env vars (`bff3531`), `--provider` report test (`8877aac`) and
  compare CLI test (`84291c4`), category-set mismatch caveat (`d46fd27` /
  `e0d2315`): full suite -> **1026 passed in 238.85 s**. The
  live side-by-side BetterBench
  + native basalt-bench run still waits for a free `sm_120` GPU window (HP GPU0
  has production `8088` active; p16 GPU0 has Hy4.1 production active; the free
  Ada GPU1 is `sm_89` and the native `basalt-bench` build refuses it).
- `git diff --check` clean; `uv.lock` remains untracked/preserved.
- All local commits; **no push** per owner rule.

### Live power-aligned run (2027-01-02)

- Coordinated Ada GPU1 window (isolated `qwen4-ada-bench` port `18088`,
  GPU0/Hy4.1 untouched): hardened 1-Hz sidecar with GPU1 filter gave 80
  samples, 1 UUID, `gaps=0`, `failed_queries=0`; `power-attach --csv` on the
  C1 run gave **`energy_j=3553.75 J`, coverage `1.0`,
  `energy_per_output_token_j=1.388 J/tok`**; no verified useful outcomes ->
  `energy_per_useful_task_j=null` with reason. Evidence:
  `docs/evidence/power-window-20270102/` (commit `c375c7d`), static offline
  HTML check passed (0 external resources, 1 GIF/1 control, 4 `<details>`).
- Free-route ABBA smoke (2 cycles, gateway vs direct Siemens) was
  **inconclusive** (wide CI) and is transport evidence only
  (`docs/evidence/free-route-abba-20270102/`). Siemens direct tier check: only
  `deepseek-v4.1-flash` was usable; other probed models returned HTTP 402
  `gold_only` (`docs/evidence/local-models-20270101/`).
- Cloud-model ABBA (3 cycles, 24 runs, 0 failed; same `deepseek-v4.1-flash`
  via gateway vs direct Siemens) was also **inconclusive**:
  per-cycle `[-14.43, +72.02, +3.42] %`, 95 % CI `[-93.05, +133.72] %`,
  `significant=null` (`docs/evidence/cloud-abba-20270102/ab.json`). A retry
  under owner instruction (`ab-retry.json`, 24 runs, 0 failed) gave
  `[-7.84, +4.95, +40.85] %`, CI `[-50.05, +75.36] %`, still
  `significant=null`. Transport-only evidence, not a hardware/engine A/B.
- Live SLO-goodput proof on the same Ada GPU1: declared
  `slo={ttft_ms:1000,tpot_ms:10,e2el_ms:2500}` gave 6/10 qualified turns,
  `slo_goodput_per_s=0.1652`, `slo_attainment_pct=60.0` (TTFT 80%, TPOT 100%,
  E2EL 60%), with `useful_completions_per_s=null` (quality unverified) — SLO
  goodput is correctly kept separate (`docs/evidence/live-slo-ada-20270102/`,
  commit `7d34046`).
- Live declared-outcome usefulness + energy proof on Ada GPU1: explicit
  `declared_outcome` verifier passed 12/12 productive turns; 9 useful
  completions (`useful_completions_per_s=0.3880`), hardened sidecar 41 samples
  (`gaps=0`), `energy_j=2129.09 J`, coverage `1.0`,
  `energy_per_output_token_j=4.763 J/tok`, **`energy_per_useful_task_j=236.57 J`**
  (3 productive turns honestly `not_useful` due `context_off_target`);
  evidence `docs/evidence/live-useful-ada-20270102/` (see that README for
  artifact hashes).
- Cloud concurrency sweep C1..C8 (owner-requested Beam/Iceman benchmark,
  LiteLLM free routes, 12 req/level, `--no-top-k`, tiny 512-token corpus,
  client-declared max_running=8 ceiling labeled in meta/README; 12/12 ok all
  levels): beam-free aggregate tok/s C1 `56.8` -> C8 `383.5`; iceman-free C1
  `38.8` -> C8 `231.2`; per-stream decode does not scale (beam 85-188,
  iceman 90-114 tok/s), TTFT p95 multi-second on iceman
  (`docs/evidence/cloud-concurrency-20270102/`). Transport-only cloud
  measurement, not publishable.
- Live NVML counter-delta proof on Ada GPU1: standalone
  `tools/g2/power_counter_sidecar.py` (36 samples, 0 gaps, no reset)
  alongside 1-Hz sidecar (36 samples, 0 gaps); counter-delta **2169.69 J** vs
  trapezoid **2015.59 J** (+7.65 %, full coverage, equal 22.218 s window),
  attached additively via `power-attach --counter-log`; fairness/HTML/MD/CSV
  stay on the 1-Hz trapezoid basis (`docs/evidence/live-counter-ada-20270102/`).
  DeepSeek review of the counter code: blockers fixed, recheck **APPROVE**.

### Remaining limits (not proven live)

- No matched A/B/ABBA arm on a real engine yet (runbook prepared:
  `docs/evidence/abba-window-20270102/RUNBOOK.md`; waiting for a coordinated
  comparable two-slot window); no 50k/200k canonical lengths; no human/vision
  PNG sign-off.
- Live server telemetry series for non-Basalt engines (vLLM/SGLang/DCGM) are
  mapping-tested only, not verified against a live exporter in this pass.
- NVML counter path live proof is one single-GPU ~22 s C1 run; reset/wrap
  and multi-GPU missing-GPU behavior are unit-tested only, and the counter
  block is rendered in JSON/HTML/Markdown only (not added to CSV sidecar
  columns).
- Free-route smoke numbers are route-as-observed, not fixed-backend or
  publishable numbers.

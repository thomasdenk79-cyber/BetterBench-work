# OWNER CONTRACT test-design matrix (bench/bba-smartrun @ 1cafba7)

Binding source: `AGENTS.md` (OWNER CONTRACT, 2026-12-31). Existing baseline:
`tests/test_trajectory_acceptance.py` T1–T20, `test_b4_report.py`,
`test_fairness_metrics.py`, `test_server_kv.py`, `test_config_gate_paths.py`,
`test_power_energy.py`, `docs/evidence/b4-20261231/README.md`.
This matrix covers only genuinely missing functions; it does **not** re-test T1–T20.

## Gaps at current HEAD (file:symbol)
- `trajectory.py:_valid_measurement` / `run_trajectory`: no quality/retention probe,
  no `quality_verified`, no `ttfa_ms`/`update_gaps_ms`, `_filler` blocks instead of
  declared corpus/Odyssey, fixed compaction-triggered admission only, no hold/rotation.
- `server_kv.py:BasaltTelemetryProvider._provider_payload` hardcodes
  `demand_hit_rate: None`; no counter-delta flow, tiered-residency/PLE report sections.
- `fairness.py:fairness_summary` line 941 hardcodes `ttfa_ms: None`.
- `cli.py:_cmd_smart_trajectory`: `--out` writes only `trajectory.json`, not HTML/MD/provenance.
- `b4_report.py:build_abba_diff` and `runner.py:summarize_abba_blocks` accept
  unordered/unmatched arms and fall back to unweighted arm means.
- `b4_report.py:_svg_axes`: fixed 5 centered x ticks, 390 px collision risk.

## Shared seams (no live GPU, no production changes)
`tests/conftest.py::server` (ephemeral mock OpenAI endpoint); `monkeypatch.setattr(
growing, "stream_chat", fake)` returning a Result with `text`, `ok`, `error`,
`status_code`, `prompt_tokens`, `completion_tokens`, `timings`, `ttft_ms`,
`ttfa_ms`, `wall_ms`, `update_gaps_ms`, `raw_delivery_gaps_ms`, `finish_reason`;
`MINI` from `test_trajectory_acceptance.py`; `_run(asyncio.wait_for(...))`;
`trajectory.run_trajectory(..., capability_provider=, telemetry_provider=,
clock=, cancel_event=, cancel_flag=)`; `server_kv.BasaltTelemetryProvider` +
`_full_mock(server)` from `test_server_kv.py`; `smart_schema.validate_smart_run`;
`b4_report.build_run_b4 / render_run_overview_{html,md} / build_abba_diff`;
`fairness.fairness_summary / usefulness_of / attach_fairness`.
ID `OC-<area>-<nn>` maps to `test_oc_<area><nn>_<slug>`.

## 1. Quality / retention probes
| ID | File | Seam & assertions | Adversarial |
|---|---|---|---|
| OC-Q-01 | `tests/test_owner_contract_gaps.py` | Injected unique facts in seeded turns; `server(capture_text=True)` / T14 real captured text; declare `quality_probe` seam. Pass iff post-compaction summary/history retains injected fact; `quality_verified=True` + `quality_verified_source` only when captured text proves retention; `False` + `quality_reason` on omission. No `quality_verified` on `_filler` turns. | Empty/whitespace summary, case/punctuation drift, hallucinated extra fact, probe exception → `unknown` + reason, never auto-`True`. |
| OC-Q-02 | `tests/test_fairness_metrics.py` | Extend `usefulness_of`: `True` without provenance → `UNKNOWN`; accepted probe source taxonomy recorded in `provenance.usefulness.verified_source`; `useful_completions_total` counts only verified turns. | `verified=True` with `source="fixture"` on live doc → rejected. |
| OC-Q-03 | `tests/test_owner_contract_gaps.py` | Real trajectory doc with no probe/power log: `useful_completions_per_s is None`, `energy_per_useful_task_j is None`, both with explicit reasons; HTML/MD show `not supplied (<reason>)`, never `0`/`0.0`. | Partial verification (`1/4` turns) still `None` with reason. |
| OC-Q-04 | `tests/test_power_energy.py` | Power log present, `n_useful=0` → `energy_per_useful_task_j is None` with reason; `n_useful>0`, no power → `None` with missing-power reason. | Unavailable/gap power window → `None` (keep existing `gap_overlap_s` defaults). |

## 2. Block execution
| ID | File | Seam & assertions | Adversarial |
|---|---|---|---|
| OC-B-01 | new gaps file | Declared corpus/Odyssey fixture adapter (`prose` = Odyssey fixture ID, no duplicate weight); `turns_per_block=3`: repeated real turns per block, evolving captured text, growing measured `prompt_tokens`; per-block/per-request rows carry `agent_id,block,category,turn,cycle,generation,target_context_tokens,prompt_tokens,delta_context_tokens`. | `turns_per_block<=0` or missing corpus category → config error/fail closed, no silent `_filler` substitution. |
| OC-B-02 | new gaps file | `summarize_trajectory(doc)` reductions by block, category, request, agent and C with matched denominators; `wall_s` from shared clock only; compaction tokens excluded from productive rate; overlap never summed. | Overlapping A1/A2 turns: sum(`wall_ms`) ≠ `wall_s*1000`; no sum-of-durations. |
| OC-B-03 | new gaps file | Post-compaction `prompt_tokens` from fake matches rendered history; `_context_tokens = pt + ct`; next block target derives from measured post-compaction value; `compactions[].post_tokens` consistent. | Stale/huge post-compaction `prompt_tokens` → `context_off_target` event/flag, no assumed reset. |
| OC-B-04 | new gaps file | `turn` strictly increasing per agent across generations (including compaction turns); `delta_context_tokens == max(0, pt - prev_pt)` within generation; first post-compaction turn has `None` or documented reset with reason, not a huge positive jump. | `prompt_tokens=None` → `delta_context_tokens=None` + `missing`, never `0`. |
| OC-B-05 | new gaps file | T14 `server` + `MINI`: A1 4 blocks→compact→A2 admitted while A1 continues; stable IDs/nonces, unique `prompt_id`, `peak_active_decode>=2`, `validate_smart_run==[]`. | Barrier delaying A2 until A1's 2nd compaction detects serialization/timer admission. |

## 3. Capability / RAW
| ID | File | Seam & assertions | Adversarial |
|---|---|---|---|
| OC-C-01 | new gaps file | `capability_provider` `"verified"` requires `verified: True` plus evidence (engine spec-off config/digest/source); `raw_spec_mode="spec_off_verified"` only then; provenance echoed. | Claim-only / empty evidence / `"spec_off_verified"` string in profile → downgraded `unknown`. |
| OC-C-02 | new gaps file | `unsupported` → RAW excluded from aggregates with `spec_mode="unsupported"`; `spec_control_arm` → matched arm in same plan, identical resolved profile/seed/corpus except spec toggle; surfaced in HTML/MD. | Mismatched arm config hash → comparison rejected. |
| OC-C-03 | new gaps file | CLI wires capability evidence into `run_trajectory`; fail-closed `SystemExit` on unverified spec-off claim before `--out` write; legacy flags unchanged. | `--raw-spec-off` without engine evidence → exit, no output. |
| OC-C-04 | new gaps file | `b4_report.extract_run` with `evidence_kind="native_exact"` (argv/version/digests) vs `"api_timing"`; distinct labels in HTML/MD, never pooled in one ABBA/Pareto arm. | One record labelled both → validation error. |

## 4. Telemetry / report
| ID | File | Seam & assertions | Adversarial |
|---|---|---|---|
| OC-T-01 | `tests/test_server_kv.py` | Demand hit rate as **flow** from two counter-delta polls of `basalt_expert_lookups_total{tier=vram,ram,ssd}`: `delta(vram)/delta(eligible)` with `n_known/n_unknown/n_eligible`; propagated through `_provider_payload` → `_observe_telemetry` → `measurements[].telemetry.demand_hit_rate`. | Counter reset/wrap (delta<0), zero delta, stale → `unknown`/`None` + reason, never negative or 1.0. |
| OC-T-02 | `tests/test_server_kv.py` | `normalize_sample`: KV GPU/RAM/SSD tiers (allocated/reserved/used/free/capacity, active/retained/pinned/reclaimable), `vram_parts`, `expert_resident_bytes`, PLE logical/allocated/mapped/unique-resident/SSD-only; mapped ≠ resident. | Replica marker → capacity unknown; changing client context/VRAM leaves telemetry unchanged (no proxy). |
| OC-T-03 | `tests/test_server_kv.py` | Same-model trajectory doc with `_full_mock` provider: `build_run_b4` + HTML/MD surface identical normalized KV/expert/demand/PLE values and identical `not supplied (reason)` strings; no client proxy. | Provider exception → both formats `unknown` with reason, same series absent. |
| OC-T-04 | `tests/test_b4_report.py` | HTML and MD from one normalized doc contain KV/expert/compaction, raw/spec, per-block/category/C, per-agent, provenance/errors sections in same order with equal numbers. | Missing/stale telemetry → sections still present with `not supplied (Grund)`, no fabricated series/GIF. |
| OC-T-05 | new gaps file | Compaction event followed by lower server-kv used vs pre-compaction peak; release/reuse/recovery reported with timestamps as correlation only (no causal claim). | Spike after compaction → recorded anomaly, not silent smoothing. |

## 5. Metrics
| ID | File | Seam & assertions | Adversarial |
|---|---|---|---|
| OC-M-01 | `tests/test_fairness_metrics.py` | Result `ttfa_ms` → `_valid_measurement` → `fairness_summary()["ttfa_ms"]` value, `ttfa_n`, basis (not hardcoded `None`). | `None`/negative/non-numeric → `None` + reason. |
| OC-M-02 | `tests/test_fairness_metrics.py` | `update_gaps_ms` + `raw_delivery_gaps_ms` (coalesced updates, multi-token chunks) → measurement + `_itl_summary` / `mean_tpot_ms` reduced with `n_gaps`/`n_turns` denominators, never mean of per-agent means. | All coalesced → `None` + reason, never `0`. |
| OC-M-03 | `tests/test_fairness_metrics.py` | `wall_s = run_ended - run_started`; `useful_completions_per_s = N_useful/wall_s`; productive vs compaction token denominators; equal values in HTML/MD. | Overlap/async turns → no sum-of-durations or summed per-request t/s. |

## 6. Policy / CLI
| ID | File | Seam & assertions | Adversarial |
|---|---|---|---|
| OC-P-01 | new gaps file | `admission_policy` default `"compaction_triggered"` unchanged (T1/T19); explicit `initial/staggered/time/pressure` alternatives only when declared; `run.admission_policy` echoed, no implicit 30-s timer. | Unknown policy → preflight skip/`SystemExit`. |
| OC-P-02 | new gaps file | `hold_policy="hold"` (no new IDs; existing agents cycle) vs `"rotate"` (retire ended agent, monotonic ID/nonce, rotation record); `trigger_event_seq` valid. | Rotation before last-admitted agent's first compaction → rejected; duplicate ID/nonce → fail. |
| OC-P-03 | new gaps file | CLI `--trajectory` + `--cx`/`--output-tokens`/`--config` precedence persisted as resolved config/hash; one runner path (`growing.run_trajectory` → `trajectory.run_trajectory`); legacy `smart_run`/`run_growing` unchanged. | Conflicting/invalid overrides → deterministic precedence or fail closed. |
| OC-P-04 | new gaps file | `--out` writes `.json`, `.html`, `.md` and provenance sidecar (profile/hash/server_meta/telemetry artifact/synthetic flag); offline single HTML (0 external refs), HTML/MD parity. | `--no-html` → MD only; existing `--out` path semantics preserved (T16). |
| OC-P-05 | `tests/test_config_gate_paths.py` | `max_running >= C` gate on `run`, `ab`, `ab --abba`, `peer-run`, `smart-run` stages and `smart-run --trajectory`: `SystemExit` with "config gate" and no output file. | `max_running=None/"4"/-1/True`, missing meta, C=2 with max_running=1 → fail closed. |

## 7. Cancellation / OOM
| ID | File | Seam & assertions | Adversarial |
|---|---|---|---|
| OC-X-01 | new gaps file | CLI SIGINT/`cancel_event` cooperative stop (never mid-stream abort): partial JSON/HTML/MD persisted, `status="partial"`, `partial_reason="cancelled"`, `cancellation_observed` + `session_ended`. | Cancel before start → `skipped`, zero HTTP calls (T7). |
| OC-X-02 | new gaps file | `stream_chat` raises `asyncio.CancelledError`: completed measurements retained, tasks cancelled+gathered, `run_ended` emitted, `validate_smart_run==[]`. | Cancel during compaction → no generation increment, no admission. |
| OC-X-03 | new gaps file | `CUDA out of memory`, HTTP 507, `basalt_kv_refused_total{reason=oom}` → normalized refusal/capacity event with reason/class, `partial`, no crash; distinct from `context_limit`. | OOM containing "context" → not misclassified as `context_limit`. |
| OC-X-04 | new gaps file | First refusal latches `admin_lock`: no further `session_admitted`, no new tasks, all sessions have `stop_reason`, `partial_reason` preserves first reason. | Second concurrent refusal → first reason retained. |

## 8. ABBA / Pareto
| ID | File | Seam & assertions | Adversarial |
|---|---|---|---|
| OC-A-01 | `tests/test_b4_report.py` | Strict `A1,B1,B2,A2` per-cycle order + matched corpus/config/hardware hashes in `build_abba_diff`, `summarize_abba_blocks`, `build_comparison`; no unweighted mean fallback (missing A2 or B2 → `None` + reason, not mean of one block). | Swapped `A1,B2,B1,A2`, duplicate `A1`, mismatched `corpus_hash` → rejected/`mode="none"`. |
| OC-A-02 | `tests/test_b4_report.py` | Pareto uses one metric; missing arms in `pareto_missing`, axis/title/table name metric (extends Sol P0-5 test). | Per-variant metric fallback mix → rejected. |
| OC-A-03 | `tests/test_abba_extend.py` | `_aggregate_abba_cycles`: CI only from complete cycles; no mean fallback on partial cycle. | One incomplete cycle → `ci=None` + reason. |

## 9. Layout / visual (`@pytest.mark.visual`)
| ID | File | Seam & assertions | Adversarial |
|---|---|---|---|
| OC-V-01 | new gaps file | Playwright, or documented Edge/CDP fallback via `docs/evidence/b4-20261231/{cdp_shot.py,measure_cdp.py}`, renders populated + missing-data reports at 1600x1000, 1024x768, 390x844; screenshots + `measurements.json` in `docs/evidence/<run>/`, never `/tmp`. Assert `page_overflow==0`, first-screen KPIs/chart visible, labels/legends readable, no clipped desktop tables, mobile responsive `.tscroll` with sticky first column, `file://` external refs/requests == 0, 0 console/runtime errors. | Missing-data report must still show first-screen KPIs and honest `not supplied` reasons. |
| OC-V-02 | new gaps file | Animation two timepoints `t0 != t1`, GIF frame 1 complete, `prefers-reduced-motion` static equivalent, animation/static/Markdown core-number parity; no decorative animation or invented series. | No telemetry → no invented animated curve. |
| OC-V-03 | new gaps file | Single-report recommendation: executive overview first (model/checkpoint/engine/hardware, what was tested, key metrics, comparisons, critical limits, recommendation+evidence), compact setup below results; synthetic banner visible. | Oversized setup ahead of results → fail. |
| OC-V-04 | new gaps file | 390 px axis collision fix: measure SVG `<text class="tick">` bounding boxes; no adjacent overlap (gap ≥ 2 px), y labels not clipped left, effective tick font ≥ 10 px, axis captions present. | Long ticks (`1,234.567`, `100,000.00`) at scale 0.388/27-unit font; current `measurements.json` shows 94 px `tables_over` at 390 → adaptive tick count/spacing required. |
| OC-V-05 | new gaps file | Screenshots actually inspected; `visual_review.md` records per-viewport pass/fail + reviewer + Playwright or Edge/CDP version; skip marker in CI without browser, mandatory before owner signoff. | No certification from HTML source or test totals alone. |

## Regression commands
```bash
python -m pytest -q tests/test_owner_contract_gaps.py
python -m pytest -q tests/test_fairness_metrics.py tests/test_server_kv.py \
  tests/test_b4_report.py tests/test_abba_extend.py tests/test_config_gate_paths.py \
  tests/test_power_energy.py tests/test_trajectory_acceptance.py
python -m pytest -q -m visual tests/test_owner_contract_gaps.py   # browser/Edge-CDP
python -m pytest -q                                              # full suite
git diff --check
```
Preserve untracked `uv.lock`; do not run engines or modify production during regression.

## Live-run / owner-gated boundary
Every OC-* test uses ephemeral mocks (`conftest.py::server`, monkeypatched
`growing.stream_chat`, mock `/metrics`, tiny `MINI` thresholds) and marks any
generated report `synthetic: true`. No live GPU, no production endpoint or restart,
no config/engine flag changes, no fabricated W/J/tok/s/KV/hit-rate hardware values.
Actual 50k/200k block lengths, real Odyssey/Basalt fixtures, verified engine
spec-off evidence, real server telemetry/power and final visual signoff require a
separate owner-approved safe hardware window; native exact and API timing stay
separate. Persist commands, results and evidence in Git the same day; owner
approval is required before claiming contract closure.

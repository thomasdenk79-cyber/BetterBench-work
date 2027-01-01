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
| G2 blocks | B+T (synthetic) | `trajectory.py:resolve_trajectory_config`, `_normalize_blocks`, `_declared_prompt`, `_agent_loop`, `_do_compaction`; `config/trajectory-general.json` (`turns_per_block: 3`, `corpus_dir: config/standard-corpus`) | No real 50k/200k hardware run; declared corpus is short fixture prompts plus `_filler` padding |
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
| B4 report | B+T (synthetic) | `b4_report.py`, `tests/test_b4_report.py`; `docs/evidence/b4-20261231/`, `docs/evidence/oc-visual/` | No real GPU run; evidence is synthetic fixture data only |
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

# SOTA benchmark best-practice research — 2027-01-01

Evidence-backed mapping of current (2025–2027) LLM/agent benchmark practice onto
BetterBench at `bench/bba-smartrun` (HEAD `fa0d1f2`). All URLs accessed 2027-01-01.
**MISSING** = not in code; **PARTIAL** = present but below SOTA; **SATISFIED** =
implemented (live proof separate). No second framework, no production changes.

## Prioritized gaps

| ID / State | SOTA practice | Source | Current BetterBench | Proposed improvement | Contract change? |
|---|---|---|---|---|---|
| **P0-1 MISSING** | Outcome-/state grading instead of transcript claims; `pass^k` consistency. | Anthropic *Demystifying evals for AI agents* (2026-01-09) https://www.anthropic.com/engineering/demystifying-evals-for-ai-agents ; OpenAI *A shared playbook for trustworthy third party evaluations* (2026-05-29) https://openai.com/index/trustworthy-third-party-evaluations-foundations ; τ-bench ICLR 2025 https://proceedings.iclr.cc/paper_files/paper/2025/file/1b126cc38b8638e07bef37e7b2bb72bf-Paper-Conference.pdf ; Toolathlon ICLR 2026 https://proceedings.iclr.cc/paper_files/paper/2026/file/5783212d85c205ef823b8974d44872c5-Paper-Conference.pdf | `trajectory.py:_verify_probe_facts`, `_quality_measurement_fields`; `CONTRACT-INTERFACE §1.1` (`captured_model_text\|none`); live probes 15/15 `false` (`LIVE-EVIDENCE §2`) -> useful rate `null`. | Additive declarative code/state verifier enum + `pass^k` consistency metric; keep fact probes as separate diagnosis. | **YES (owner signoff needed)**: changes interpretation of OWNER CONTRACT §30 "quality"/useful completions. |
| **P0-2 MISSING** | Cumulative energy counter (NVML `nvmlDeviceGetTotalEnergyConsumption`, DCGM `DCGM_FI_DEV_TOTAL_ENERGY_CONSUMPTION`) vs 1-Hz gauge integration (39.27% mean error on 200 ms bursts); explicit GPU-board vs full-system/SUT-AC boundary. | lo0, *Measuring the power of a GPU* (2026-08-29) https://blog.lo0.es/en/posts/measuring-gpu-power-nvml-dcgm-sampling-errors ; MLCommons *power_measurement.adoc* https://github.com/mlcommons/inference_policies/blob/master/power_measurement.adoc ; MLPerf Inference Datacenter https://mlcommons.org/en/results/inference-datacenter ; Luo et al., *Where Does the Energy Go?* arXiv:2609.29707 https://arxiv.org/abs/2609.29707 ; DCGM Exporter https://docs.nvidia.com/datacenter/dcgm/latest/reference/dcgm-exporter-metrics.html ; ML.ENERGY NeurIPS 2025 https://proceedings.neurips.cc/paper_files/paper/2025/file/9dc510e3d7b0b3b2a58ffed7a3ad6b0f-Paper-Datasets_and_Benchmarks_Track.pdf | `power_sidecar.py:run_sidecar` (1-Hz `nvidia-smi`), `power.py:integrate_energy_j`, `fairness.py:_energy_summary` (`measured_wall_gpu`). | Optional counter-delta path with reset/wrap guard, preferred over trapezoid; trapezoid fallback labeled; separate `energy_boundary` (`gpu_board\|host_components\|sut_ac`) never mixed; DCGM throttle/violation context. | No (additive labels). |
| **P0-3 MISSING** | Multi-engine Prometheus/OpenMetrics mapping + KV block lifetime diagnostics. | vLLM *Production Metrics* (2026-12-12) https://docs.vllm.ai/en/latest/usage/metrics.html ; SGLang *Production Metrics* https://docs.sglang.io/docs/references/production_metrics ; OpenMetrics 1.0 https://prometheus.io/docs/specs/om/open_metrics_spec ; DCGM Exporter (above) | `server_kv.py:parse_prometheus_text` recognizes only `basalt_*`; `# TYPE`/`# HELP` ignored; no vLLM/SGLang/DCGM mapping. | Declarative `engine_metric_map` (`basalt\|vllm\|sglang\|dcgm`) onto existing normalized fields, `# TYPE` semantics, scope/TP-rank guards; optional KV block lifetime/idle/reuse-gap diagnostics. Never invent expert-tier counters. | No (same normalized fields + `source`). |
| **P0-4 MISSING** | Prefix-cache disruption at compaction boundaries (99.0% -> 27.0% hit rate in 13.5M Copilot sessions; median drop 57.8%). | CompactionBench (2026-11-09) https://www.preprints.org/manuscript/202611.0780 ; Compact-Bench arXiv:2610.31710 https://arxiv.org/abs/2610.31710 | `trajectory.py:_do_compaction` records tokens/summary/probes but no server prefix-cache delta. | Sample prefix-cache counters before compaction and first post-compaction turn; `prefix_cache_hit_rate_pre/post/drop` + compaction critical-path share (`null`+reason when absent). | No (additive telemetry/report). |
| **P0-5 MISSING** | ABBA statistical rigor: CI on paired differences, noise floor, correctness-before-timing, order-dependence check. | *Adding Error Bars to Evals* arXiv:2411.00640 https://arxiv.org/html/2411.00640 ; *Benchmarking honestly* (2026-12-01) https://techgopal.com/post/benchmarking-honestly ; Duplyakin et al. USENIX ATC'23 https://www.usenix.org/system/files/atc23-duplyakin.pdf | `b4_report.py:build_abba_diff` has mean/delta only; `metrics.py:paired_compare` exists for `ab` only. | Reuse `metrics.paired_compare` on cycle-paired A1/A2 vs B1/B2; 95% CI + noise floor `max(\|A1−A2\|/A,\|B1−B2\|/B)` + `inconclusive`; keep strict A1,B1,B2,A2 identity checks (§9). | No (additive CI columns). |
| **P0-6 MISSING** | SLO-qualified goodput + explicit cold/steady-state control; Poisson arrivals. | SGLang *Server Traffic Benchmark Guide* https://docs.sglang.io/docs/developer_guide/server_traffic ; *Benchmark and Profiling* https://docs.sglang.io/docs/developer_guide/benchmark_and_profiling | `fairness.py:usefulness_of` has quality+success without latency SLO; `report.py:prefill_cache_state` cold note only in classic path. | Declarative `slo:{ttft_ms,tpot_ms,e2el_ms}` + `slo_goodput_per_s`/`slo_attainment_pct` separate from `useful_completions_per_s`; steady-state/cold-cache segment labels; cache reset only on isolated instances. | No (additive). |
| **P1-7 PARTIAL** | WCAG 2.2.2 visible keyboard pause/stop for >5s animation + text/data-table equivalent; reduced-motion alone insufficient. | W3C WCAG 2.2 (2024-12-12) https://www.w3.org/TR/WCAG22 ; Chrome *Motion* https://developer.chrome.com/docs/modern-web-guidance/guides/ui-behaviors/motion ; USWDS *Data visualizations* (2026-10-20) https://designsystem.digital.gov/components/data-visualizations | `b4_report.py` reduced-motion + alt text + table captions; no visible pause/play button or per-chart data table. | Pause/Play button per GIF (paused = static first frame; default paused with reduced-motion); `<details>` data table under SVG charts; companion CSV/JSON link. | No (extends G11). |
| **P1-8 PARTIAL** | Machine-readable companion formats (canonical JSON + CSV + optional Parquet) from one normalized model. | gbench https://github.com/google-deepmind/gbench/blob/main/docs/results.md ; BenchBox https://benchbox.dev/docs/reference/result-formats.html ; AMD Primbench https://rocm.docs.amd.com/projects/primbench/en/latest/reference/primbench-json-output.html | `.json`, `.md`, `.html`, `.provenance.json`, `.telemetry.jsonl`, power CSV; normalized model in-memory only. | Additive `measurements.csv`/`rollups.csv` (with `*_reason` columns), optional Parquet; HTML/MD/CSV from same source. | No (additive to §7.3). |
| **P1-9 PARTIAL** | Energy denominator/request-shape transparency: gross J first, ISL/OSL distribution, J/output-token + window energy, explicit GPU-only caveat. | GPUSmith *Energy per Token* (2026-10-29) https://gpusmith.com/articles/en/energy-per-token-measurement-mlperf-power ; arXiv:2608.28044 https://arxiv.org/html/2608.28044 ; ML.ENERGY (above) | `fairness.py:_energy_summary`, `b4_report.py:energy_table_*`; no ISL/OSL distribution or non-GPU caveat. | Gross J + `useful_completions_total` + ISL/OSL median/distribution per stratum + `energy_per_output_token_j`; state non-GPU energy not measured, not zero. | No (additive report columns). |
| **P2-10 MISSING** | Explicit claim-type / elicitation / budget label in executive overview. | OpenAI (above); Anthropic (above) | `trajectory.py:_capability`; synthetic banner in `b4_report.py`. | Mandatory `claim_type: controlled_comparison\|native_exact\|api_timing\|strong_elicitation` + budget/limits in overview so cross-GPU/native-vs-API numbers are never misread. | No (clarifies §17/§32). |

## Already satisfied (design/implementation; live proof separate)

- **S-11** Shared wall-clock denominator, no summed durations, compaction tokens separated,
  matched denominators (`fairness.py:_wall_s`, `trajectory.py:summarize_trajectory`,
  `CONTRACT-INTERFACE §1.3/§2.4/§5`).
- **S-12** Client/server clock domains, provenance, `null`+reason, tri-state quality, no
  client-history/VRAM proxy (`server_kv.py:_time_domain`, `cli.py:_wall_epoch_offset`).
- **S-13** Growing-context/multi-turn realism, compaction-triggered admission, matched strata,
  Jain fairness, missing combinations reported (`trajectory.py`, `fairness.py`).
- **S-14** Native-exact vs API-timing honesty, strict ABBA identity, sample-size gate,
  no fabricated ITL on batched streams (`b4_report.py:build_abba_diff`, `report.py:sample_gate`).
- **S-15** Single-file offline HTML, inline CSS/JS, Base64 GIF, 0 external requests,
  responsive 1600/1024/390 px, reduced-motion, one normalized HTML/MD model
  (`docs/evidence/oc-visual/visual_review.md`).

## Limits and verification status

No official OpenAI/Anthropic guide for multi-turn *serving* benchmarks (concurrency, KV
pressure, J/task) was found; both are agent-eval quality guides. MLPerf Inference policies
read do not specify a multi-turn/compaction scenario. No official vLLM/SGLang Prometheus
counter for MoE expert demand hit rate or PLE residency was found — `CONTRACT-INTERFACE
§4.2/§4.3` remains correctly Basalt-specific with `null`+reason elsewhere. All gaps are
code/method gaps; no live hardware/power verification is implied.

## Addendum 2027-01-02 — NVML cumulative energy counter feasibility

A read-only probe on the Ada guest (`libnvidia-ml.so.1`, GPU1) succeeded:
`nvmlDeviceGetTotalEnergyConsumption` returned rc=0 and a monotonically
increasing mJ counter (`104,162,743 mJ` at probe time). So the P0-2 counter
path is technically feasible as an additive producer (separate
`power_counter.csv` with timestamp, UUID, energy_mJ_total and reset/wrap
guard) rather than changing the existing 8-column 1-Hz power CSV contract.
It was **not implemented in the original hardening pass**; the executed live
power evidence uses the hardened 1-Hz `nvidia-smi` sidecar with trapezoid
integration (`docs/evidence/power-window-20270102/README.md`).

Follow-up 2027-01-02: the additive consumer side is now implemented
(`betterbench/power_counter.py`: `power_counter.csv` parser, reset/wrap-guarded
counter-delta windows, `--counter-log` attachment and trapezoid cross-check,
contract §13.6, `tests/test_power_counter.py`). The standalone NVML producer
`tools/g2/power_counter_sidecar.py` was added in the same follow-up
(`tests/test_power_counter_sidecar.py` tests it with an injected reader). No
live counter capture was run at that point, so live counter evidence remained
pending; see the live run README under `docs/evidence/` for the executed
capture.

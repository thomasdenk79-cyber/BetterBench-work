# Live evidence — Qwen4-35B-A3B-NVFP4 on HP RTX PRO 4000 / P16 RTX 3500 Ada (2027-01-01)

Owner-requested first live tests after the OWNER CONTRACT gap package landed.
All numbers below are **measured on real hardware**, but they are **not a matched
A/B or ABBA comparison** (different GPUs, API timing vs native exact, and
different workloads). No causal patch or engine conclusion is drawn from them.

## 1. Production state and isolation

- `qwen4-basalt-hp.service` (HP RTX PRO 4000, port `8088`) was temporarily
  switched from `--max-running 1` to `--max-running 8`, then **restored** to the
  original unit (`--port 8088 --max-running 1`, `synthetic=False`).
  Backup: `live-qwen4-4000-20270101/qwen4-basalt-hp.service.orig-backup`.
- For clean API measurements, an isolated Qwen4 server was started on the P16
  guest RTX 3500 Ada at **port `18088`** (SSH tunnel hp `18089` → p16 → guest
  `18088`), so no other agent could inject requests into the measured port.
  Engine requested `--max-running 8`, guest granted **`concurrency.serving=3`**
  (KV capacity with `--kv-pool auto` on 12 GiB VRAM); the generated server-meta
  records `max_running=3` (effective capacity) and `synthetic=false`.
- `basalt-bench` refuses the Ada as main card (`sm_89`; requires `sm_120`), so
  native exact evidence was run on the HP RTX PRO 4000 (`sm_120`) in a short
  stopped-production window; production was restarted immediately afterwards.

## 2. BetterBench canonical trajectory — live CX=3 on RTX 3500 Ada (API timing)

Evidence: `live-qwen4-ada-20270101/report.{json,md,html,provenance.json}` and
`report.telemetry.jsonl`.

- Command: `betterbench smart-run --endpoint http://127.0.0.1:18089/v1
  --model qwen4-ada-bench --trajectory --profile
  docs/evidence/live-qwen4-ada-20270101/trajectory-live-cx3.json
  --server-meta .../server-meta.json --engine-instance-id pid:1624390@9170169`
- Profile: `cx=3`, `blocks=[prose,struct,conv,raw]`, `turns_per_block=2`,
  `block_increment_tokens=1500` (mini live thresholds, **not** 50k/200k),
  `hard_limit_tokens=12000`, `requested_trigger_tokens=6000`,
  `compact_to_tokens=1200`, `quality_probes.enabled=true`.
- Result: `status=complete`, admitted `A1, A2, A3`, `peak_active_decode=3`,
  3 agents × 12 measurements, **6 real compactions** (2 per session),
  98 ordered events (`compaction_succeeded` on last-admitted agent triggers
  next admission), `wall_s=759.15 s`, 30 productive turns, 6 compaction turns.
- Tokens/rates: 7,680 productive completion tokens,
  7,200 compaction summary tokens (kept separate),
  `productive_output_tokens_per_s=10.12` (shared wall clock,
  **not** sum of durations), mean `ttfa_ms=19566.4 ms` (`ttfa_n=36`),
  14,808 update gaps (`chunking=batched`, so `itl_ms=null` with reason).
- Quality/telemetry honesty: 15 probed turns with `quality_verified=false`
  (model did not reproduce injected anchor facts), 21 `unknown` (no probe);
  `useful_completions_per_s=null` with reason, `fairness_index_useful_rate=null`.
  535 real `/metrics` samples collected; `demand_hit_rate` stays `null` with
  reason `replica marker absent: capacity cannot be verified as primary over
  HTTP`, no client-history or VRAM proxy.

## 3. `basalt-bench` native exact — live on RTX PRO 4000 (`--max-running 8`)

Evidence: `live-qwen4-4000-20270101/basalt-bench-native.json` and
`basalt-bench-native.stderr.log`.

- Command: `basalt-bench --model /srv/llm-models/pr4057-screening/Swift-Qwen4-35B-A3B-NVFP4.basalt
  --engine /srv/community-repos/basalt-hp-latest-20261231-kvauto/bin/basalt
  --gpu 0 --kv int8 --kv-pool auto --max-running 8 --expert-cache auto
  --ple-io ram --spec 8 --pool-workers 8 --prompt-cache 2
  --conversation-cache-mib 8192 --conversation-cache-slots 4
  --vram-reserve-mib 256 -t conv,struct,prose -p 16384 -r 1 -o json`
- `engine_info`: engine `0.12.0`, commit `9efc4a6ce1-dirty`, NVFP4, int8 KV,
  `--spec 8`, `batch_slots=8`, `elastic_kv_ceiling=133760`,
  experts 11.4 GiB VRAM (67%) / 5.5 GiB RAM (33%).
- Results (native exact, per-fixture fresh engine process):
  - `tg conv`: **256.24 tok/s** (1025 tokens, acceptance 61.28%, draft len 2.84)
  - `tg struct`: **529.48 tok/s** (7630 tokens, acceptance 93.70%, draft len 6.96)
  - `tg prose`: **214.47 tok/s** (1200 tokens, acceptance 53.28%, draft len 2.20)
  - `pp16384`: **10,710.3 engine tok/s / 10,000.3 wall tok/s**
    (16,676 prompt tokens, 1,557 ms prompt, first token 1.668 s)

## 4. Bugs found by the live tests (fixed and regression-tested)

1. **Clock-domain offset in `_cmd_smart_trajectory`**: `wall_offset_s` mixed
   recorder-relative monotonic seconds with wall-clock epoch, so power windows
   reported `no power samples overlap window` (`attempt-1-clock-offset/`,
   `report-c1.json` before the fix). Fixed via
   `cli._wall_epoch_offset(started_wall, mono_at_start, origin_s)` =
   `T0 - M0 + origin_s`; live `report-final.json` now records
   `wall_offset_s=1798806746.44` (real wall epoch, no uptime offset).
   Regression test `test_oc_clock_epoch_offset_aligns_recorder_relative_time`.
2. **Null without reason**: `fairness.fairness_summary` returned
   `useful_completions_per_s=None` without `useful_completions_per_s_reason` on
   live documents; fixed to always pair the null with a concrete reason
   (`report-final.json`: `"no useful completions (N_useful=0)"`).

Both fixes are in the working tree and covered by targeted tests.

## 5. What is NOT proven

- No 50k/200k canonical context blocks or configured CX=4+ on a valid slot
  capacity (Ada granted 3 slots; 4000 prod restored to 1 slot).
- No matched A/B, ABBA, or native-vs-API same-GPU/same-workload comparison:
  the basalt-bench numbers are sm_120/4000 native exact; the BetterBench
  trajectory is sm_89/Ada API timing with mini thresholds.
- No verified retained facts/quality (probes failed on real model output),
  no expert demand hit rate (replica marker absent), no RAW spec-off control arm.
- **Live power/energy was not captured**: the strict UUID 1-Hz `power_sidecar`
  on the guest hard-failed with `nvidia-smi timed out after 2.0s` / `4.0s`
  under guest contention (Hy4.1 prod on GPU 0). The clock-domain conversion is
  fixed and unit-tested, and `report-final.json` records a valid epoch
  `wall_offset_s`, but no live power CSV exists for that run; earlier failed
  attempts remain in the evidence folder as honest records.
- Cleanup: isolated Ada bench server on `18088` stopped, SSH tunnel removed,
  HP Qwen4 production active on `8088` with `--max-running 1` (restored).

## 6. Architect hardening follow-up (2027-01-01, code/tests only — no new live run)

The live power failure (`nvidia-smi timed out after 2.0s` / `4.0s`, guest
contention) exposed a hard 2 s timeout with no retry and whole-window abort.
Implemented in the working tree:

- `power_sidecar.py`: default query timeout **6 s** (`--query-timeout`),
  bounded transient-timeout retries (`--max-retries`, default 2); UUID/format/
  rc errors remain strict fail-closed and are never retried; exhausted
  polling/final timeouts emit an explicit `INVALID_POWER_GAP` marker with
  `gap_s=` and keep the CSV (no zero fill, no interpolation).
- `power.py`: integrals run only over measured sub-intervals outside gap
  markers; multi-GPU coverage uses the worst GPU; fully gapped windows give
  null energy with reason and coverage 0.
- Clock domains: recorder events remain `monotonic_ns:seam` (relative), server
  telemetry uses `monotonic_ns:absolute`; missing `wall_origin_monotonic_s`
  no longer falls back to a monotonic/epoch mix. New
  `betterbench power-attach RUN_JSON --power-log CSV` post-processes a saved
  document with a finished CSV, recomputes fairness and re-renders HTML/MD
  from one normalized model; `report-aligned`-style ad-hoc scripts are no
  longer needed.
- Live-evidence render defects fixed in code: model/endpoint/corpus hash now
  resolve from `env`/`run`/provenance sidecar (previous saved reports showed
  `Modell: not supplied`, endpoint `?`, false corpus-hash warning even though
  `report.provenance.json` existed); per-C table duplicate `C1`/`1` and
  "scaling entry missing" fixed; null rates/energy render with reasons;
  unverified useful rate at an observed C level is null+reason instead of
  `0.0000`.

Targeted tests: 22 + 228 + 74 passed (see `docs/CONTRACT-STATUS.md`).
Not re-proven in this original pass (power overlap was later closed in §7):
live power CSV overlap after the clock fix (no new hardware run in this pass),
live repeated `nvidia-smi` under contention, and human visual re-sight after
the report change. The saved live reports in this folder were not mutated by
this pass; the orchestrator can re-render them via
`betterbench power-attach docs/evidence/live-qwen4-ada-20270101/report-final.json --power-log <csv>`
once a matching CSV is available.

## 7. Update 2027-01-02 — live power-aligned run on Ada GPU1

The previously open power-overlap item was closed in a coordinated window on
Ada GPU1 (`qwen4-ada-bench` isolated on port `18088`, GPU0 untouched):
hardened 1-Hz sidecar (GPU1-filtered `nvidia-smi`, 80 samples, 1 UUID,
`gaps=0`, `failed_queries=0`) + `smart-run` C1 + `power-attach --csv` gave
`energy_j=3553.75 J`, `coverage=1.0`, `energy_per_output_token_j=1.388 J/tok`,
`energy_per_useful_task_j=null` (no verified useful outcomes). Full evidence,
hashes and limits: `docs/evidence/power-window-20270102/README.md` (commit
`c375c7d`). Still open: matched A/B/ABBA on real engines, 50k/200k lengths,
human visual sign-off, and repeated `nvidia-smi` under heavy contention.

# Power-aligned live run — RTX 3500 Ada GPU1, 2027-01-02

**Status: executed successfully in the coordinated window** (Ada GPU1 freed by
the Hy41-Perf orchestrator; GPU0 / Hy4.1 production on `8080` was not touched;
`qwen4-ada` systemd stayed off). The run used the hardened 1-Hz sidecar,
`power-attach`, CSV sidecars and the SOTA evaluator on a real engine.

## Window and isolation

- Host: guest VM `p16-ubuntu2604` (`vm`, `192.168.250.100`), **GPU1 NVIDIA RTX
  3500 Ada Generation Laptop GPU** (`GPU-0b9d76fe-7b25-d7af-6165-babbeb1ef35b`),
  GPU0 untouched.
- Own isolated serve on port `18088` (`qwen4-ada-bench`), started
  `2027-01-02T00:22:58Z`; flags: `--gpu 1 --max-running 1 --max-queue 2
  --kv int8 --kv-pool auto --spec 8 --ple-io ram --pool-workers 8
  --prompt-cache 2 --conversation-cache-mib 2048 --conversation-cache-slots 2
  --vram-reserve-mib 0`, binary `/srv/llm-tools/basalt-qwen4-ada/bin/basalt`
  (SHA `d087ee01b82e7401c2395cd1df32add66d5318daa4a641138d519d1e9958a4af`),
  pack `/srv/llm-models/qwen4-ple-ab/Swift-Qwen4-35B-A3B-Basalt/Swift-Qwen4-35B-A3B-NVFP4.basalt`
  (NVFP4, SHA `e8b3afdd3494e4b6230fe15e627bda6fdac972787de7110701f55f3fce307052`).
- Endpoint for the hp-side BetterBench: SSH tunnel `127.0.0.1:18089 ->
  guest 127.0.0.1:18088` (`vm`).
- Cleanup verified: isolated serve stopped, port `18088` closed, SSH tunnel
  closed, GPU1 returned to 38 MiB / 0 % utilization. No production service was
  stopped or changed.

## Hardened power sidecar

The standalone hardened `betterbench/power_sidecar.py` was copied to the guest.
Because `nvidia-smi` sees both guest GPUs, a tiny `--nvidia-smi` wrapper
filtered `nvidia-smi` rows to **GPU index 1 only** (the target), and the
sidecar was started with the exact GPU1 UUID and bounded knobs:

```bash
python3 /tmp/opencode/power_sidecar.py \
  --nvidia-smi /tmp/opencode/nvidia-smi-gpu1.sh \
  --uuids GPU-0b9d76fe-7b25-d7af-6165-babbeb1ef35b \
  --out /tmp/opencode/power.csv --until-file /tmp/opencode/stop.flag \
  --interval 1 --query-timeout 8 --max-retries 2
```

Result: **80 samples, 1 UUID, gaps=0, failed_queries=0, stop=until-file**
(no `nvidia-smi` timeout under the isolated GPU1; no gap markers).
CSV: `power.csv` (SHA-256
`be344f41eefa0a5a507b7de17d265150f11f2f88ceefd9d8fcf6ecd066f13b15`).

## Benchmark run and power attach

```bash
BETTERBENCH_NO_UPDATE_CHECK=1 .venv/bin/betterbench smart-run \
  --endpoint http://127.0.0.1:18089/v1 --model qwen4-ada-bench \
  --trajectory docs/evidence/live-qwen4-ada-20270101/trajectory-live-c1.json \
  --server-meta docs/evidence/power-window-20270102/server-meta.json \
  --out docs/evidence/power-window-20270102/report.json --csv

BETTERBENCH_NO_UPDATE_CHECK=1 .venv/bin/betterbench power-attach \
  docs/evidence/power-window-20270102/report.json \
  --power-log docs/evidence/power-window-20270102/power.csv \
  --out docs/evidence/power-window-20270102/report-attached.json --csv
```

- `server-meta.json`: fresh live `guest-server-meta/1` from
  `tools/g2/emit_guest_server_meta.py` against the isolated serve status
  (`max_running=1`, `max_queue=2`, freshness ok).
- Run: `status=complete`, 12 measurements (10 productive, 2 compaction),
  1 session, 2 real compactions, shared wall `36.16 s`,
  `productive_output_tokens_per_s=70.80` (shared wall clock, no summed
  durations). C1 mini live thresholds (not 50k/200k).
- Quality honesty: 5 probed productive turns `quality_verified=false` (the
  model did not reproduce injected anchor facts), the rest `unknown`; therefore
  `useful_completions_total=0` and `energy_per_useful_task_j=null` with the
  honest denominator reason. No zero-fill or proxy.

### Energy result (from `report-attached.json`)

| Field | Value |
|---|---:|
| `energy_j` (gross, GPU1 board) | **3553.75 J** |
| `energy_coverage_fraction` | **1.0** |
| `energy_basis` / `energy_boundary` | `measured_wall_gpu` / `gpu_board` |
| `energy_per_output_token_j` | **1.388 J/tok** (2560 productive completion tokens) |
| `energy_per_useful_task_j` | `null` + reason (`N_useful=0`) |
| ISL median / OSL median | 3670 / 256 tokens |
| non-GPU energy | `not_measured` (caveat recorded; not zero) |

## Artifacts and hashes

- `report-attached.json` — final normalized run document (SHA-256
  `7d9f0a44b11206b74f15c2322e49ba9966c5c7272ce28416fb2b05c4a77eb6d5`)
- `report-attached.{html,md,provenance.json}` — same normalized model
- `report.{json,html,md,provenance.json}` — pre-attach run (kept for audit)
- `measurements.csv`, `rollups.csv` — additive sidecars from the same model
- `power.csv` — raw hardened 1-Hz GPU1 CSV (80 samples, 0 gaps)
- `server-meta.json` — live guest server meta (SHA-256
  `b6610921b4dec3db909fe4ebeb1b62380400a9a850eaa731575a74846d6d4f9d`)

Static offline HTML checks on `report-attached.html`: 0 external
`src`/`href` resources, 1 animated GIF paired with 1 keyboard-accessible
motion-control `<button>`, 2 SVG charts, 4 `<details>` data tables and 21
tables. This is a structural check, not a human/vision PNG sign-off.

## Limits

- One C1 mini-threshold run (not the 50k/200k canonical lengths); no matched
  A/B/ABBA arm on this engine; no human/vision PNG sign-off.
- Energy covers GPU1 board power only; CPU/RAM/SSD/PSU/facility energy are not
  measured. `energy_per_useful_task_j` is intentionally null because no useful
  outcome passed verification.
- The sidecar wrapper intentionally filters `nvidia-smi` to GPU1; the raw CSV
  therefore contains only the target UUID (GPU0 was not measured here).

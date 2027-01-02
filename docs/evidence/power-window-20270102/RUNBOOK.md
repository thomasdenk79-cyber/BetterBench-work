# Power-aligned live run — window runbook (2027-01-02)

**Status: executed successfully on 2027-01-02 (Ada GPU1, port 18088) — see
`README.md` for results and hashes.** This file remains the reusable procedure
for a future window. Do not stop production engines (`8080`/`8081`/`8088`)
outside an explicitly coordinated window with trap restore. The executed run
used a tiny `--nvidia-smi` wrapper to select GPU1 only (both guest GPUs are
visible to raw `nvidia-smi`); GPU0/Hy4.1 was untouched.

## Preconditions

1. Orchestrator confirms a free GPU window and the exact host/GPU.
2. Backup the production unit/config before any stop:
   `docs/evidence/live-qwen4-4000-20270101/qwen4-basalt-hp.service.orig-backup`
   (existing backup for HP; verify against current unit).
3. A `trap` or equivalent restores the original production service/process on
   every exit path. Never run without an active restore proof.
4. GPU UUID for the sidecar:
   `nvidia-smi --query-gpu=uuid --format=csv,noheader` (on the measured host).

## HP RTX PRO 4000 window (existing isolated-port pattern)

Use only after the window is granted; replace `<GPU-UUID>` and `<port>` with the
coordinated values (prefer isolated `18088`, not production `8088`).

```bash
cd /srv/community-repos/BetterBench-wt-bba
OUT=docs/evidence/power-window-20270102
mkdir -p "$OUT"
rm -f "$OUT/stop.flag"

# 1) Start hardened 1-Hz sidecar BEFORE the benchmark; it stops when stop.flag appears.
BETTERBENCH_NO_UPDATE_CHECK=1 .venv/bin/betterbench power-sidecar \
  --uuids '<GPU-UUID>' \
  --out "$OUT/power.csv" --until-file "$OUT/stop.flag" \
  --query-timeout 8 --max-retries 2 &
SIDE=$!

# 2) Run a small C1 trajectory against the isolated bench server (max-running 1 profile).
BETTERBENCH_NO_UPDATE_CHECK=1 .venv/bin/betterbench smart-run \
  --endpoint http://127.0.0.1:<port>/v1 --model qwen4-bench \
  --trajectory --profile docs/evidence/live-qwen4-ada-20270101/trajectory-live-c1.json \
  --server-meta docs/evidence/power-window-20270102/server-meta.json \
  --power-log "$OUT/power.csv" --csv \
  --out "$OUT/report.json"

# 3) Stop the sidecar cleanly, then attach/render from the same normalized model.
touch "$OUT/stop.flag"
wait "$SIDE"
BETTERBENCH_NO_UPDATE_CHECK=1 .venv/bin/betterbench power-attach \
  "$OUT/report.json" --power-log "$OUT/power.csv" --csv --out "$OUT/report-attached.json"
```

Note: `server-meta.json` must state the actual `max_running` of the isolated
server; never claim more than was measured (`--max-running` requested may be
lowered by the engine, e.g. KV-pool auto). A C1 run needs `max_running >= 1`.

## Ada guest RTX 3500 window (isolated port `18088`, tunnel `18089`)

Same sequence over SSH to the guest, measuring the guest GPU UUID there and
using the hp tunnel `18089` as the endpoint. The previous Ada evidence is
`docs/evidence/live-qwen4-ada-20270101/`; do not reuse its stale power CSV
(`power-c1.csv` does not overlap the final run window). `power-attach` must
report a real overlap and coverage `>= 0.999999` for
`energy_per_useful_task_j`; otherwise the result stays `null` + reason.

## Acceptance checks after the run

- Hardened sidecar CSV has a consistent UUID, 1-Hz rows and no unexplained gap
  (or explicit `INVALID_POWER_GAP` markers).
- `report-attached.json` contains `wall_offset_s` and a non-null `energy_j` only
  for a real overlapping window; `energy_per_useful_task_j` stays `null` if no
  verified useful outcomes exist.
- `measurements.csv` / `rollups.csv` exist and preserve `*_reason` columns.
- Record exact commands, timestamps, GPU UUID, `server-meta`, power coverage and
  commit the evidence (no `/tmp` for citable data; no automatic push).

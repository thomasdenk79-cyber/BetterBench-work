# Lane 3 #66/#72 preparation evidence (2027-01-02)

Branch `lane3/harness-66-72` (worktree `/srv/community-repos/BetterBench-wt-lane3`,
base `bench/bba-smartrun` @ `e35375b`).

## Deliverables (GPU-free, dry-tested)
- `scripts/hw_metadata.py` — read-only collector for **#72**: GPU model/UUID/PCI BDF,
  VRAM total/used, power limit + draw (mobile `[N/A]` → `power_limit_w=null`,
  `power_limit_verified=false`, never 0), avg/max util, SM clock + max, throttle
  reasons, temperature, CPU model/cores, RAM total/available, driver/CUDA,
  engine binary SHA-256 + pack SHA-256, `max_running`, `kv_pool`. Sampling via
  `nvidia-smi`, `/proc`, `lscpu`, `free`; no GPU load.
- `config/lane3-c1c8.json` — #66 contract: c1..c8 (`concurrency_levels` 1..8),
  categories `prose/conv/struct/raw` (raw/conv/structured/prose), stages
  1k/4k/8k, `max_running=8`, `kv_pool=auto`, resident experts 1.55sqt/STQ,
  session growth 200k + compact to 16384 (#71 `trajectory-general.json`, CX=4).
- `scripts/run_lane3_c1_c8.sh` — harness: before/after #72 metadata,
  `betterbench smart-run --trajectory general --server-meta ...` (agent-mix
  growing sessions) + per-category `betterbench run --concurrency` with c1..c8
  levels; `--dry-run` emits the command plan without endpoint contact;
  `trap restore_state` hook for isolated windows (no implicit engine stop).

## Dry-run measurements (read-only, no GPU load)
- `hw-metadata-dryrun-hp.json`: `hp`, RTX PRO 4000 Blackwell Laptop,
  `0000:02:00.0`, 16303 MiB total / 15534 MiB used, power limit `[N/A]`
  (unverified, mobile), CPU Ultra 9 285HX, driver 620.85.02, RAM 95969/5365 MiB.
- `hw-metadata-ada-dryrun.json`: `vm p16-ubuntu2604` GPU1, RTX 3500 Ada
  Laptop, `0000:09:00.0`, 12282 MiB total / 10880 MiB used, util 100 %,
  SM 2295/3105 MHz, power limit `[N/A]` (mobile), CPU i9-13950HX.
- `harness-dryrun.txt`: config validation OK, full c1..c8 command plan emitted.
- `hw-metadata-template.json`: #72 blank template (`null = UNKNOWN`, never 0).
- Syntax gates: `python3 -m py_compile scripts/hw_metadata.py` + `bash -n scripts/run_lane3_c1_c8.sh` OK.

## Window protocol (owner requirement)
1. Duration 3–5 min, isolated port, no Prod stops on `:8080` (Hy4.1-6000),
   `:8081`/`:18081` (Ada Qwen4), `:8088` (HP Qwen4) without owner approval.
2. `trap` restores the original serving state on EXIT/INT/TERM.
3. Before/after #72 snapshots + raw BetterBench JSON/CSV in this directory,
   committed and pushed the same day.

## Companion documents
- `window-requests.md` — R1 Hy4.1-6000 (`:8080`, after #70), R2 HP-4000
  (`:8088`), R3 Ada (currently **not** requested: BetterBench owns the window);
  3–5 min, no Prod stop/restart, trap restore, #72 snapshot before/after;
  owner/engine-tuner decides.
- `task67-readonly-diag-plan.md` — #67 read-only TPC/ReBAR diag
  (`diag-unlock.py --inventory/--bdf/--bar1-scan`, no `--reapply`), tool matrix,
  `10de:27bb` support gap, cuBLAS/PyTorch correctness gate, before/after matrix.

## Status / blockers (05:35Z)
- Ada GPU1 currently occupied by the owner-approved BetterBench/Ada-tuning
  window (`18092 -> vm 18081`, `ada-v4-bin` /
  `Qwen4-35B-A3B-STQ-2.000bpw-6GB-8GB-v4.basalt`,
  `--kv nvfp4 --kv-pool on --max-running 8`, started 05:28Z,
  `/srv/llm-models/ada-baseline-20270102/`). No competing engine start.
  Adopt BetterBench's c1..c8 measurement series as the #66 Ada arm instead of
  measuring twice; add only missing categories / 200k+Compact (#71) / #72.
- HP-4000 and Hy4.1-6000 arms need short coordinated windows (Prod engines).
- **Correction to earlier Lane 3 research**: "disabled shader unlock = NO-GO"
  was **wrong**. Current tools `physicsdolphin/nv-uefi-unlocker` (UEFI
  pre-driver, GPC/TPC + SS + ReBAR, temporary per cold boot, Linux read-only
  `tools/diag-unlock.py`) and `JustAResearcher/gpu-unlock-ada` (Linux kernel
  module, AD102/AD103/AD104 2782/2783/2786; our `10de:27bb` AD104GLM is
  **not listed** → check diag/support, document as blocker or issue) make
  shader unlock a real #67 option. Undervolting Ada: `simple-nvidia-undervolt`
  / `NV-UV` (Windows), NVML on Linux; mobile power limit `[N/A]`.
  Full correction with sources: `luni-lab-agent-memory/bundles/memory/beob-20270102-shader-unlock-korrektur-ada.md`.

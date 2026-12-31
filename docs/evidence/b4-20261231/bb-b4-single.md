# BetterBench report

- **endpoint**: `http://127.0.0.1:18099/v1`  ·  **model**: `A1`  ·  **host**: hp
- **corpus**: v1.0  ·  **sampling**: greedy  ·  **passes/cat**: 3  ·  corpus prefix-cache: cold (nonce)  ·  **prefill**: intended cold (fresh nonce per pass, independent of the corpus nonce; hit share reported per depth)
- **comment**: repo:BetterBench branch:bench/bba-smartrun commit:b8f8682 patch:PR-5134
- **hardware**: unlabelled (client machine; server hardware only via --note)
- **measurement**: `client_http_stream` · tokenization: server_usage · token_source runs: not recorded per run

## Überblick: was wurde gemessen

**Datenstatus:** synthetisch / kein Hardwarelauf

**Urteil / Kurzfassung:** Prefill 4,200.0 tok/s · Decode 199.5 tok/s · Energie 2.4200 J/tok — Einschränkung: Datenstatus: synthetisch / kein Hardwarelauf (Fixture-Daten)

**Modell:** A1 · **GPU:** NVIDIA RTX PRO 6000 Blackwell Workstation Edition · NVIDIA RTX 3500 Ada Generation Laptop GPU · **Engine/Patch:** binary_path=/srv/llm-tools/basalt-qwen4-ada/bin/basalt · binary_version=v0.12.0 (a6767556a3da) · build_commit=a6767556a3da886d63cc9bfe3f8f0f07e57dd751; PR-5134 kernel scheduling; PR-5328 parser · **Methode:** client_http_stream (HTTP-Stream, inkl. Netz/Parse) · Tokenisierung: server_usage · Prefix-Cache kalt (Nonce je Lauf)

| Headline | Wert | Quelle |
|---|---:|---|
| Prefill tok/s (Headline) | 4,200.0 | prefill median @ 16000 |
| Decode tok/s | 199.5 | single-stream token-weighted decode |
| Energie / Token | 2.4200 J/tok | sum of stages |

### C1..CX gesamt (Aggregat tok/s)

| Level | Aggregat tok/s |
|---|---:|
| C1 | 85.0 |
| C2 | 151.8 |
| C4 | 250.0 |
| C8 | 369.6 |

| Messgegenstand | Wert |
|---|---|
| Modell | A1 |
| GPU | NVIDIA RTX PRO 6000 Blackwell Workstation Edition · NVIDIA RTX 3500 Ada Generation Laptop GPU |
| Checkpoint | /srv/pack-ext4/qwen4-test/model.basalt · SHA e8b3afdd3494e4b6230fe15e627bda6fdac972787de7110701f55f3fce307052 |
| Engine | binary_path=/srv/llm-tools/basalt-qwen4-ada/bin/basalt · binary_version=v0.12.0 (a6767556a3da) · build_commit=a6767556a3da886d63cc9bfe3f8f0f07e57dd751 · SHA d087ee01b82e7401c2395cd1df32add66d5318daa4a641138d519d1e9958a4af |
| Getestete PR-Patches | PR-5134 kernel scheduling; PR-5328 parser |
| Methode | client_http_stream (HTTP-Stream, inkl. Netz/Parse) · Tokenisierung: server_usage · Prefix-Cache kalt (Nonce je Lauf) |
| Host / Zeit | p16-ubuntu2604 · 2026-12-31T13:00:00Z |

**Wichtigste Einschränkungen / Urteil:**

- Datenstatus: synthetisch / kein Hardwarelauf (Fixture-Daten)
- SSD-Leserate nicht geliefert (not supplied)
- 3 Pflichtfelder fehlen: SSD-Leserate, KV-/Expert-Hit-Rate, KV-/Expert-Residency-Volumen
- kein Client-System-Sampler im Rohergebnis

### Pflichtfelder je Lauf

*Quelle: provenance.json.server. Fehlende Metadaten bleiben `not supplied`.*

| Feld | Wert |
|---|---|
| GPU-Modell | NVIDIA RTX PRO 6000 Blackwell Workstation Edition · NVIDIA RTX 3500 Ada Generation Laptop GPU |
| GPU-Wattlimit | GPU0 450 W · GPU1 not supplied |
| GPU-VRAM belegt / gesamt | GPU0 21,234 / 97,887 MiB (21.7%) · GPU1 38 / 12,282 MiB (0.3%) |
| GPU-Wattverbrauch (letzte Probe / Peak) | GPU-0b9d76fe-7b25-d7af-6165-babbeb1ef35b: last 80.0 W · peak 80.0 W; GPU-780d3589-9811-40ec-db66-93a9146697f3: last 400.0 W · peak 400.0 W |
| CPU-Modell | Intel(R) Xeon(R) w9-3595X |
| CPU-Last | loadavg_1m=0.42, loadavg_5m=0.35, loadavg_15m=0.3, logical_cpus=32 |
| SSD-Typ / Größe | ext4 on ssd (/dev/nvme0n1p2) · ext4 · size not supplied (not in guest meta) |
| SSD-Leserate | not supplied (not derivable from guest meta) |
| KV-/Expert-Hit-Rate | not supplied (keine verifizierte Server-Telemetrie; ein Stock-Sample ist keine Demand-Hit-Rate) |
| KV-/Expert-Residency-Volumen | not supplied (keine Server-KV-/Expert-Volumina im Rohergebnis; kein Client-History-/VRAM-Proxy) |
| Checkpoint-Pfad | /srv/pack-ext4/qwen4-test/model.basalt |
| Checkpoint-Größe / Quantisierung | 32.0 GiB (34,359,738,368 B) · quant NVFP4 |
| Checkpoint-SHA-256 | e8b3afdd3494e4b6230fe15e627bda6fdac972787de7110701f55f3fce307052 |
| Engine-Version / Pfad | binary_path=/srv/llm-tools/basalt-qwen4-ada/bin/basalt · binary_version=v0.12.0 (a6767556a3da) · build_commit=a6767556a3da886d63cc9bfe3f8f0f07e57dd751 |
| Engine-SHA-256 | d087ee01b82e7401c2395cd1df32add66d5318daa4a641138d519d1e9958a4af |
| Getestete PR-Patches | PR-5134 kernel scheduling; PR-5328 parser |

### Leistung, Wattkurve und Energie

- **Wattkurve GPU-0b9d76fe-7b25-d7af-6165-babbeb1ef35b**: n=12, letzte Probe 80.0 W, Peak 80.0 W, Mittel 71.7 W
- **Wattkurve GPU-780d3589-9811-40ec-db66-93a9146697f3**: n=12, letzte Probe 400.0 W, Peak 400.0 W, Mittel 362.5 W

### Watt-Zeitreihe (1-Hz, t_rel_s / W)

| Variante | GPU | t_rel_s | Leistung W |
|---|---|---:|---:|
| A1 | GPU-0b9d76fe-7b25-d7af-6165-babbeb1ef35b | 0.0 | 40.0 |
| A1 | GPU-0b9d76fe-7b25-d7af-6165-babbeb1ef35b | 1.0 | 50.0 |
| A1 | GPU-0b9d76fe-7b25-d7af-6165-babbeb1ef35b | 2.0 | 60.0 |
| A1 | GPU-0b9d76fe-7b25-d7af-6165-babbeb1ef35b | 3.0 | 70.0 |
| A1 | GPU-0b9d76fe-7b25-d7af-6165-babbeb1ef35b | 4.0 | 80.0 |
| A1 | GPU-0b9d76fe-7b25-d7af-6165-babbeb1ef35b | 5.0 | 80.0 |
| A1 | GPU-0b9d76fe-7b25-d7af-6165-babbeb1ef35b | 6.0 | 80.0 |
| A1 | GPU-0b9d76fe-7b25-d7af-6165-babbeb1ef35b | 7.0 | 80.0 |
| A1 | GPU-0b9d76fe-7b25-d7af-6165-babbeb1ef35b | 8.0 | 80.0 |
| A1 | GPU-0b9d76fe-7b25-d7af-6165-babbeb1ef35b | 9.0 | 80.0 |
| A1 | GPU-0b9d76fe-7b25-d7af-6165-babbeb1ef35b | 10.0 | 80.0 |
| A1 | GPU-0b9d76fe-7b25-d7af-6165-babbeb1ef35b | 11.0 | 80.0 |
| A1 | GPU-780d3589-9811-40ec-db66-93a9146697f3 | 0.0 | 220.0 |
| A1 | GPU-780d3589-9811-40ec-db66-93a9146697f3 | 1.0 | 265.0 |
| A1 | GPU-780d3589-9811-40ec-db66-93a9146697f3 | 2.0 | 310.0 |
| A1 | GPU-780d3589-9811-40ec-db66-93a9146697f3 | 3.0 | 355.0 |
| A1 | GPU-780d3589-9811-40ec-db66-93a9146697f3 | 4.0 | 400.0 |
| A1 | GPU-780d3589-9811-40ec-db66-93a9146697f3 | 5.0 | 400.0 |
| A1 | GPU-780d3589-9811-40ec-db66-93a9146697f3 | 6.0 | 400.0 |
| A1 | GPU-780d3589-9811-40ec-db66-93a9146697f3 | 7.0 | 400.0 |
| A1 | GPU-780d3589-9811-40ec-db66-93a9146697f3 | 8.0 | 400.0 |
| A1 | GPU-780d3589-9811-40ec-db66-93a9146697f3 | 9.0 | 400.0 |
| A1 | GPU-780d3589-9811-40ec-db66-93a9146697f3 | 10.0 | 400.0 |
| A1 | GPU-780d3589-9811-40ec-db66-93a9146697f3 | 11.0 | 400.0 |

| Stufe | Energie (J) | Tokens | Energie/Token (J) | Abdeckung (s) |
|---|---:|---:|---:|---:|
| stage: stage | 4,840.0 | 2000 | 2.4200 | 11.0 |
| total: total | 4,840.0 | 2000 | 2.4200 | 11.0 |

---

## Single-stream (batch = 1)

ITL columns are tokens/sec: **1% low** = slowest tokens (stutter), **median**, **99% high** = fastest. This server delivers one token per update, so the update gap *is* the inter-token latency. TTFT in ms; decode (med) = median per-run tok/s; **decode (wght)** = token-weighted decode, Σ(tokens−1)/Σ(decode wall) over runs with a decode wall and >1 token (same definition as per-run decode).

| category | passes | TTFT p50 | TTFT p95 | TTFT p99 | TPOT p50 (ms) | TPOT p95 (ms) | ms/window (client) | passes/s (client) | ITL 1% low | ITL median | ITL 99% high | decode t/s (med) | decode t/s (wght) | err % | ±IQR | CV |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| prose | 3 | 40.0 | 40.0† | 40.0† | 11.8 | 11.8 | 5.0 | 199.5 | 200.0 | 200.0 | 200.0 | 85.0 | 199.5 | 0.0 | 0.0 | 0.0% |

**Combined (weighted prose:1.0)** — decode t/s (weighted) ≈ **199.5**, ITL 1%-low ≈ **200.0 t/s**, TTFT p50 ≈ **40 ms**
*TPOT is derived per run as 1000/decode_tps. **ms/window (client)** = Σ decode wall / Σ (deliveries−1) and **passes/s (client)** = 1000/ms-per-window over stream deliveries — a client `client_http_stream` measure, **not** the engine verify window; engine ms/window and server GPU/power are not delivered by this client.*

*Stopped at `max_tokens`: **3/3** runs (100%). On a thinking model a truncated run measures the thinking phase, not a complete answer.*

## Concurrency sweep

| level | ok/req | err % | end-to-end t/s | decode t/s (wght) | scaling eff. (vs C1) | per-req retention (vs C1) | cache hit (med) | TTFT p50 | TTFT p95 | TTFT p99 | TPOT p50 (ms) | TPOT p95 (ms) | per-req decode t/s (med) |
|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| 1 | 3/3 | 0.0 | 85.0 | 68.0 | 1.0 | 1.0 | — | 20.0 | 20.0† | 20.0† | 14.7 | 14.7 | 68.0 |
| 2 | 3/3 | 0.0 | 151.8 | 121.4 | 1.8 | 1.8 | — | 20.0 | 20.0† | 20.0† | 8.2 | 8.2 | 121.4 |
| 4 | 3/3 | 0.0 | 250.0 | 200.0 | 2.9 | 2.9 | — | 20.0 | 20.0† | 20.0† | 5.0 | 5.0 | 200.0 |
| 8 | 3/3 | 0.0 | 369.6 | 295.7 | 4.3 | 4.3 | — | 20.0 | 20.0† | 20.0† | 3.4 | 3.4 | 295.7 |
*decode t/s (wght)* = token-weighted decode, Σ(tokens−1)/Σ(decode wall) over eligible runs (same definition as single-stream decode (wght)); *end-to-end t/s* divides all completed tokens by the level's wall time. *scaling eff.* = aggregate_tps / aggregate_tps(C1), *per-req retention* = decode_med / decode_med(C1) (both vs C1; client ms/window is not stored per concurrency request, so it stays missing here). TPOT is derived as 1000/decode_tps per request.

## Prompt processing (prefill) sweep

Prefill throughput = prompt tokens ÷ TTFT, at increasing input depth (tiny decode). PP t/s columns: 1% low / median / 99% high. `prefix-cache hit` is the share of prompt tokens the server served from its prefix cache — a high share means the row times cache lookups, not prompt processing.

| target depth | prompt tokens (med) | TTFT p50 (ms) | TTFT p95 (ms) | PP t/s 1% low | PP t/s median | PP t/s p95 | PP t/s 99% high | prefix-cache hit (med) |
|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| 16000 | 16000 | 3809.5 | 3809.5† | 4200.0† | 4200.0 | 4200.0† | 4200.0† | 0% |

---
*† this percentile rests on fewer samples than `n · tail ≥ 5` requires — a p99 needs 500 observations, and 20 passes give 20. Read it as "roughly the worst observed", not as a percentile. The full list is under `sample_gate` in `results.json`.*

*Generated by BetterBench. See METHODOLOGY.md §sample-size.*

---

## 1. Setup / machine block

| Field | Value |
|---|---|
| Date/window (UTC/local) | 2026-12-31T13:00:00Z |
| Host (client local) | hp · Linux-7.4.0-6-cachyos-bmq-lto-x86_64-with-glibc2.44 |
| Kernel (client local) | 7.4.0-6-cachyos-bmq-lto · #1 SMP PREEMPT_DYNAMIC Sat, 26 Dec 2026 12:30:32 +0000 |
| Scheduler (client hint) | BMQ · uname:BMQ, uname:PREEMPT_DYNAMIC, cmdline:bmq |
| CPU | Intel(R) Core(TM) Ultra 9 285HX · 24 logical / 24 physical |
| RAM | 93.7 GiB · MTs/modules: not supplied (dmidecode unavailable/needs root) |
| Local GPU / PCIe | NVIDIA RTX PRO 4000 Blackwell Generation Laptop GPU (00000000:02:00.0, link 1/16, not supplied) |
| VFIO (client local) | driver=False · devices=0 |
| Tools | BetterBench `not supplied` @ `b8f8682` · basalt-bench `v0.12.0 (a6767556a3da)` |
| Server: host | p16-ubuntu2604 |
| Server: guest VM / kernel | kvm / 7.0.0-48-generic |
| Server: GPU0 / GPU1 | NVIDIA RTX PRO 6000 Blackwell Workstation Edition / NVIDIA RTX 3500 Ada Generation Laptop GPU |
| Server: driver/CUDA | driver 620.70.06; cuda 13.5 (source=nvidia-smi) |
| Server: power limit | GPU0=450 W; GPU1=[N/A] (source=nvidia-smi) |
| Server: VFIO | not supplied |
| Server: eGPU link (TB vs PCIe) | not supplied |
| Server: pool parameters | not supplied |
| Server: binary / pack SHA-256 | d087ee01b82e7401c2395cd1df32add66d5318daa4a641138d519d1e9958a4af / e8b3afdd3494e4b6230fe15e627bda6fdac972787de7110701f55f3fce307052 |

*Server-adapter fields not supplied: vfio, egpu_link, pool_params, slots_per_gpu, cuda_graphs, gpu_mode, row_cache, ssd_read_gbps, tier_hits (placeholder: `not supplied`).*

## 2. System state per cell/phase (client, mean during measurement)

| Cell/phase | RAM free (GiB) | Swap / zram compr. (GiB) | ARC (GiB) | Load 1m | CPU % | IO read MB/s | IO write MB/s | PCIe/TB |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| run | not supplied | not supplied | not supplied | not supplied | not supplied | not supplied | not supplied | not supplied |

*System sampler: not supplied.*

## 3. Structure per cell (cold separate, warm = headline)

- **cold** (load + first prefill only): engine load not supplied · first prefill: not supplied — separate cold row, excluded from warm comparison.
- **warm** (headline): preconditions: single_stream 2/2 warmup OK, prefill ?/2 warmup OK · warm verification: **client_preconditions_only** (source: not supplied, ARC: not supplied).
  - ARC/pagecache warmth on the server cannot be verified from an HTTP client; requires a server-adapter field.

## 4. Core table (warm headline) — BetterBench

| Cell (FS · IO · RC) | Modus | Kat. | Prefill tok/s | Decode agg tok/s | ms/window | passes/s | TTFT p95 ms | TPOT p95 ms | Expert-VRAM-Hit % | PLE-RC Hit % / Füll % |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| unique_nonce=True · prefill_cacheable=not supplied | TP1 solo | prose | not supplied | 199.5 | 5.01 | 199.5 | 40.0 | 11.76 | not supplied | not supplied / not supplied |
| unique_nonce=True · prefill_cacheable=not supplied | warm | prefill ~16000 | 4200.0 | — | not supplied | not supplied | 3809.5 | not supplied | not supplied | not supplied / not supplied |
| unique_nonce=True · prefill_cacheable=not supplied | C1 (scale 1.00x, retain 1.00) | decode | — | 68.0 | not supplied | not supplied | 20.0 | 14.71 | not supplied | not supplied / not supplied |
| unique_nonce=True · prefill_cacheable=not supplied | C2 (scale 1.79x, retain 1.79) | decode | — | 121.4 | not supplied | not supplied | 20.0 | 8.24 | not supplied | not supplied / not supplied |
| unique_nonce=True · prefill_cacheable=not supplied | C4 (scale 2.94x, retain 2.94) | decode | — | 200.0 | not supplied | not supplied | 20.0 | 5.00 | not supplied | not supplied / not supplied |
| unique_nonce=True · prefill_cacheable=not supplied | C8 (scale 4.35x, retain 4.35) | decode | — | 295.7 | not supplied | not supplied | 20.0 | 3.38 | not supplied | not supplied / not supplied |

*Mode: warm. `not supplied` marks fields an HTTP client cannot observe or fields owned by merged Stufe A (p95/TPOT/ms/window/passes/s); they are read here when present and never estimated.*
*Definitions: Expert-VRAM-Hit = share of expert lookups served from VRAM in the window; PLE-RC Hit/Füll = row-cache hit share and occupancy of capacity; only explicit server/adapter values are accepted (never derived from HTTP timings).*

## 5. Engine / system details per cell

- Config: greedy=True · warmup=2 · passes=3 · prefill_warmup=2 · depths=not supplied
- Corpus hash: `aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa` · revision: `b8f8682` · endpoint: `http://127.0.0.1:18099/v1`
- Engine fields definitions: expert_vram_hit_pct: share of expert lookups served from VRAM in the measurement window; requires server-reported counter/per-request value (engine log or timings adapter), not derivable from client HTTP timing; ple_rc_hit_pct: share of PLE row-cache lookups served from the cache; requires server-side counter/per-request value; ple_rc_fill_pct: PLE row-cache occupancy as percentage of capacity; requires server-side gauge/counter
- Engine fields `not supplied`: expert_vram_hit_pct, ple_rc_hit_pct, ple_rc_fill_pct
- System sampler: not supplied / disabled
- Parity output-hash / drift-control: not supplied (not readable by HTTP client; server adapter field)
- ABBA run order across tools: see parallel protocol in the hardening concept; merged Stufe A provides ABBA CLI mode (no ABBA block in this results file: not supplied)
- Raw paths: results JSON + HTML beside it; cold first-prefill rows: not supplied

## 6. Honesty box

- Not proven / missing:
  - Machine block is **client_local**; server-side setup fields `not supplied`: cuda_graphs, egpu_link, gpu_mode, pool_params, row_cache, slots_per_gpu, ssd_read_gbps, tier_hits, vfio.
  - Warm verification: **client_preconditions_only** (source: not supplied); server ARC/pagecache warmth is not observable over HTTP.
  - cold_contaminated: no contamination detected by client-observable checks.
  - Engine fields `not supplied`: expert_vram_hit_pct, ple_rc_hit_pct, ple_rc_fill_pct (client cannot derive Expert-VRAM-Hit or PLE-RC values).
  - PCIe tx/rx: not supplied (nvidia-smi query-gpu has no throughput counter).
  - Stufe A fields (p95, TPOT, ms/window, passes/s, ABBA) are merged and rendered here when present; missing values stay `not supplied`.
- Confounders:
  - unique_nonce=True · prefill_cacheable=not supplied · concurrency_multiturn=not supplied
  - eGPU Thunderbolt vs PCIe and pool parameters are server-adapter fields; without them cross-cell comparison is confounded.
- Raw data: `/srv/community-repos/BetterBench-wt-bba/docs/evidence/b4-20261231/fixture-data/A1/report.json` · corpus hash `aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa` · revision `b8f8682`

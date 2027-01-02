# #67 Read-only-Diag-Plan + Vorher/Nachher-Matrix (Ada GPU1)

Zielchip (gemessen, read-only): vm `p16-ubuntu2604` GPU1, `10de:27bb`
(AD104GLM, RTX 3500 Ada Laptop, 12282 MiB, PCI `0000:09:00.0`),
Driver 620.70.06 (NVIDIA Open Kernel Module), SM max 3105 MHz.
Zielbild laut Owner: 5120/7680 Shader aktiv → 2560 (33 %) deaktiviert,
theoretisch bis +50 %.

> **Korrektur**: Frühere Lane-3-Annahme „Shader-Unlock = NO-GO / physikalisch
> fusioniert" war **falsch**. Siehe
> `luni-lab-agent-memory/bundles/memory/beob-20270102-shader-unlock-korrektur-ada.md`.

## 1. Read-only Diag (jetzt ohne GPU-Fenster, keine Register-Schreibzugriffe)
Tool: `physicsdolphin/nv-uefi-unlocker`, `tools/diag-unlock.py`
(Quelle: https://github.com/physicsdolphin/nv-uefi-unlocker).
- Unelevated Inventory: `python3 diag-unlock.py --inventory`
- Gezielter BDF-Scan: `sudo python3 diag-unlock.py --bdf 0000:09:00.0`
  (nur Lesen: TPC-Status `ON/RECONF/OFF/DEF`, GPC-Masken, aktive TPCs/SMs)
- BAR1/ReBAR read-only: `sudo python3 diag-unlock.py --bar1-scan`
  plus `lspci -vv -s 0000:09:00.0 | grep -i 'BAR1\|Memory size'`
  (ReBAR-Fail-Beispiel bei RTX 4080: BAR1 256 MiB → für Unlock vorher klären)
- **Verboten in Phase 1**: `--reapply`, `--force-diag` mit Schreibwirkung,
  vBIOS-Flash, Treiber-Neuladen.
- Evidence: JSON/TXT + `#72`-Snapshot → `docs/evidence/lane3-20270102/`.
- Zusatz-Check (read-only): `lspci -n` bestätigt `10de:27bb`; Vergleich mit
  `JustAResearcher/gpu-unlock-ada` Support-Tabelle
  (https://github.com/JustAResearcher/gpu-unlock-ada): gelistet sind
  `2685/2689/2702/2704/2757/2782/2783/2786/2803/2805` (AD102/103/104/106),
  **nicht `27bb` (AD104GLM)**. → Support/Diag vorab prüfen; falls nicht
  akzeptiert, ehrlich als Blocker/Issue dokumentieren, nicht als „unmöglich".

## 2. Unlock-Varianten (nur im separaten abgestimmten Fenster)
| Variante | Mechanismus | Voraussetzung / Risiko |
|---|---|---|
| `nv-uefi-unlocker` | UEFI-Pre-Driver-Loader (SEC2 scrubber → FWSEC/WPR2 → signed Booter → falcgen PLM), temporär je Kaltstart; GPC/TPC + SS + ReBAR | Secure Boot aus oder self-signed Cert; ReBAR/BAR1 prüfen; verifiziert an RTX 20/30/40 + GTX 16, Ada-Beispiele 4050 Laptop +20 %, 4080 +5.3 % |
| `gpu-unlock-ada` | Linux-Kernelmodul, SM speed-select override vor Treiberstart; ~2× FP16/BF16-Tensor (FP32-Akku), 4090 165.6→331.6 TF/s | `27bb` nicht gelistet; VFIO-Gast-Test nötig, ggf. Issue/experimentelles Target |
| Undervolting | `simple-nvidia-undervolt` / `NV-UV` (Windows, Ada; Mobile ungetestet), Linux ggf. NVML | Mobiles Power-Limit `[N/A]`; kleine Schritte + Stabilitätstest; kein Boot-Survive |

## 3. Fenster + Trap-Restore (Owner-Freigabe erforderlich)
1. VM-Snapshot/Backup vor Eingriff, Fenster 3–5 min, isolierter Port.
2. Kein Prod-Engine-Stop `:8080`/`:8081`/`:8088` ohne Absprache; falls
   Treiber-Neuladen nötig: nur nach Owner-Zustimmung mit Preserve-/Restore-Skript.
3. Trap-Restore: ursprüngliche Register/Modul-Konfiguration + Engine-Startzustand
   wiederherstellen; `#72`-Snapshot vor/nach.

## 4. Korrektheitsgate nach Unlock (vor jedem Performance-Vergleich)
- `cuBLAS`/`cuBLASLt` FP16 + BF16 GEMM (mehrere Größen, FP32-Akkumulation)
  gegen Referenz auf CPU/FP32: keine NaN/Inf, Relative Error im erwarteten
  Präzisionsband, Abweichung nicht größer als Baseline.
- PyTorch: `torch.matmul`/`F.linear` FP16/BF16 + kleines MoE-ähnliches
  GEMM-Bundle, deterministischer Seed, Bit-/Toleranz-Vergleich vor/nach.
- 5-min-Stability-Loop ohne Rechenfehler oder XID/Treiber-Reset; `nvidia-smi -q`
  ECC/Throttle/Reset-Counter vor/nach.
- **Fail-closed**: bei Abweichung → Restore + Abbruch, kein Performance-Claim.

## 5. Vorher/Nachher-Matrix
| Achse | Vorher (Baseline) | Nachher |
|---|---|---|
| Shader/TPC | `diag-unlock.py` ON/OFF/DEF/RECONF, aktive SMs | identisch erneut |
| ≥2 anerkannte GPU-Benchmarks | Unigine Superposition (Linux); 3DMark Demo/PassMark falls verfügbar, sonst Compute-Bench als Paar | identische Version/Settings/Replikate |
| LLM-Matrix #66 | c1..c8, `--max-running 8`, `raw/conv/structured/prose`, 1k/4k/8k, tok/s, TTFT/Prefill, Fehlerrate, Util; resident experts 1.55sqt/STQ | identisch |
| Growing-KV #71 | Agent-Mix, Session bis 200k + Compact 16384 (`trajectory-general.json`, CX≥4/8) | identisch |
| HW-Metadaten #72 | `hw_metadata.py` vor/nach (GPU, VRAM, Power-Limit/Verbrauch, Util avg/max, Takt/Throttle/Temp, CPU/RAM, Treiber/CUDA, Binary/Checkpoint-SHA, max-running, kv-pool) | identisch |

Baseline für Ada: BetterBench/Ada-Tuning-Fenster
`/srv/llm-models/ada-gpu1-tuning-20270102/` bzw.
`/srv/llm-models/ada-baseline-20270102/` + BetterBench `docs/evidence` —
Messreihen übernehmen statt doppelt zu messen.

## 6. Status
Phase 1 (Diag) ist vorbereitet, **noch nicht ausgeführt** (Tool-Clone + Scan
folgen ohne GPU-Eingriff, sobald kein anderer Schreibzugriff auf vm läuft).
#67 bleibt formal `pending`, bis Lane `gpu-ada` nach #66 frei ist.

# GPU-Fenster-Requests Lane 3 (#66/#67) — 2027-01-02

Alle Fenster sind **Anfragen an Owner/Engine-Tuner**, nicht eigenmächtig freigegeben.
Gemeinsame Bedingungen: 3–5 min, isolierter Port, **kein Prod-Stop/Restart wenn möglich**,
`trap restore_state` auf EXIT/INT/TERM, `#72`-HW-Snapshot vor/nach, Rohdaten + Commit
in `docs/evidence/lane3-20270102`, kein Passwort/Secret in Dateien.

## R1 — Hy4.1-6000 (vm `p16-ubuntu2604` GPU0, `:8080`, `--max-running 3`)
- Zweck: #66 Peer-/Decode-Messung (c1..c8, raw/conv/structured/prose, 1k/4k/8k).
- Reihenfolge: **er #70 (Hy4.1 solo 6000 Tuning, owner-/engine-tuner-seitig)**, danach Fenster.
- Bevorzugt: Messung auf dem laufenden `:8080` ohne Restart (nur kurze Last); falls
  `--max-running 8` nötig ist, separat abgestimmtes isoliertes Fenster mit Restore.
- Risiko: 89–90 GiB / 97.9 GiB belegt; `MemAvailable` auf vm beobachten.

## R2 — HP-4000 (`hp` :8088, `qwen4-4000`, 15534/16303 MiB)
- Zweck: #66 HP-Arm Qwen4-35B-NVFP4 c1..c8 + Kategorien + Stages.
- Bevorzugt: 3–5 min auf laufendem `:8088` ohne Restart (Prod-Anfragen minimal
  stören); kein Neustart/Rebuild ohne Owner-Freigabe; Trap-Restore.

## R3 — Ada (vm GPU1 `10de:27bb`, `:18081` / Tunnel `18092`)
- **Aktuell NICHT anfragen**: owner-freigegebenes Fenster gehört BetterBench/Ada-Tuning
  (`ada-v4-bin`, `Qwen4-35B-A3B-STQ-2.000bpw-6GB-8GB-v4.basalt`,
  `--kv nvfp4 --kv-pool on --max-running 8`, Start 05:28Z,
  `/srv/llm-models/ada-baseline-20270102/`).
- Nach Ende: BetterBench-c1..c8-Reihe als #66-Ada-Arm übernehmen, nur Fehlendes
  ergänzen (Kategorien, 200k+Compact #71, #72-Metadaten) — kein Doppel-Messen.
- #67 (Shader-Unlock) braucht ein **separates** abgestimmtes Fenster mit VM-Snapshot/
  Backup + Trap-Restore (s. `task67-readonly-diag-plan.md`).

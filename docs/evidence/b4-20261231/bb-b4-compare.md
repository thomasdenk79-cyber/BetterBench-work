# BetterBench Vergleichsbericht

Erzeugt aus gespeicherten Rohdaten (JSON + Geschwister-Provenienz + Roh-CSV). Das HTML nutzt dasselbe Modell; fehlende Werte bleiben `not supplied`.

**Datenstatus:** synthetisch / kein Hardwarelauf

## Überblick: was wurde gemessen

**Urteil / Kurzfassung:** schnellste Variante nach Prefill: B1 (5,200.0 tok/s Headline) · sparsamste Variante: A1 (2.4200 J/tok) — Einschränkung: Datenstatus: synthetisch / kein Hardwarelauf (A1, A2, B1, B2)

**Modell:** A1 · **GPU:** NVIDIA RTX PRO 6000 Blackwell Workstation Edition · NVIDIA RTX 3500 Ada Generation Laptop GPU · **Engine/Patch:** binary_path=/srv/llm-tools/basalt-qwen4-ada/bin/basalt · binary_version=v0.12.0 (a6767556a3da) · build_commit=a6767556a3da886d63cc9bfe3f8f0f07e57dd751; PR-5134 kernel scheduling; PR-5328 parser · **Methode:** client_http_stream (HTTP-Stream, inkl. Netz/Parse) · Tokenisierung: server_usage · Prefix-Cache kalt (Nonce je Lauf)

**Fazit:** Pareto-Gewinner (schnellste Front): B1 (5,200.0 tok/s, 2.6220 J/tok) · ABBA-Drift: A1→A2: Prefill -2.4%, Decode +0.0%, Energie/Tok +0.0% · B1→B2: Prefill -1.9%, Decode +0.0%, Energie/Tok +0.0%

### C1..CX gesamt (Aggregat tok/s)

| Variante | C1 | C2 | C4 | C8 |
|---|---:|---:|---:|---:|
| A1 | 85.0 | 151.8 | 250.0 | 369.6 |
| A2 | 83.0 | 148.2 | 244.1 | 360.9 |
| B1 | 110.0 | 196.4 | 323.5 | 478.3 |
| B2 | 108.0 | 192.9 | 317.6 | 469.6 |


**Wichtigste Einschränkungen / Urteil:**

- Datenstatus: synthetisch / kein Hardwarelauf (A1, A2, B1, B2)
- SSD-Leserate nicht geliefert (not supplied)

## Was wurde gemessen (Varianten-Tabelle)

| Variante | Arm | Modell | GPU | Checkpoint | Engine / SHA | Patch | Methode | Prefill tok/s (Headline) | Decode tok/s | Energie/Token (J/tok) |
|---|---|---|---|---|---|---|---|---:|---:|---:|
| A1 | A | A1 | NVIDIA RTX PRO 6000 Blackwell Workstation Edition | /srv/pack-ext4/qwen4-test/model.basalt | v0.12.0 (a6767556a3da) / d087ee01b82e7401c2395cd1df32add66d5318daa4a641138d519d1e9958a4af | PR-5134 kernel scheduling; PR-5328 parser | prefill median @ 16000 / single-stream token-weighted decode | 4,200.0 | 199.5 | 2.4200 |
| A2 | A | A2 | NVIDIA RTX PRO 6000 Blackwell Workstation Edition | /srv/pack-ext4/qwen4-test/model.basalt | v0.12.0 (a6767556a3da) / d087ee01b82e7401c2395cd1df32add66d5318daa4a641138d519d1e9958a4af | PR-5134 kernel scheduling; PR-5328 parser | prefill median @ 16000 / single-stream token-weighted decode | 4,100.0 | 199.5 | 2.4200 |
| B1 | B | B1 | NVIDIA RTX PRO 6000 Blackwell Workstation Edition | /srv/pack-ext4/qwen4-test/model.basalt | v0.12.0 (a6767556a3da) / d087ee01b82e7401c2395cd1df32add66d5318daa4a641138d519d1e9958a4af | PR-5134 kernel scheduling; PR-5328 parser | prefill median @ 16000 / single-stream token-weighted decode | 5,200.0 | 199.5 | 2.6220 |
| B2 | B | B2 | NVIDIA RTX PRO 6000 Blackwell Workstation Edition | /srv/pack-ext4/qwen4-test/model.basalt | v0.12.0 (a6767556a3da) / d087ee01b82e7401c2395cd1df32add66d5318daa4a641138d519d1e9958a4af | PR-5134 kernel scheduling; PR-5328 parser | prefill median @ 16000 / single-stream token-weighted decode | 5,100.0 | 199.5 | 2.6220 |

*Hinweis: Tabellenkopf scrollt vertikal mit (Sticky-thead im horizontalen Scrollcontainer nicht unterstützt); erste Spalte bleibt beim horizontalen Scrollen fixiert.*

## ABBA / Varianten-Diff (B − A)

| Baseline | Kandidat | Metrik | n A/B | Mittel A | Mittel B | Δ abs | Δ % | Richtung |
|---|---|---|---:|---:|---:|---:|---:|---|
| A | B | Prefill tok/s (headline) | 2/2 | 4,150.00 | 5,150.00 | 1,000.000 | +24.10% | höher besser |
| A | B | Decode tok/s | 2/2 | 199.50 | 199.50 | 0.000 | +0.00% | höher besser |
| A | B | Energy/Token @ stage (J/tok) | 2/2 | 2.42 | 2.62 | 0.202 | +8.35% | niedriger besser |

### Drift innerhalb Arm (späterer − früherer Lauf: A2 − A1 / B2 − B1)

| Früher | Später | Metrik | Mittel früher | Mittel später | Δ abs | Δ % |
|---|---|---|---:|---:|---:|---:|
| A1 | A2 | Prefill tok/s (Headline) | 4,200.00 | 4,100.00 | -100.000 | -2.38% |
| A1 | A2 | Decode tok/s | 199.50 | 199.50 | 0.000 | +0.00% |
| A1 | A2 | Energie/Token (J/tok) | 2.42 | 2.42 | 0.000 | +0.00% |
| B1 | B2 | Prefill tok/s (Headline) | 5,200.00 | 5,100.00 | -100.000 | -1.92% |
| B1 | B2 | Decode tok/s | 199.50 | 199.50 | 0.000 | +0.00% |
| B1 | B2 | Energie/Token (J/tok) | 2.62 | 2.62 | 0.000 | +0.00% |

## Pareto-Front (prefill tok/s × energy/token (J/tok))

| Variante | prefill tok/s | energy/token (J/tok) | Auf Front | Dominiert von |
|---|---:|---:|---|---|
| A1 | 4,200.0 | 2.4200 | ja | — |
| A2 | 4,100.0 | 2.4200 | nein | A1 |
| B1 | 5,200.0 | 2.6220 | ja | — |
| B2 | 5,100.0 | 2.6220 | nein | B1 |

*Pareto-Caveat: RAM/VRAM sind nicht Teil der Pareto-Achsen; es gibt keine durchgehend vergleichbare VRAM-/RAM-Auslastung je Variante in den Rohdaten (ehrlich keine zweite Achse/Filter). Gezeigt wird nur prefill tok/s × energy/token (J/tok).*

## Wattkurven je GPU (statische Entsprechung zur Animation)

| Variante | GPU | Proben | Letzte W | Peak W | Mittel W |
|---|---|---:|---:|---:|---:|
| A1 | GPU-0b9d76fe-7b25-d7af-6165-babbeb1ef35b | 12 | 80.0 | 80.0 | 71.7 |
| A1 | GPU-780d3589-9811-40ec-db66-93a9146697f3 | 12 | 400.0 | 400.0 | 362.5 |
| A2 | GPU-0b9d76fe-7b25-d7af-6165-babbeb1ef35b | 12 | 80.0 | 80.0 | 71.7 |
| A2 | GPU-780d3589-9811-40ec-db66-93a9146697f3 | 12 | 400.0 | 400.0 | 362.5 |
| B1 | GPU-0b9d76fe-7b25-d7af-6165-babbeb1ef35b | 12 | 80.0 | 80.0 | 71.7 |
| B1 | GPU-780d3589-9811-40ec-db66-93a9146697f3 | 12 | 440.0 | 440.0 | 398.8 |
| B2 | GPU-0b9d76fe-7b25-d7af-6165-babbeb1ef35b | 12 | 80.0 | 80.0 | 71.7 |
| B2 | GPU-780d3589-9811-40ec-db66-93a9146697f3 | 12 | 440.0 | 440.0 | 398.8 |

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
| A2 | GPU-0b9d76fe-7b25-d7af-6165-babbeb1ef35b | 0.0 | 40.0 |
| A2 | GPU-0b9d76fe-7b25-d7af-6165-babbeb1ef35b | 1.0 | 50.0 |
| A2 | GPU-0b9d76fe-7b25-d7af-6165-babbeb1ef35b | 2.0 | 60.0 |
| A2 | GPU-0b9d76fe-7b25-d7af-6165-babbeb1ef35b | 3.0 | 70.0 |
| A2 | GPU-0b9d76fe-7b25-d7af-6165-babbeb1ef35b | 4.0 | 80.0 |
| A2 | GPU-0b9d76fe-7b25-d7af-6165-babbeb1ef35b | 5.0 | 80.0 |
| A2 | GPU-0b9d76fe-7b25-d7af-6165-babbeb1ef35b | 6.0 | 80.0 |
| A2 | GPU-0b9d76fe-7b25-d7af-6165-babbeb1ef35b | 7.0 | 80.0 |
| A2 | GPU-0b9d76fe-7b25-d7af-6165-babbeb1ef35b | 8.0 | 80.0 |
| A2 | GPU-0b9d76fe-7b25-d7af-6165-babbeb1ef35b | 9.0 | 80.0 |
| A2 | GPU-0b9d76fe-7b25-d7af-6165-babbeb1ef35b | 10.0 | 80.0 |
| A2 | GPU-0b9d76fe-7b25-d7af-6165-babbeb1ef35b | 11.0 | 80.0 |
| A2 | GPU-780d3589-9811-40ec-db66-93a9146697f3 | 0.0 | 220.0 |
| A2 | GPU-780d3589-9811-40ec-db66-93a9146697f3 | 1.0 | 265.0 |
| A2 | GPU-780d3589-9811-40ec-db66-93a9146697f3 | 2.0 | 310.0 |
| A2 | GPU-780d3589-9811-40ec-db66-93a9146697f3 | 3.0 | 355.0 |
| A2 | GPU-780d3589-9811-40ec-db66-93a9146697f3 | 4.0 | 400.0 |
| A2 | GPU-780d3589-9811-40ec-db66-93a9146697f3 | 5.0 | 400.0 |
| A2 | GPU-780d3589-9811-40ec-db66-93a9146697f3 | 6.0 | 400.0 |
| A2 | GPU-780d3589-9811-40ec-db66-93a9146697f3 | 7.0 | 400.0 |
| A2 | GPU-780d3589-9811-40ec-db66-93a9146697f3 | 8.0 | 400.0 |
| A2 | GPU-780d3589-9811-40ec-db66-93a9146697f3 | 9.0 | 400.0 |
| A2 | GPU-780d3589-9811-40ec-db66-93a9146697f3 | 10.0 | 400.0 |
| A2 | GPU-780d3589-9811-40ec-db66-93a9146697f3 | 11.0 | 400.0 |
| B1 | GPU-0b9d76fe-7b25-d7af-6165-babbeb1ef35b | 0.0 | 40.0 |
| B1 | GPU-0b9d76fe-7b25-d7af-6165-babbeb1ef35b | 1.0 | 50.0 |
| B1 | GPU-0b9d76fe-7b25-d7af-6165-babbeb1ef35b | 2.0 | 60.0 |
| B1 | GPU-0b9d76fe-7b25-d7af-6165-babbeb1ef35b | 3.0 | 70.0 |
| B1 | GPU-0b9d76fe-7b25-d7af-6165-babbeb1ef35b | 4.0 | 80.0 |
| B1 | GPU-0b9d76fe-7b25-d7af-6165-babbeb1ef35b | 5.0 | 80.0 |
| B1 | GPU-0b9d76fe-7b25-d7af-6165-babbeb1ef35b | 6.0 | 80.0 |
| B1 | GPU-0b9d76fe-7b25-d7af-6165-babbeb1ef35b | 7.0 | 80.0 |
| B1 | GPU-0b9d76fe-7b25-d7af-6165-babbeb1ef35b | 8.0 | 80.0 |
| B1 | GPU-0b9d76fe-7b25-d7af-6165-babbeb1ef35b | 9.0 | 80.0 |
| B1 | GPU-0b9d76fe-7b25-d7af-6165-babbeb1ef35b | 10.0 | 80.0 |
| B1 | GPU-0b9d76fe-7b25-d7af-6165-babbeb1ef35b | 11.0 | 80.0 |
| B1 | GPU-780d3589-9811-40ec-db66-93a9146697f3 | 0.0 | 242.0 |
| B1 | GPU-780d3589-9811-40ec-db66-93a9146697f3 | 1.0 | 291.5 |
| B1 | GPU-780d3589-9811-40ec-db66-93a9146697f3 | 2.0 | 341.0 |
| B1 | GPU-780d3589-9811-40ec-db66-93a9146697f3 | 3.0 | 390.5 |
| B1 | GPU-780d3589-9811-40ec-db66-93a9146697f3 | 4.0 | 440.0 |
| B1 | GPU-780d3589-9811-40ec-db66-93a9146697f3 | 5.0 | 440.0 |
| B1 | GPU-780d3589-9811-40ec-db66-93a9146697f3 | 6.0 | 440.0 |
| B1 | GPU-780d3589-9811-40ec-db66-93a9146697f3 | 7.0 | 440.0 |
| B1 | GPU-780d3589-9811-40ec-db66-93a9146697f3 | 8.0 | 440.0 |
| B1 | GPU-780d3589-9811-40ec-db66-93a9146697f3 | 9.0 | 440.0 |
| B1 | GPU-780d3589-9811-40ec-db66-93a9146697f3 | 10.0 | 440.0 |
| B1 | GPU-780d3589-9811-40ec-db66-93a9146697f3 | 11.0 | 440.0 |
| B2 | GPU-0b9d76fe-7b25-d7af-6165-babbeb1ef35b | 0.0 | 40.0 |
| B2 | GPU-0b9d76fe-7b25-d7af-6165-babbeb1ef35b | 1.0 | 50.0 |
| B2 | GPU-0b9d76fe-7b25-d7af-6165-babbeb1ef35b | 2.0 | 60.0 |
| B2 | GPU-0b9d76fe-7b25-d7af-6165-babbeb1ef35b | 3.0 | 70.0 |
| B2 | GPU-0b9d76fe-7b25-d7af-6165-babbeb1ef35b | 4.0 | 80.0 |
| B2 | GPU-0b9d76fe-7b25-d7af-6165-babbeb1ef35b | 5.0 | 80.0 |
| B2 | GPU-0b9d76fe-7b25-d7af-6165-babbeb1ef35b | 6.0 | 80.0 |
| B2 | GPU-0b9d76fe-7b25-d7af-6165-babbeb1ef35b | 7.0 | 80.0 |
| B2 | GPU-0b9d76fe-7b25-d7af-6165-babbeb1ef35b | 8.0 | 80.0 |
| B2 | GPU-0b9d76fe-7b25-d7af-6165-babbeb1ef35b | 9.0 | 80.0 |
| B2 | GPU-0b9d76fe-7b25-d7af-6165-babbeb1ef35b | 10.0 | 80.0 |
| B2 | GPU-0b9d76fe-7b25-d7af-6165-babbeb1ef35b | 11.0 | 80.0 |
| B2 | GPU-780d3589-9811-40ec-db66-93a9146697f3 | 0.0 | 242.0 |
| B2 | GPU-780d3589-9811-40ec-db66-93a9146697f3 | 1.0 | 291.5 |
| B2 | GPU-780d3589-9811-40ec-db66-93a9146697f3 | 2.0 | 341.0 |
| B2 | GPU-780d3589-9811-40ec-db66-93a9146697f3 | 3.0 | 390.5 |
| B2 | GPU-780d3589-9811-40ec-db66-93a9146697f3 | 4.0 | 440.0 |
| B2 | GPU-780d3589-9811-40ec-db66-93a9146697f3 | 5.0 | 440.0 |
| B2 | GPU-780d3589-9811-40ec-db66-93a9146697f3 | 6.0 | 440.0 |
| B2 | GPU-780d3589-9811-40ec-db66-93a9146697f3 | 7.0 | 440.0 |
| B2 | GPU-780d3589-9811-40ec-db66-93a9146697f3 | 8.0 | 440.0 |
| B2 | GPU-780d3589-9811-40ec-db66-93a9146697f3 | 9.0 | 440.0 |
| B2 | GPU-780d3589-9811-40ec-db66-93a9146697f3 | 10.0 | 440.0 |
| B2 | GPU-780d3589-9811-40ec-db66-93a9146697f3 | 11.0 | 440.0 |

## Energie/Token je Stufe (J/tok)

| Variante | stage |
|---|---:|
| A1 | 2.4200 |
| A2 | 2.4200 |
| B1 | 2.6220 |
| B2 | 2.6220 |

## Pflichtfelder und Rohdaten je Variante

### Variante A1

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

### Variante A2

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

### Variante B1

### Pflichtfelder je Lauf

*Quelle: provenance.json.server. Fehlende Metadaten bleiben `not supplied`.*

| Feld | Wert |
|---|---|
| GPU-Modell | NVIDIA RTX PRO 6000 Blackwell Workstation Edition · NVIDIA RTX 3500 Ada Generation Laptop GPU |
| GPU-Wattlimit | GPU0 450 W · GPU1 not supplied |
| GPU-VRAM belegt / gesamt | GPU0 21,234 / 97,887 MiB (21.7%) · GPU1 38 / 12,282 MiB (0.3%) |
| GPU-Wattverbrauch (letzte Probe / Peak) | GPU-0b9d76fe-7b25-d7af-6165-babbeb1ef35b: last 80.0 W · peak 80.0 W; GPU-780d3589-9811-40ec-db66-93a9146697f3: last 440.0 W · peak 440.0 W |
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

### Variante B2

### Pflichtfelder je Lauf

*Quelle: provenance.json.server. Fehlende Metadaten bleiben `not supplied`.*

| Feld | Wert |
|---|---|
| GPU-Modell | NVIDIA RTX PRO 6000 Blackwell Workstation Edition · NVIDIA RTX 3500 Ada Generation Laptop GPU |
| GPU-Wattlimit | GPU0 450 W · GPU1 not supplied |
| GPU-VRAM belegt / gesamt | GPU0 21,234 / 97,887 MiB (21.7%) · GPU1 38 / 12,282 MiB (0.3%) |
| GPU-Wattverbrauch (letzte Probe / Peak) | GPU-0b9d76fe-7b25-d7af-6165-babbeb1ef35b: last 80.0 W · peak 80.0 W; GPU-780d3589-9811-40ec-db66-93a9146697f3: last 440.0 W · peak 440.0 W |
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

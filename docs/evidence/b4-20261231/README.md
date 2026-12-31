# B4 report evidence — 2026-12-31 (updated after B4b fields + Sol round 4 sticky hint)

Synthetic raw-data fixture report evidence (**no GPU/engine run**). All fixture
documents in `fixture-data/` carry `"synthetic": true` in report and provenance;
the rendered HTML/MD headers visibly show **Datenstatus: synthetisch / kein
Hardwarelauf** plus missing SSD-read-rate limitation. Generated reproducibly
with `generate_b4_evidence.py` (uses `betterbench.html_report.render_html`,
`betterbench.report.render_markdown` and `betterbench.b4_report`) from the
fixture data copied from `guest_server_meta_fixture.json` (live-marked fixture
with `tested_patches` added) plus synthetic A1/A2/B1/B2 documents with 1-Hz
dual-GPU 400/80 W series and B1 trapezoid stage energy.

## Artifacts

- HTML/MD: `bb-b4-single.{html,md}` (218,676 B / 16,983 B),
  `bb-b4-compare.{html,md}` (262,979 B / 18,943 B)
- Screenshots (Edge 159 headless/CDP, viewport captures; Playwright-MCP was
  blocked for `file://`/LAN, Edge/CDP is the honest fallback):
  `bb-b4-single-{1600,1024,390}.png`, `bb-b4-compare-{1600,1024,390}.png`
  (1600x1000 / 1024x768 / 390x844),
  animation two timepoints `bb-b4-anim-{watt,pareto}-t{0,1}.png` (800x300,
  t0 != t1; GIF frame 1 shows all curves/points, later frames move playhead or
  reveal variants)
- Evidence detail screenshots (`capture_details.py`, explicit scroll anchors
  recorded in `detail_captures.json` and `measurements.json`):
  - `detail-wide-table-1600.png`, `detail-wide-table-end-1024.png`,
    `detail-wide-table-end-390.png`: compact scan table with caption outside
    the horizontal scroll container (`caption_in_viewport=true` at all three).
    The table fits without horizontal scroll at 1600/1024 (`overflow=0`), and
    scrolls 472 px at 390 with sticky first column (`A1`/`A2`/`B1`/`B2`) and
    unbroken numeric `td.num` values. Scan labels are short (`RTX PRO 6000`,
    `qwen4-test/model.basalt`, `PR-5134, PR-5328`, engine version); full GPU
    name, path, SHA and patch text remain in each variant's Pflichtfeld block.
    Headers/units wrap at spaces, never inside words; GPU and PR labels are
    `nowrap`.
  - `detail-table-vertical-scroll-1024.png`: explicit probe at scroll Y=1421
    showing the table header 140 px above the viewport top
    (`sticky_thead_visible_at_top=false`). **Sticky table header on vertical
    page scroll is marked NOT supported**: the horizontal `.tscroll`
    (`overflow-x:auto`) is a scroll container, so `thead` sticky is not
    viewport-scoped; only the first column is sticky. Stated honestly rather
    than claimed.
  - `detail-abba-1600.png`, `detail-pareto-static-1600.png`,
    `detail-energie-stufe-1600.png`: detail views of the ABBA + within-arm
    drift tables, the static Pareto front (axis caption `prefill tok/s ×
    energy/token (J/tok)`, legend, caveat) and the energy/token per stage
    table.
  - `detail-pflichtfelder-{1024,390}.png` and
    `detail-pflichtfelder-compare-1024.png`: scroll-anchored detail of the
    mandatory-field block with `KV-/Expert-Hit-Rate` and
    `KV-/Expert-Residency-Volumen` shown as `not supplied (Grund)` in the block
    itself (`hit_visible=true`; window scroll Y 2892/4348/8877).
  - `md-render-single-overview.png`, `md-render-single-watt-timeseries.png`,
    `md-render-compare-watt-timeseries.png`: **MD-Render** previews using a
    temporary Markdown→HTML wrapper (`md_preview.py`; banner says "MD-Render
    (Markdown→HTML temporär, nicht Browser-nativ)"), not browser-native
    Markdown. Single overview matches HTML core numbers/position; single MD
    now contains the Watt time-series table (`t_rel_s`/W) before the energy
    table; compare MD shows the same time series.
- Layout/CDP metrics: `measurements.json` (`measure_cdp.py`, direct `file://`
  page, CDP Network/Runtime/Log enabled) and `detail_captures.json`:
  - page overflow 0 at all six viewports; visible header file size matches
    actual UTF-8 bytes (218,676 B single / 262,979 B compare);
  - first C1..CX chart top/bottom: single 461/820 @1600, 476/763 @1024,
    601/761 @390; compare 375/820 @1600, 430/771 @1024, 509/698 @390;
  - mobile axis readability: effective SVG tick font **10.36 px** (compare)
    and **10.49 px** (single) @390 with 27-unit responsive ticks; HTML axis
    captions (`X: ... · Y: ...`) 11 px @390 / 11.5 px desktop; single chart
    legend uses real series label `A1` (not `Lauf`), compare A1/A2/B1/B2;
  - synthetic badge true; German single header with no English throughput
    finding; decision context (`Modell`, `GPU`, `Engine/Patch`, `Methode`)
    true in both; compare decision block `Fazit` (Pareto winner + ABBA drift)
    true; `Pflichtfeld` reasons true;
  - overview table `caption_outside_scroll=true`, overflow 0 @1600/1024,
    472 @390; all other table scroll contained in `.tscroll` with visible
    hint <=1100 px; the report itself (Compare HTML + MD at the wide variant
    table) now carries the sticky-header note: "Tabellenkopf scrollt vertikal
    mit (Sticky-thead im horizontalen Scrollcontainer nicht unterstuetzt);
    erste Spalte bleibt beim horizontalen Scrollen fixiert." (P1-3);
  - raw hardening dump false; Pareto legend present; animation frame 1
    complete; `prefers-reduced-motion` hides GIFs with static SVG/table note.
- Helper scripts: `generate_b4_evidence.py` (regenerate HTML/MD),
  `capture_details.py` + `md_preview.py` (detail/MD-Render captures),
  `cdp_shot.py` (minimal CDP screenshot client), `measure_cdp.py` (layout +
  network/console/evidence metrics)

## Sol-P0 + rest-list/round-3 fixes covered in this evidence set

1. P0-4 checkpoint GiB formatting fixed (`32.0 GiB (34,359,738,368 B)`).
2. P0-7 raw Markdown `<pre>` hardening dump removed; semantic headings/tables.
3. P0-8 canonical HTML/MD section order; single MD/HTML overview core numbers
   aligned; single MD (and HTML) carry the Watt-Zeitreihe table before the
   energy table; compare MD/HTML carry the same time series.
4. P0-5 Pareto single X metric: one plot uses prefill **or** decode (never a
   per-variant fallback mix); variants lacking the chosen metric are listed as
   missing (`pareto_missing`) in HTML/MD/caveat, and axis/title/table captions
   name the metric (`prefill tok/s` or `decode tok/s`); static Pareto detail
   evidence added.
5. P0-3 table scan: compact variant table (short GPU basename/checkpoint/
   engine/PR labels; full values in Pflichtfeld block), caption outside the
   horizontal scroll container, word-break controlled (no mid-word breaks for
   units/labels; numeric cells `nowrap`), detail at 1600/1024/390; sticky
   table head on vertical scroll honestly marked unsupported with probe image.
6. P0-6 axes/legend: responsive mobile SVG ticks ~10.4 px @390, HTML axis
   captions 11 px, single series label `A1`; responsive chart heights keep
   single chart inside 1024x768 and compare chart visible at all widths.
7. P0-1/2/9 layout/offline: decision headers/context/conclusion; page overflow
   0; single-file/offline verified via CDP: 0 external `src`/`href`/CSS URL
   references, 0 external network requests, 0 console errors, 0 runtime
   exceptions; benign `http://` literals remain documented probes (single 3:
   endpoint x2 + SVG namespace; compare 0).

## Honest limits

- No real G2/GPU measurement; all numbers are synthetic fixtures (renderer
  evidence only). KV time series/tier hits/SSD read GB/s remain absent and are
  shown honestly as `not supplied`/missing limitation, no proxy invented.
- MD previews are explicitly temporary Markdown→HTML renders, not a
  browser-native Markdown reader.
- Sticky table header on vertical page scroll is not supported in the
  horizontal-scroll container (probe recorded); first column remains sticky.
- Independent visual re-sight by Sol is still pending after this evidence
  refresh; this folder does not self-approve visual criteria. Playwright-MCP
  remains unavailable for `file://`/LAN in this environment.


## B4b fields visible in this evidence set (2026-12-31 refresh)

- **Render timing:** `b4b_metadata.json` and `measurements.json["b4b"]` contain
  real `time.perf_counter` values from `generate_b4_evidence.py`:
  - single render: `render_ms=159.948`, `render_gif_ms=133.345`
    (`render_gif_calls=1`)
  - compare render: `render_ms=227.350`, `render_gif_ms=224.934`
    (`render_gif_calls=2`)
  - `render_gif_ms=None` with `render_gif_reason` when no GIF/HTML phase runs
    (e.g. Markdown-only); metadata is attached to `report_meta` and mirrored in
    the `measurement` block when present. No per-frame timer (one
    `perf_counter` per `animated_watt_gif`/`animated_pareto_gif` call).
- **Peer metric:** `b4b_metadata.json["peer_group_agg_output_tps"]` shows:
  - `A1_fixture`: `peer_group_agg_output_tps=null` with explicit `missing[]`
    reason "kein peer_load-summary.target_contributions vorhanden (kein Proxy
    aus Einzelwerten)";
  - `peer_load_fixture` (synthetic 30 tokens / 2.0 s common wall):
    `peer_group_id="P_Pool"`, `peer_group_agg_output_tps=15.0`,
    `peer_group_common_wall_ms=2000.0`, empty `missing[]` — mapped from
    `summary.target_contributions[].output_tps_common_wall` (5.0 + 10.0),
    never from a mean single-request rate.
- HTML/MD layout visibility did not change for B4b fields (metadata is
  JSON/report metadata, not rendered in HTML/MD); the only rendered change is
  the previously approved P1-3 sticky-header note at the wide variant table.

# B4 report evidence — 2026-12-31 (updated after Sol P0/rest re-sight)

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

- HTML/MD: `bb-b4-single.{html,md}` (215,872 B / 15,352 B),
  `bb-b4-compare.{html,md}` (262,718 B / 18,743 B)
- Screenshots (Edge 159 headless/CDP, viewport captures; Playwright-MCP was
  blocked for `file://`/LAN, Edge/CDP is the honest fallback):
  `bb-b4-single-{1600,1024,390}.png`, `bb-b4-compare-{1600,1024,390}.png`
  (1600x1000 / 1024x768 / 390x844),
  animation two timepoints `bb-b4-anim-{watt,pareto}-t{0,1}.png` (800x300,
  t0 != t1; GIF frame 1 shows all curves/points, later frames move playhead or
  reveal variants)
- Evidence detail screenshots (`capture_details.py`, explicit scroll anchors
  recorded in `detail_captures.json` and `measurements.json`):
  - `detail-wide-table-end-1024.png`, `detail-wide-table-end-390.png`:
    `section.b4-overview-table .tscroll` at scroll end (`scrollLeft=max`:
    overflow 65 px @1024 and 612 px @390; exact values in
    `detail_captures.json` / `measurements.json`). Shows unbroken numeric `td.num` values
    (`4,200.0`, `199.5`, `2.4200`, `4,100.0` etc.) and the sticky first
    column (`A1`/`A2`/`B1`/`B2`) visible. The C1..CX aggregate table with
    `369.6` is visible in `bb-b4-compare-390.png` at the right edge; the wide
    variant table's numeric cells are not broken across lines.
  - `detail-pflichtfelder-{1024,390}.png` and
    `detail-pflichtfelder-compare-1024.png`: scroll-anchored detail of the
    mandatory-field (`Pflichtfelder je Lauf`) block (window scroll Y
    2887/3514 single, 10328 compare; `hit_visible=true`). Missing
    `KV-/Expert-Hit-Rate` and `KV-/Expert-Residency-Volumen` are shown in the
    block itself as `not supplied (Grund)` with the reason, not only in the
    closed Hardening section.
  - `md-render-single-overview.png`, `md-render-compare-watt-timeseries.png`:
    **MD-Render** previews. These are a temporary Markdown→HTML wrapper
    (`md_preview.py`, banner says "MD-Render (Markdown→HTML temporär, nicht
    Browser-nativ)"), not a browser-native Markdown view and not part of the
    delivered HTML. The single preview shows the same core numbers in the same
    position as the HTML overview (`Prefill 4,200.0`, `Decode 199.5`,
    `Energie 2.4200 J/tok`, C1..CX with `369.6`); the compare preview shows the
    Watt time-series table (`t_rel_s` / W) beyond end/max/mean.
- Layout/CDP metrics: `measurements.json` (`measure_cdp.py`, direct `file://`
  page, CDP Network/Runtime/Log enabled) and `detail_captures.json`:
  - page overflow 0 at all viewports; visible header file size matches actual
    UTF-8 bytes (215,872 B single / 262,718 B compare);
  - first C1..CX chart top/bottom: single 461/822 @1600, 476/758 @1024,
    601/745 @390; compare 375/820 @1600, 430/771 @1024, 509/675 @390 —
    single chart fully fits all viewports with visible x-axis title and
    readable ticks; compare chart visible all widths;
  - synthetic badge true; German single header (`BetterBench Laufbericht — A1`)
    with no English throughput finding; decision context (`Modell`, `GPU`,
    `Engine/Patch`, `Methode`) true in both; compare decision block has
    `Fazit` (Pareto winner + ABBA drift) true; `Pflichtfeld` reasons true;
  - table scroll contained in `.tscroll` with visible hint <=1100 px; sticky
    first column active at all widths; mobile text cells wrap while `td.num`
    stays `nowrap`; body 14/15 px, `td` >=12.5 px, `th`/tick readable;
  - raw hardening dump false; Pareto legend present; animation frame 1
    complete; `prefers-reduced-motion` hides GIFs with static SVG/table note.
- Helper scripts: `generate_b4_evidence.py` (regenerate HTML/MD),
  `capture_details.py` + `md_preview.py` (detail/MD-Render captures),
  `cdp_shot.py` (minimal CDP screenshot client), `measure_cdp.py` (layout +
  network/console/evidence metrics)

## Sol-P0 + rest-list fixes covered in this evidence set

1. P0-4 checkpoint GiB formatting fixed (`32.0 GiB (34,359,738,368 B)`).
2. P0-7 raw Markdown `<pre>` hardening dump removed; hardening Markdown is
   rendered semantically (headings/tables/lists) without duplication.
3. P0-8 canonical HTML/MD section order (overview -> C1..CX -> measured table
   -> ABBA + within-arm drift A2-A1/B2-B1 -> Pareto -> watt -> energy/token ->
   required fields); both formats carry the same statements. Single MD
   overview table matches HTML core numbers/position; Compare MD adds a
   Watt-Zeitreihe table; headers/decision block carry the conclusion.
4. P0-1/3/5/6/8 layout: C1..CX chart with variant legend directly under the
   decision tiles in both reports; compact single chart (height 190, 4 y-ticks,
   mobile font sizing) fits 1600/1024/390 without clipping; synthetic status
   visible in header; German single header and decision context; compare
   decision block shows Pareto winner and ABBA drift; Pareto caveat states
   RAM/VRAM are not in the Pareto axes (no consistent comparable series, no
   proxy); Pareto GIF axis labels derive from actual x/y metrics (J/TOK vs
   WATT) and point/legend colors match; tables keep numeric values/units
   nowrap with scroll hint and sticky first column; Watt/Pareto axes have
   units, ticks deduplicated, Pareto has variant legend; animation frame 1 is
   complete; `prefers-reduced-motion` hides GIFs with static SVG/table note.
5. P0-9 single-file/offline: 0 external `src`/`href`/CSS URL refs; visible
   header file size; CDP network log lists only the local `file://` document,
   inline `data:image/gif;base64` counted separately, 0 external network
   requests, 0 console errors, 0 runtime exceptions. Benign `http://` text
   literals in single HTML are endpoint text (2x) and the SVG namespace (1x);
   compare HTML has 0; these are documented probes, not requests.

## Honest limits

- No real G2/GPU measurement; all numbers are synthetic fixtures (renderer
  evidence only). KV time series/tier hits/SSD read GB/s remain absent and are
  shown honestly as `not supplied`/missing limitation, no proxy invented.
- MD previews are explicitly temporary Markdown→HTML renders, not a
  browser-native Markdown reader.
- Independent visual re-sight by Sol is still pending after this evidence refresh;
  this folder does not self-approve visual criteria. Playwright-MCP remains
  unavailable for `file://`/LAN in this environment.

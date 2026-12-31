# B4 report evidence — 2026-12-31 (updated after Sol P0 sighting)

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

- HTML/MD: `bb-b4-single.{html,md}` (214,053 B / 14,573 B),
  `bb-b4-compare.{html,md}` (248,018 B / 10,594 B)
- Screenshots (Edge 159 headless/CDP, viewport captures; Playwright-MCP was
  blocked for `file://`/LAN, Edge/CDP is the honest fallback):
  `bb-b4-single-{1600,1024,390}.png`, `bb-b4-compare-{1600,1024,390}.png`
  (1600x1000 / 1024x768 / 390x844),
  animation two timepoints `bb-b4-anim-{watt,pareto}-t{0,1}.png` (800x300,
  t0 != t1; GIF frame 1 shows all curves/points, later frames move playhead or
  reveal variants)
- Layout/CDP metrics: `measurements.json` (`measure_cdp.py`, direct `file://`
  page, CDP Network/Runtime/Log enabled): page overflow 0 at all viewports,
  visible header file size matches actual UTF-8 bytes, table scroll contained in
  `.tscroll` with visible hint <=1100 px, first C1..CX chart top 441/455/696 px
  (single) and 290/327/511 px (compare), synthetic badge true, raw hardening
  dump false, fonts body 14/15 px, td >=12.5 px, th/tick 11 px
- Helper scripts: `generate_b4_evidence.py` (regenerate HTML/MD),
  `cdp_shot.py` (minimal CDP screenshot client), `measure_cdp.py` (layout +
  network/console/evidence metrics)

## Sol-P0 fixes covered in this evidence set

1. P0-4 checkpoint GiB formatting fixed (`32.0 GiB (34,359,738,368 B)`).
2. P0-7 raw Markdown `<pre>` hardening dump removed; hardening Markdown is
   rendered semantically (headings/tables/lists) without duplication.
3. P0-8 canonical HTML/MD section order (overview -> C1..CX -> measured table
   -> ABBA + within-arm drift A2-A1/B2-B1 -> Pareto -> watt -> energy/token ->
   required fields); both formats carry the same statements.
4. P0-1/3/5/6/8 layout: C1..CX chart with variant legend directly under the
   decision tiles in both reports (compare top 290 px @1600, single 441 px);
   synthetic status visible in header; tables keep numeric values/units
   nowrap with scroll hint and sticky caption/first column; Watt/Pareto axes
   have units, ticks are deduplicated, Pareto has variant legend; animation
   frame 1 is complete; `prefers-reduced-motion` hides GIFs with static
   SVG/table note.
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
- Independent visual re-sight by Sol is still pending after this evidence refresh;
  this folder does not self-approve visual criteria. Playwright-MCP remains
  unavailable for `file://`/LAN in this environment.

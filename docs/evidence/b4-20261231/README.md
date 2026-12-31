# B4 report evidence — 2026-12-31

Synthetic raw-data fixture report evidence (no GPU/engine run). Generated with
`betterbench.html_report.render_html` and `betterbench.b4_report` from the
fixture data in `fixture-data/` (`tools/g2/emit_guest_server_meta.py
--from-fixture` plus synthetic A1/A2/B1/B2 documents with 1-Hz dual-GPU
400/80 W series and B1 trapezoid stage energy).

- HTML/MD: `bb-b4-single.{html,md}`, `bb-b4-compare.{html,md}`
- Screenshots (Edge 159 headless/CDP; Playwright-MCP blocked for file/LAN):
  `bb-b4-single-{1600,1024,390}.png`, `bb-b4-compare-{1600,1024,390}.png`,
  animation two timepoints `bb-b4-anim-{watt,pareto}-t{0,1}.png`
- Layout metrics: `measurements.json` (page/table overflow, first tile top,
  fonts, external refs, GIF counts)
- Helper scripts: `cdp_shot.py` (minimal CDP screenshot client),
  `measure_wrapper.py` (Edge headless DOM measurement wrapper)

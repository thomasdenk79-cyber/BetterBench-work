# OWNER CONTRACT visual review — oc-visual (synthetic evidence)

**Reviewer:** TESTING subagent (automated Edge/CDP capture + pixel/DOM inspection).
**Tool:** Microsoft Edge 159.0.4402.72 headless via documented CDP fallback
(`docs/evidence/b4-20261231/cdp_shot.py` pattern; Playwright not installed in `.venv`).
**Command:** `.venv/bin/python docs/evidence/oc-visual/capture_oc_visual.py`
**Data:** synthetic mock trajectory reports (`synthetic: true`), no live GPU/engine,
no fabricated hardware values. Raw numbers: `measurements.json`; screenshots:
`oc-{populated,missing}-{1600,1024,390}.png`, `oc-anim-t0.png`, `oc-anim-t1.png`,
`oc-anim-static.png`, `oc-tick-stress.html`.

## Per-viewport result (regenerated 2027-01-01 after OC defect fixes)

| Viewport | Report | Overflow | KPI first screen | Chart first screen | Tick font / overlap / left clip | Mobile tables | External requests / errors | Verdict |
|---|---|---:|---|---|---|---|---|---|
| 1600×1000 | populated | 0 | yes (`y=307`) | yes (`y=404`–`763`) | 15.91 px / 0 px / no | sticky first col, 1 `.tscroll` internal scroll 701 px | 0 / 0 | **PASS** |
| 1024×768 | populated | 0 | yes (`y=322`) | yes (`y=419`–`706`) | 11.34 px / 0 px / no | sticky first col, 5 `.tscroll` internal scrolls (max 1058 px) | 0 / 0 | **PASS** |
| 390×844 | populated | 0 | yes (`y=402`) | yes (`y=496`–`656`) | 10.10 px / 0 px / no | sticky first col, 8 `.tscroll` internal scrolls (max 1611 px), contained | 0 / 0 | **PASS** |
| 1600×1000 | missing-data | 0 | yes (`y=307`) | n/a (no telemetry/power series) | n/a / 0 px / no | sticky first col, 2 `.tscroll` internal scrolls (max 701 px) | 0 / 0 | PASS with limits (no invented chart) |
| 1024×768 | missing-data | 0 | yes (`y=299`) | n/a | n/a / 0 px / no | sticky first col, 5 `.tscroll` internal scrolls (max 1058 px) | 0 / 0 | PASS with limits |
| 390×844 | missing-data | 0 | yes (`y=402`) | n/a | n/a / 0 px / no | sticky first col, 7 `.tscroll` internal scrolls (max 1611 px) | 0 / 0 | PASS with limits |

The previous first-screen-chart FAIL (chart at y=7020/15149/23043) is resolved:
after the OC defect fixes the first `.b4-chart-card` sits at y=404 (1600),
y=419 (1024) and y=496 (390) — fully inside the first viewport at every size
(bottom 763/706/656 vs viewport height 1000/768/844).

`not supplied (reason)` is visible in both populated and missing-data reports;
the synthetic banner (`Datenstatus: synthetisch / kein Hardwarelauf`) is present
at every viewport. Page overflow is 0 at all six viewports; wide tables scroll
inside `.tscroll` with sticky first column (no page-level clipping, no hidden
columns). Desktop 1600 populated still has one internally scrolling wide table
(701 px), recorded honestly rather than claimed as zero scroll.

## 390 px axis collision check (OC-V-04)

Stress SVG rendered with the production report CSS and long ticks
(`100,000.00`, `1,234.567`, 27 points, 0.388 spacing):
`tick_count=8`, adjacent tick overlap **0 px**, left-clipped labels **false**,
effective tick font **10.76 px** (>= 10 px), axis caption present, page overflow 0.
Production `_svg_axes` adaptive tick thinning therefore passes the bounding-box
criterion for the single report; `render_comparison_html` still uses a separate
27 px mobile CSS rule (`betterbench/b4_report.py:4110`) not re-verified with long
comparison ticks.

## Animation / static / Markdown parity (OC-V-02, OC-V-03)

- Two captured timepoints `oc-anim-t0.png` and `oc-anim-t1.png` differ (distinct
  SHA-256; `nonwhite_fraction` 0.6835 vs 0.6842); `prefers-reduced-motion: reduce`
  hides the GIF (`display: none`) with static SVG/table equivalent
  (`oc-anim-static.png`). No invented animated curve: the GIF derives from the
  synthetic power series in the same normalized document.
- HTML and Markdown share one normalized model: core needles `120`, `200`,
  `0.8000`, `not supplied`, synthetic banner match in `oc-populated.{html,md}`;
  missing-report reason `no server telemetry supplied` matches in
  `oc-missing.{html,md}`. No decorative GIF in the missing-data report.
- **Layout check (OC-V-01/03) — RESOLVED:** executive overview (`.b4-overview`
  top y=173/165/244) and first-screen KPIs (y=307/322/402) plus the first
  `.b4-chart-card` (y=404–763 / 419–706 / 496–656) are all inside the first
  viewport at 1600/1024/390. Actual rendered PNG pixels were inspected (not
  HTML source alone): the chart band in each populated screenshot contains the
  card border, gridlines, the red power series line (`rgb(255,88,108)`), tick
  labels and axis caption ink; the KPI band contains card-surface fill and
  text. `test_oc_v01b_first_screen_chart_visible` passes.

## Test gate (recorded with this regeneration)

- `.venv/bin/python -m pytest -q tests/test_owner_contract_gaps.py` → 26 passed
- `.venv/bin/python -m pytest -q tests/test_owner_contract_gaps.py -m visual` →
  2 passed, 24 deselected
- `.venv/bin/python -m pytest -q` (full suite) → 897 passed
- `git diff --check` → clean

## Honest limits

- PNGs were captured from the real browser and inspected via decoded pixel
  statistics + CDP bounding boxes/DOM metrics; a separate human/vision-model
  re-sight of the PNGs is still pending (the current agent has no image input).
  This review does not claim visual certification from HTML source alone.
- Evidence is synthetic/mock only; no real GPU, KV, power or engine data.
- `render_comparison_html` mobile tick rule not re-verified with long ticks
  (see OC-V-04 note above).

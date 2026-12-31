#!/usr/bin/env python3
"""Capture B4 detail screenshots at explicit scroll anchors via Edge/CDP.

Covers evidence gaps: wide variant table at 1600/1024/390 with scroll-end and
visible caption, vertical-scroll sticky-header probe, ABBA / static Pareto /
energy-per-stage detail shots, Pflichtfeld block detail, and temporary
Markdown->HTML ("MD-Render") previews (including single watt time series).
Emits detail_captures.json with the applied scroll state.
"""
from __future__ import annotations

import base64
import json
import sys
import tempfile
import time
from pathlib import Path

EV = Path(__file__).resolve().parent
sys.path.insert(0, str(EV))
from cdp_shot import start  # noqa: E402
from md_preview import md_to_html  # noqa: E402


def shot(target: str, out: Path, width: int, height: int, js: str | None,
         port: int, wait: float = 1.2) -> dict:
    proc, ws = start(target, width, height, port)
    try:
        ws.call(1, "Page.enable")
        time.sleep(wait)
        ws.call(2, "Emulation.setDeviceMetricsOverride",
                {"width": width, "height": height, "deviceScaleFactor": 1,
                 "mobile": False})
        time.sleep(0.4)
        info: dict = {}
        if js:
            res = ws.call(3, "Runtime.evaluate", {
                "expression": js, "returnByValue": True, "awaitPromise": True})
            info = res.get("result", {}).get("value") or {}
            time.sleep(0.25)
        cap = ws.call(4, "Page.captureScreenshot",
                      {"format": "png", "captureBeyondViewport": False})
        out.write_bytes(base64.b64decode(cap["data"]))
        return info
    finally:
        try:
            proc.terminate()
            proc.wait(timeout=3)
        except Exception:
            proc.kill()


WIDE_JS = r"""
(() => {
  const sec = document.querySelector('.b4-overview-table');
  const sc = sec ? sec.querySelector('.tscroll') : null;
  const cap = sec ? sec.querySelector('.table-caption') : null;
  if (!sec || !sc) return {ok: false, reason: 'variant table not found'};
  sc.scrollLeft = sc.scrollWidth - sc.clientWidth;
  const r = sec.getBoundingClientRect();
  window.scrollTo(0, r.top + window.scrollY - 8);
  const first = sc.querySelector('tbody tr td');
  const capRect = cap ? cap.getBoundingClientRect() : null;
  const nums = [...sc.querySelectorAll('tbody td.num')].slice(0, 6)
    .map(td => td.textContent.trim());
  return {
    ok: true,
    anchor: 'section.b4-overview-table .tscroll (scrollLeft=max)',
    scroll_left: sc.scrollLeft,
    scroll_width: sc.scrollWidth,
    client_width: sc.clientWidth,
    overflow: sc.scrollWidth - sc.clientWidth,
    caption_text: cap ? cap.textContent.trim() : null,
    caption_in_viewport: !!capRect && capRect.top >= 0 && capRect.bottom <= window.innerHeight,
    window_scroll_y: Math.round(window.scrollY),
    first_col_sticky_visible: !!first && first.getBoundingClientRect().left >= 0,
    sample_num_texts: nums
  };
})()
"""

VERTICAL_JS = r"""
(() => {
  const sec = document.querySelector('.b4-overview-table');
  const table = sec ? sec.querySelector('table') : null;
  const thead = table ? table.querySelector('thead') : null;
  if (!sec || !table || !thead) return {ok: false};
  const headTopAbs = thead.getBoundingClientRect().top + window.scrollY;
  window.scrollTo(0, headTopAbs + 140);
  const tr = thead.getBoundingClientRect();
  const row = table.querySelector('tbody tr');
  const rr = row ? row.getBoundingClientRect() : null;
  return {
    ok: true,
    anchor: 'window.scrollTo(overview table thead top + 140px)',
    window_scroll_y: Math.round(window.scrollY),
    thead_top_in_viewport: Math.round(tr.top),
    thead_bottom_in_viewport: Math.round(tr.bottom),
    sticky_thead_visible_at_top: tr.bottom > 0 && tr.top <= 5,
    row_in_viewport: !!rr && rr.top >= 0 && rr.bottom <= window.innerHeight
  };
})()
"""

PFICHT_JS = r"""
(() => {
  const cells = [...document.querySelectorAll('td')];
  const hit = cells.find(td => td.textContent.trim().startsWith('KV-/Expert-Hit-Rate'));
  const res = cells.find(td => td.textContent.trim().startsWith('KV-/Expert-Residency-Volumen'));
  const target = hit || res;
  if (!target) return {ok: false, reason: 'Pflichtfeld rows not found'};
  const r = target.getBoundingClientRect();
  window.scrollTo(0, Math.max(0, r.top + window.scrollY - 150));
  return {
    ok: true,
    anchor: 'window.scrollTo(row KV-/Expert-Hit-Rate top - 150px)',
    hit_text: hit ? hit.nextElementSibling?.textContent.trim() : null,
    residency_text: res ? res.nextElementSibling?.textContent.trim() : null,
    window_scroll_y: Math.round(window.scrollY),
    hit_visible: !!hit && hit.getBoundingClientRect().top >= 0
                 && hit.getBoundingClientRect().bottom <= window.innerHeight
  };
})()
"""


def heading_js(text: str, offset: int = 70) -> str:
    return ("(() => { const h = [...document.querySelectorAll('h2,h3')]"
            f".find(e => e.textContent.includes({json.dumps(text)})); "
            "if (!h) return {ok: false, reason: 'heading not found'}; "
            "window.scrollTo(0, Math.max(0, h.getBoundingClientRect().top"
            f" + window.scrollY - {offset})); "
            "return {ok: true, window_scroll_y: Math.round(window.scrollY),"
            " heading: h.textContent.trim()}; })()")


def main() -> None:
    out = {}
    base = EV
    single = (base / "bb-b4-single.html").resolve().as_uri()
    compare = (base / "bb-b4-compare.html").resolve().as_uri()

    # wide variant table: full @1600, compact @1024, scroll-end @390
    for w, h, name, port in (
            (1600, 1000, "detail-wide-table-1600.png", 9610),
            (1024, 768, "detail-wide-table-end-1024.png", 9611),
            (390, 844, "detail-wide-table-end-390.png", 9612)):
        out[name] = shot(compare, EV / name, w, h, WIDE_JS, port)

    # vertical-scroll sticky-header probe (honest result recorded)
    out["detail-table-vertical-scroll-1024.png"] = shot(
        compare, EV / "detail-table-vertical-scroll-1024.png", 1024, 768,
        VERTICAL_JS, 9613)

    # ABBA / static Pareto / energy per stage detail shots
    for name, heading, port in (
            ("detail-abba-1600.png", "Details: ABBA / Varianten-Diff", 9614),
            ("detail-pareto-static-1600.png", "Details: Pareto", 9615),
            ("detail-energie-stufe-1600.png", "Energie/Token je Stufe", 9616)):
        out[name] = shot(compare, EV / name, 1600, 1000,
                         heading_js(heading), port)

    # Pflichtfeld block detail with explicit anchor (single + compare)
    for w, h, name, port, target in (
            (1024, 768, "detail-pflichtfelder-1024.png", 9617, single),
            (390, 844, "detail-pflichtfelder-390.png", 9618, single),
            (1024, 768, "detail-pflichtfelder-compare-1024.png", 9619, compare)):
        out[name] = shot(target, EV / name, w, h, PFICHT_JS, port)

    # MD-Render previews (temporary MD->HTML in a temp dir, clearly labelled)
    tmp = Path(tempfile.mkdtemp(prefix="bb-md-render-"))
    previews = {
        "single": (base / "bb-b4-single.md", "bb-b4-single.md"),
        "compare": (base / "bb-b4-compare.md", "bb-b4-compare.md"),
    }
    tmp_html = {}
    for key, (md_path, title) in previews.items():
        p = tmp / f"md-render-{key}.html"
        p.write_text(md_to_html(md_path.read_text(encoding="utf-8"), title=title),
                     encoding="utf-8")
        tmp_html[key] = p.resolve().as_uri()
    out["md-render-single-overview.png"] = shot(
        tmp_html["single"], EV / "md-render-single-overview.png",
        1024, 900, None, 9620)
    out["md-render-single-watt-timeseries.png"] = shot(
        tmp_html["single"], EV / "md-render-single-watt-timeseries.png",
        1024, 900, heading_js("Watt-Zeitreihe"), 9621)
    out["md-render-compare-watt-timeseries.png"] = shot(
        tmp_html["compare"], EV / "md-render-compare-watt-timeseries.png",
        1024, 900, heading_js("Watt-Zeitreihe"), 9622)

    (EV / "detail_captures.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

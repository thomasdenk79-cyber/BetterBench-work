#!/usr/bin/env python3
"""Capture B4 detail screenshots at explicit scroll anchors via Edge/CDP.

Covers evidence gaps: wide variant table scroll-end (sticky first column and
unbroken td.num values) at 1024/390, Pflichtfeld block detail with explicit
scroll position, and temporary Markdown->HTML ("MD-Render") previews.
Emits a JSON manifest with the applied scroll state.
"""
from __future__ import annotations

import base64
import json
import sys
import time
from pathlib import Path

EV = Path(__file__).resolve().parent
sys.path.insert(0, str(EV))
from cdp_shot import start  # noqa: E402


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
        info = {}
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
  const caps = [...document.querySelectorAll('caption')];
  const cap = caps.find(c => c.textContent.includes('Was wurde gemessen'));
  const sec = cap ? cap.closest('section') : null;
  const sc = sec ? sec.querySelector('.tscroll') : null;
  if (!sec || !sc) return {ok: false, reason: 'variant table not found'};
  sc.scrollLeft = sc.scrollWidth - sc.clientWidth;
  const r = sec.getBoundingClientRect();
  window.scrollTo(0, r.top + window.scrollY - 8);
  const first = sc.querySelector('tbody tr td');
  const nums = [...sc.querySelectorAll('tbody td.num')].slice(0, 6)
    .map(td => td.textContent.trim());
  return {
    ok: true,
    anchor: 'section.b4-overview-table .tscroll (scrollLeft=max)',
    scroll_left: sc.scrollLeft,
    scroll_width: sc.scrollWidth,
    client_width: sc.clientWidth,
    overflow: sc.scrollWidth - sc.clientWidth,
    window_scroll_y: Math.round(window.scrollY),
    first_col_sticky_visible: !!first && first.getBoundingClientRect().left >= 0,
    sample_num_texts: nums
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


def md_scroll_js(text: str) -> str:
    return ("(() => { const h = [...document.querySelectorAll('h2,h3')]"
            f".find(e => e.textContent.includes({json.dumps(text)})); "
            "if (!h) return {ok: false}; "
            "window.scrollTo(0, Math.max(0, h.getBoundingClientRect().top"
            " + window.scrollY - 70)); "
            "return {ok: true, window_scroll_y: Math.round(window.scrollY),"
            " heading: h.textContent.trim()}; })()")


def main() -> None:
    out = {}
    base = EV
    single = (base / "bb-b4-single.html").resolve().as_uri()
    compare = (base / "bb-b4-compare.html").resolve().as_uri()
    # wide variant table scroll-end (compare report has the variant table)
    for w, h, name, port in ((1024, 768, "detail-wide-table-end-1024.png", 9610),
                             (390, 844, "detail-wide-table-end-390.png", 9611)):
        out[name] = shot(compare, EV / name, w, h, WIDE_JS, port)
    # Pflichtfeld block detail with explicit anchor (single + compare)
    for w, h, name, port, target in (
            (1024, 768, "detail-pflichtfelder-1024.png", 9612, single),
            (390, 844, "detail-pflichtfelder-390.png", 9613, single),
            (1024, 768, "detail-pflichtfelder-compare-1024.png", 9614, compare)):
        out[name] = shot(target, EV / name, w, h, PFICHT_JS, port)
    # MD-Render previews (temporary MD->HTML in a temp dir, clearly labelled)
    import tempfile
    from md_preview import md_to_html
    tmp = Path(tempfile.mkdtemp(prefix="bb-md-render-"))
    md_single = tmp / "md-render-single-overview.html"
    md_compare = tmp / "md-render-compare-watt-timeseries.html"
    md_single.write_text(md_to_html(
        (base / "bb-b4-single.md").read_text(encoding="utf-8"),
        title="bb-b4-single.md"), encoding="utf-8")
    md_compare.write_text(md_to_html(
        (base / "bb-b4-compare.md").read_text(encoding="utf-8"),
        title="bb-b4-compare.md"), encoding="utf-8")
    out["md-render-single-overview.png"] = shot(
        md_single.resolve().as_uri(), EV / "md-render-single-overview.png",
        1024, 900, None, 9615)
    out["md-render-compare-watt-timeseries.png"] = shot(
        md_compare.resolve().as_uri(),
        EV / "md-render-compare-watt-timeseries.png",
        1024, 900, md_scroll_js("Watt-Zeitreihe"), 9616)
    (EV / "detail_captures.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

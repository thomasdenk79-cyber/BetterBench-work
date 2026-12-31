#!/usr/bin/env python3
"""Regenerate B4 HTML/Markdown evidence from the synthetic fixture JSON.

Evidence remains synthetic (fixture report/provenance JSON, no GPU/engine run).
Run from the repo root or from this directory; paths are resolved relative to
this script so the evidence set is reproducible.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

EV = Path(__file__).resolve().parent
REPO = EV.parents[2]
sys.path.insert(0, str(REPO))

from betterbench import b4_report  # noqa: E402
from betterbench.html_report import render_html  # noqa: E402
from betterbench.report import render_markdown  # noqa: E402


def _mark_synthetic() -> None:
    for label in ("A1", "A2", "B1", "B2"):
        for name in ("report.json", "provenance.json"):
            path = EV / "fixture-data" / label / name
            doc = json.loads(path.read_text(encoding="utf-8"))
            if doc.get("synthetic") is not True:
                doc["synthetic"] = True
                path.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n",
                                encoding="utf-8")


def _timed_render(target: dict, render_md, render_html_fn) -> tuple[str, str, dict]:
    t0 = time.perf_counter()
    with b4_report.capture_render_gif_timing() as gif_acc:
        md = render_md()
        html_text = render_html_fn()
    meta = b4_report.attach_render_metadata(
        target, render_ms=max(0.0, (time.perf_counter() - t0) * 1000.0),
        gif_acc=gif_acc, channels=["markdown", "html"])
    return md, html_text, dict(meta)


def _peer_meta() -> dict:
    """Show both paths: fixture run has no peer data (None + reason) and a
    minimal synthetic peer-load summary maps agg tok/s on common wall."""
    base = EV / "fixture-data"
    single = json.loads((base / "A1" / "report.json").read_text(encoding="utf-8"))
    a1_peer = b4_report.build_run_b4(single)["peer"]
    peer_doc = {
        "schema": "peer-load/1",
        "run": {"peer_group": "P_Pool"},
        "summary": {
            "common_wall_ms": 2000.0,
            "target_contributions": [
                {"id": "a", "output_tps_common_wall": 5.0},
                {"id": "b", "output_tps_common_wall": 10.0},
            ],
        },
    }
    peer_mapped = b4_report.build_run_b4(peer_doc)["peer"]
    return {
        "A1_fixture": a1_peer,
        "peer_load_fixture": peer_mapped,
        "note": ("A1 fixture has no peer_load summary -> None + missing reason; "
                 "synthetic peer-load fixture (30 tokens / 2.0 s common wall) "
                 "maps 5.0 + 10.0 = 15.0 output_tps auf gemeinsamer Wall-Clock."),
    }


def main() -> None:
    _mark_synthetic()
    base = EV / "fixture-data"
    single_path = base / "A1" / "report.json"
    single = json.loads(single_path.read_text(encoding="utf-8"))
    single_md, single_html, single_meta = _timed_render(
        single,
        lambda: render_markdown(single, source_path=str(single_path)),
        lambda: render_html(single, source_path=str(single_path)))
    (EV / "bb-b4-single.html").write_text(single_html, encoding="utf-8")
    (EV / "bb-b4-single.md").write_text(single_md, encoding="utf-8")

    model = b4_report.build_comparison(
        [str(base / label) for label in ("A1", "A2", "B1", "B2")])
    compare_md, compare_html, compare_meta = _timed_render(
        model,
        lambda: b4_report.render_comparison_markdown(model),
        lambda: b4_report.render_comparison_html(model))
    (EV / "bb-b4-compare.html").write_text(compare_html, encoding="utf-8")
    (EV / "bb-b4-compare.md").write_text(compare_md, encoding="utf-8")
    b4b_meta = {
        "date": "2026-12-31",
        "synthetic": True,
        "render": {
            "timing": "time.perf_counter",
            "single": single_meta,
            "compare": compare_meta,
        },
        "peer_group_agg_output_tps": _peer_meta(),
    }
    (EV / "b4b_metadata.json").write_text(
        json.dumps(b4b_meta, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8")
    print(json.dumps({
        "single_html_bytes": len(single_html.encode("utf-8")),
        "single_md_bytes": len(single_md.encode("utf-8")),
        "compare_html_bytes": len(compare_html.encode("utf-8")),
        "compare_md_bytes": len(compare_md.encode("utf-8")),
        "single_render_ms": single_meta["render_ms"],
        "single_render_gif_ms": single_meta["render_gif_ms"],
        "compare_render_ms": compare_meta["render_ms"],
        "compare_render_gif_ms": compare_meta["render_gif_ms"],
    }))


if __name__ == "__main__":
    main()

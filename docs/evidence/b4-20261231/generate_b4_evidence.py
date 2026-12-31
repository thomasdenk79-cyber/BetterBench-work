#!/usr/bin/env python3
"""Regenerate B4 HTML/Markdown evidence from the synthetic fixture JSON.

Evidence remains synthetic (fixture report/provenance JSON, no GPU/engine run).
Run from the repo root or from this directory; paths are resolved relative to
this script so the evidence set is reproducible.
"""
from __future__ import annotations

import json
import sys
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


def main() -> None:
    _mark_synthetic()
    base = EV / "fixture-data"
    single_path = base / "A1" / "report.json"
    single = json.loads(single_path.read_text(encoding="utf-8"))
    single_html = render_html(single, source_path=str(single_path))
    single_md = render_markdown(single, source_path=str(single_path))
    (EV / "bb-b4-single.html").write_text(single_html, encoding="utf-8")
    (EV / "bb-b4-single.md").write_text(single_md, encoding="utf-8")

    model = b4_report.build_comparison(
        [str(base / label) for label in ("A1", "A2", "B1", "B2")])
    compare_html = b4_report.render_comparison_html(model)
    compare_md = b4_report.render_comparison_markdown(model)
    (EV / "bb-b4-compare.html").write_text(compare_html, encoding="utf-8")
    (EV / "bb-b4-compare.md").write_text(compare_md, encoding="utf-8")
    print(json.dumps({
        "single_html_bytes": len(single_html.encode("utf-8")),
        "single_md_bytes": len(single_md.encode("utf-8")),
        "compare_html_bytes": len(compare_html.encode("utf-8")),
        "compare_md_bytes": len(compare_md.encode("utf-8")),
    }))


if __name__ == "__main__":
    main()

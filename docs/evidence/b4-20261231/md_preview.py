#!/usr/bin/env python3
"""Temporary Markdown -> HTML preview for evidence screenshots only.

This is NOT a browser-native Markdown view: the evidence screenshots labelled
"MD-Render" are produced from the durable Markdown report via this minimal
temporary HTML wrapper, then captured with Edge/CDP. Tables, headings, lists,
bold/code inline spans are rendered; no external assets or CSS are loaded.
"""
from __future__ import annotations

import html
import re


def _inline(text: str) -> str:
    text = html.escape(text)
    text = re.sub(r"`([^`]+)`", r"<code>\1</code>", text)
    text = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", text)
    text = re.sub(r"\*([^*]+)\*", r"<em>\1</em>", text)
    return text


def md_to_html(md: str, *, title: str) -> str:
    lines = md.splitlines()
    out: list[str] = []
    i = 0
    in_list = False
    while i < len(lines):
        line = lines[i]
        if line.startswith("|") and i + 1 < len(lines) and re.match(
                r"^\|[\s:|-]+\|$", lines[i + 1]):
            if in_list:
                out.append("</ul>")
                in_list = False
            header = [c.strip() for c in line.strip().strip("|").split("|")]
            align = [c.strip() for c in lines[i + 1].strip().strip("|").split("|")]
            i += 2
            rows = []
            while i < len(lines) and lines[i].startswith("|"):
                rows.append([c.strip() for c in lines[i].strip().strip("|").split("|")])
                i += 1
            cells = "".join(
                f'<th style="text-align:{"right" if a.endswith(":") else "left"}">'
                f'{_inline(c)}</th>' for c, a in zip(header, align))
            body = "".join(
                "<tr>" + "".join(
                    f'<td style="text-align:{"right" if j < len(align) and align[j].endswith(":") else "left"}">'
                    f'{_inline(c)}</td>' for j, c in enumerate(row)) + "</tr>"
                for row in rows)
            out.append(f"<table><thead><tr>{cells}</tr></thead><tbody>{body}</tbody></table>")
            continue
        if line.startswith("- "):
            if not in_list:
                out.append("<ul>")
                in_list = True
            out.append(f"<li>{_inline(line[2:])}</li>")
            i += 1
            continue
        if in_list:
            out.append("</ul>")
            in_list = False
        m = re.match(r"^(#{1,4})\s+(.*)$", line)
        if m:
            lvl = len(m.group(1))
            out.append(f"<h{lvl}>{_inline(m.group(2))}</h{lvl}>")
        elif line.strip() == "":
            out.append("")
        else:
            out.append(f"<p>{_inline(line)}</p>")
        i += 1
    if in_list:
        out.append("</ul>")
    css = """
body{margin:0;padding:22px 28px;background:#fff;color:#17202a;
     font:14px/1.5 -apple-system,Segoe UI,Arial,sans-serif;max-width:1180px}
.banner{background:#fff3cd;border:1px solid #e0b100;padding:8px 10px;
        border-radius:6px;font-weight:600;margin:0 0 14px}
h1{font-size:24px;margin:4px 0 10px}h2{font-size:19px;margin:18px 0 8px}
h3{font-size:16px;margin:14px 0 6px}
table{border-collapse:collapse;margin:8px 0 14px;font-size:13px}
th,td{border:1px solid #cfd4dc;padding:4px 7px;vertical-align:top}
th{background:#f2f4f7}code{background:#f2f4f7;padding:1px 3px;border-radius:3px}
"""
    banner = ("MD-Render (Markdown→HTML temporär, nicht Browser-nativ) — "
              "Quelle: " + html.escape(title))
    return ("<!doctype html><html lang=\"de\"><head><meta charset=\"utf-8\">"
            f"<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">"
            f"<title>MD-Render — {html.escape(title)}</title><style>{css}</style></head>"
            f"<body><div class=\"banner\">{banner}</div>"
            + "\n".join(out) + "</body></html>")

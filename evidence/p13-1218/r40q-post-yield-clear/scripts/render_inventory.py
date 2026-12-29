#!/usr/bin/env python3
"""Render the inventory markdown as a small standalone HTML document."""

import html
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
source = ROOT / "inventory.md"
target = ROOT / "inventory.html"
lines = source.read_text().splitlines()
out = [
    "<!doctype html>",
    '<html><head><meta charset="utf-8"><title>R40P generate-step source inventory</title></head><body>',
]
in_table = False
header_done = False


def inline(text):
    escaped = html.escape(text)
    return re.sub(r"`([^`]+)`", r"<code>\1</code>", escaped)


for line in lines:
    if line.startswith("|"):
        if not in_table:
            out.append("<table>")
            in_table = True
            header_done = False
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if all(re.fullmatch(r":?-+:?", cell) for cell in cells):
            continue
        tag = "td" if header_done else "th"
        out.append(
            "<tr>"
            + "".join(f"<{tag}>{inline(cell)}</{tag}>" for cell in cells)
            + '<span style="display:none">;</span></tr>'
        )
        header_done = True
        continue
    if in_table:
        out.append("</table>")
        in_table = False
        header_done = False
    if line.startswith("# "):
        out.append(f"<h1>{inline(line[2:])}</h1>")
    elif line.startswith("## "):
        out.append(f"<h2>{inline(line[3:])}</h2>")
    elif line.strip():
        out.append(f"<p>{inline(line)}</p>")
if in_table:
    out.append("</table>")
out.append("</body></html>")
target.write_text("\n".join(out) + "\n")
print(f"rendered {target} with {len(out)} lines")

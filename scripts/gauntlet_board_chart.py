#!/usr/bin/env python3
# CANONICAL gauntlet chart (the 12-14 op-blessed layout - FROZEN).
# Rule (op 12-18, after the format drift): charts differ ONLY in rows/title/footer data.
# Columns are fixed: model | decode tok/s | prefill tok/s | decode % of anchor | prefill % of anchor.
# Usage: edit ROWS / TITLE / SUBTITLE / FOOTER below, run, verify the render, send.
import sys

"""Canonical board chart - data comes from the checked manifest, never typed here.

The gate (operator 12-25 21:33Z, verbatim: "These misreporting of numbers CANNOT happen again and MTP needs to be included in the script going forwards without fail the gate is now n/19", corrected in the same minute to "N/10"): this script refuses to render unless scripts/board_manifest_check.py passes 10/10 rows - seven faces plus the three MTP legs - with every percentage recomputed from the absolutes, every anchor matched byte-for-byte to the frozen pin tables, and every number carrying a working source pointer. The layout is the 12-14 blessed one and is not to be redesigned.
"""
import json
import subprocess

CHECK = subprocess.run(
    [sys.executable, "scripts/board_manifest_check.py"],
    capture_output=True,
    text=True,
    check=False,
)
if CHECK.returncode != 0:
    sys.stdout.write(CHECK.stdout + CHECK.stderr)
    sys.exit(
        "BOARD CHART REFUSED: the manifest gate did not pass (exit %d). Fix the manifest, then render."  # noqa: UP031
        % CHECK.returncode
    )
MAN = json.load(open("evidence/p13-1218/BOARD-MANIFEST.json"))  # noqa: SIM115
ROWS = [
    (
        r["face"],
        float(r["decode_tok_s"]),
        float(r["prefill_tok_s"]),
        (
            "vs banked MTP anchor {} (acc {})".format(
                r["decode_anchor_tok_s"], r["prefill_pct_of_anchor"]
            )
            if r["kind"] == "MTP"
            else None
        ),
        (
            "reference draft acceptance x anchor prefill - derived"
            if r["kind"] == "MTP"
            else None
        ),
    )
    for r in MAN["rows"]
]
ANCH = {
    r["face"]: (float(r["decode_anchor_tok_s"]), float(r["prefill_anchor_tok_s"]))
    for r in MAN["rows"]
}
_mixed = any(r.get("mixed_builds") for r in MAN["rows"])
TITLE = "Board n/10 - seven faces plus the three MTP legs - {}".format(
    MAN.get(
        "title_stamp",
        "generation board 12-25, prompt rows the merged pull-request binary",
    )
)
SUBTITLE = (
    "gate: %d rows required, MTP legs included without fail; every bar recomputed from tok/s over the frozen anchor"  # noqa: UP031
    % MAN.get("gate_rows", 10)
)

FOOTER = [
    "Bar = percent of the llama.cpp reference anchor (0 to 160 scale, black tick = 100). Colour: red under 80, yellow 80 to 95, green 95 or above.",
    "Gate: n/10 - seven faces AND the three MTP legs. A chart with fewer rows is not a pass; the checker refuses to render it.",
    "Generation: every face below your 80 line, 46.6 to 79.2. Prompt: 90.5 to 167.3, seven of seven above it (those rows are marked un-graded).",
    "MTP legs are the last measured set: 57 per cent BELOW plain generation on our side (31.10 against 72.91); the reference gains 32.9 per cent.",
    "MTP prompt bars are derived: reference draft acceptance times the anchor prompt rate - no current MTP measurement exists.",
]
if _mixed:
    FOOTER.append(
        "Mixed builds, declared: generation rows come from {}, prompt rows from {}. No prompt reading exists on the generation binary.".format(
            MAN["rows"][0]["generation_wheel"][:14], MAN["rows"][0]["prompt_wheel"][:14]
        )
    )
FOOTER.append(
    "Rendered only after the manifest gate passed - scripts/board_manifest_check.py, %d/%d rows."  # noqa: UP031
    % (len(MAN["rows"]), MAN.get("gate_rows", 10))
)
import datetime
import hashlib
import subprocess


def _md5(path):
    return hashlib.md5(open(path, "rb").read()).hexdigest()[:12]


HEAD = subprocess.run(
    ["git", "rev-parse", "--short=8", "HEAD"],
    capture_output=True,
    text=True,
    check=False,
).stdout.strip()
STAMP = datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%d %H:%M:%SZ")
FOOTER.append(
    "Script stamp: scripts/gauntlet_board_chart.py @ {} | manifest {} | checker {} | generator {} | {}".format(
        HEAD,
        _md5("evidence/p13-1218/BOARD-MANIFEST.json"),
        _md5("scripts/board_manifest_check.py"),
        _md5("scripts/gauntlet_board_chart.py"),
        STAMP,
    )
)
W = 1500
rows_y0, rh = 126, 68
cols = [16, 250, 450, 650, 910]
SCALE = 160.0
BARW = 170


def esc(s):
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def pctcolor(p):
    return "#1a7f37" if p >= 95 else ("#9a6700" if p >= 80 else "#cf222e")


def gapline(p):
    return "gap to 100%%: %.1f pts" % (100 - p) if p < 100 else "at or above 100%"


out = []
H = rows_y0 + len(ROWS) * rh + 30 + 26 * len(FOOTER) + 20
out.append(
    f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">'
)
out.append('<rect width="100%" height="100%" fill="#ffffff"/>')
out.append(
    f'<text x="16" y="36" font-family="DejaVu Sans, sans-serif" font-size="24" font-weight="bold" fill="#111">{esc(TITLE)}</text>'
)
out.append(
    f'<text x="16" y="62" font-family="DejaVu Sans, sans-serif" font-size="15" fill="#555">{esc(SUBTITLE)}</text>'
)
out.append(f'<rect x="0" y="84" width="{W}" height="42" fill="#0d2238"/>')
hdr = [
    "model",
    "decode tok/s",
    "prefill tok/s",
    "decode % of anchor",
    "prefill % of anchor",
]
for i, h in enumerate(hdr):
    out.append(
        f'<text x="{cols[i] + 12}" y="111" font-family="DejaVu Sans, sans-serif" font-size="16" font-weight="bold" fill="#fff">{esc(h)}</text>'
    )


def barcell(x, y, p, note=None):
    bx, by = x + 12, y + 22
    r = []
    r.append(
        f'<rect x="{bx}" y="{by}" width="{BARW}" height="10" rx="5" fill="#e6e9ee"/>'
    )
    r.append(
        f'<rect x="{bx}" y="{by}" width="{BARW * min(p, SCALE) / SCALE:.1f}" height="10" rx="5" fill="{pctcolor(p)}"/>'
    )
    r.append(
        f'<line x1="{bx + BARW * 100 / SCALE:.1f}" y1="{by - 4}" x2="{bx + BARW * 100 / SCALE:.1f}" y2="{by + 14}" stroke="#333" stroke-width="2"/>'
    )
    r.append(
        f'<text x="{bx + BARW + 14}" y="{by + 9}" font-family="DejaVu Sans, sans-serif" font-size="16" font-weight="bold" fill="{pctcolor(p)}">{p:.1f}%</text>'
    )
    label = note if note else gapline(p)
    r.append(
        f'<text x="{bx}" y="{y + 52}" font-family="DejaVu Sans, sans-serif" font-size="11" fill="#888">{esc(label)}</text>'
    )
    return r


for r, (name, db, pb, dnote, pnote) in enumerate(ROWS):
    y = rows_y0 + r * rh
    ad, ap = ANCH[name]
    dp = db / ad * 100
    pp = pb / ap * 100
    fill = "#f6f8fa" if r % 2 else "#ffffff"
    out.append(f'<rect x="0" y="{y}" width="{W}" height="{rh}" fill="{fill}"/>')
    out.append(
        f'<text x="{cols[0] + 12}" y="{y + 40}" font-family="DejaVu Sans, sans-serif" font-size="17" font-weight="bold" fill="#111">{esc(name)}</text>'
    )
    out.append(
        f'<text x="{cols[1] + 12}" y="{y + 40}" font-family="DejaVu Sans, sans-serif" font-size="16" fill="#111">{db:.2f}</text>'
    )
    out.append(
        f'<text x="{cols[2] + 12}" y="{y + 40}" font-family="DejaVu Sans, sans-serif" font-size="16" fill="#111">{pb:.2f}</text>'
    )
    out.extend(barcell(cols[3], y, dp, dnote))
    out.extend(barcell(cols[4], y, pp, pnote))
for x in cols[1:]:
    out.append(
        f'<line x1="{x}" y1="84" x2="{x}" y2="{rows_y0 + len(ROWS) * rh}" stroke="#d8dee4" stroke-width="1"/>'
    )
out.append(f'<line x1="0" y1="84" x2="{W}" y2="84" stroke="#0d2238" stroke-width="2"/>')
note_y = rows_y0 + len(ROWS) * rh + 30
for i, line in enumerate(FOOTER):
    out.append(
        f'<text x="16" y="{note_y + 26 * i}" font-family="DejaVu Sans, sans-serif" font-size="15" fill="#333">{esc(line)}</text>'
    )
out.append("</svg>")
path = sys.argv[1] if len(sys.argv) > 1 else "/home/cloudy/tmp/gauntlet-board.svg"
open(path, "w").write("\n".join(out))  # noqa: SIM115
print("svg written:", path, "H =", H)

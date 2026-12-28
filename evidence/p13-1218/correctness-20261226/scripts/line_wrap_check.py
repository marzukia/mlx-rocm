#!/usr/bin/env python3
"""Deterministic pre-webdrop line-wrap scan (issue #267, A1).

The fleet standing order (2026-10-31) bans hard-wrapped prose in operator-facing deliverables: one paragraph per line, no mid-sentence line breaks. The check line lived only in PR review briefs, so a direct webdrop deliverable bypassed it (the 2026-11-01 incident: a hand-wrapped <pre> block on a webdrop, caught only by an operator call-out). This script is the mechanical half of the delivery path: run it on any
document (markdown / text / html) BEFORE webdrop; a non-zero exit is
the finding.

Usage:
    python3 scripts/line_wrap_check.py <file-or-dir>...
    python3 scripts/line_wrap_check.py -          # stdin

A directory scans its *.md / *.markdown / *.txt / *.html / *.htm files
(recursively). Exit 0 = clean, 1 = violations found, 2 = usage / read
error.

The rule (deterministic, no inference): a hard-wrapped prose line pair is one line whose VISIBLE text (HTML tags stripped) is at least WRAP_MIN_LEN characters, followed immediately (no blank line between) by a prose line, where either (a) the first line ends with a lowercase letter or a comma and the continuation starts with a lowercase letter (a mid-sentence break — both halves mid-sentence), or (b) the first line ends a complete sentence (``.``, ``!`` or ``?``), the next line is INDENTED (leading whitespace — the t1106 shape: a paragraph hard-wrapped at a column width whose continuation is indented), and the continuation starts with an UPPERCASE letter (a sentence-boundary break: a plain unindented line after a sentence end is a paragraph break, not a wrap). The length floor keeps two short shell commands on adjacent lines ("npm install / npm run build") from reading as a wrap; a wrap at a column width (the incident shape) always clears it.

No region is exempt, per the 2026-11-01 no-exemption wording (the layout-is-content exemption is gone — the incident was a <pre> block the author misread as exempt, so wrapped prose inside <pre> is exactly what must fire). What IS exempt is CODE: the prose-signature filter skips a
line that carries a code signature (`;`, `=`, backtick, `{`, `}`, or a
leading `//` comment) — aligned layout and real code never trip the
scan, wrapped prose never carries a signature. MD5/SHA digest rows are also code/layout: adjacent hash-and-path rows are not prose wraps. Non-prose line shapes
(blank, markdown headings, table rows starting with |) never start or end a wrap pair. List-item markers (- * + N.) are stripped before the test so wrapped list text is still caught, while two separate single-line bullets never are (the continuation line carrying a list marker identifies it as a new list item, not a wrap tail — the 2026-11-06 pair false-positive fix, issue #556). An indented continuation WITHOUT a marker is still a wrap (the t1106 shape, never under-counted).

Stdlib only — runs on the host's system python3, no venv (same as the other deploy siblings).
"""

import os
import re
import sys

# A line shorter than this (visible chars, tags stripped) cannot start a
# wrap pair — the false-positive class it screens out is two short
# commands on adjacent lines; a column-width wrap (the incident) is 60+.
WRAP_MIN_LEN = 48

DOC_EXT = {".md", ".markdown", ".txt", ".html", ".htm"}


def is_doc_path(path: str) -> bool:
    """The 2026-11-03 wrap-scan scope predicate — ONE shared definition
    (the single source of truth, issue #397): the extension allowlist
    IS the whole file scope. The directory scan below, the machine wrap-gate's hit scan and reflow pass (deploy/fleet" + "work/wrapgate.py)
    all read THIS function, so the three cannot drift. Code of any kind (python docstrings/comments, .c, .toml, .hip, ...) is OUT of
    scope (the op 2026-11-03 scan-scope ruling, issue #289); the PR
    body is the one non-file scope (counted by its own consumer, fleet/wrapcheck.py). Deterministic: extension match only.
    """
    return os.path.splitext(path)[1].lower() in DOC_EXT


_TAG_RE = re.compile(r"<[^>]*>")
# Code signatures (the only remaining exemption, applied per line): any of
# these in the visible text, or a leading // comment, marks the line as
# code/layout, not prose.
_CODE_SIG = re.compile(r"[;=`{}]|^//")
_LIST_PREFIX_RE = re.compile(r"^\s*(?:[-*+]|\d+\.)\s+")
_TABLE_ROW_RE = re.compile(r"^\s*\|")
# MD5/SHA checksum rows are aligned layout, not prose.
_DIGEST_ROW_RE = re.compile(r"^\s*[0-9a-fA-F]{32,64}\s{2,}\S")
_HEADING_RE = re.compile(r"^\s{0,3}#{1,6}\s")


def _visible(line: str) -> str:
    """The line's visible text: tags stripped, whitespace runs collapsed.
    Deterministic."""
    s = _TAG_RE.sub(" ", line)
    return " ".join(s.split())


def _prose(line: str, min_len: int = 1) -> str | None:
    """The line's visible text when it is a prose candidate of at least
    min_len chars; None when the line is blank, a heading, a table or digest
    row, too short, or carries a code signature. The wrap's FIRST line needs
    WRAP_MIN_LEN (the command false-positive screen); its CONTINUATION
    may be short (a wrap's tail line is often a few words)."""
    if not line.strip():
        return None
    if (
        _HEADING_RE.match(line)
        or _TABLE_ROW_RE.match(line)
        or _DIGEST_ROW_RE.match(line)
    ):
        return None
    vis = _visible(_LIST_PREFIX_RE.sub("", line))
    if not vis or len(vis) < min_len or _CODE_SIG.search(vis):
        return None
    return vis


def _scan_text(text: str) -> list[tuple[int, str, str]]:
    """[(1-based line number, line tail, next line head)] of the wrap violations in one document's text."""
    hits: list[tuple[int, str, str]] = []
    lines = text.split("\n")
    for i, line in enumerate(lines):
        vis = _prose(line, WRAP_MIN_LEN)
        if vis is None:
            continue
        nxt = lines[i + 1] if i + 1 < len(lines) else None
        if nxt is None:
            continue
        if _LIST_PREFIX_RE.match(nxt):
            continue  # the continuation carries a list marker: a new item, not a wrap tail (issue #556)
        next_vis = _prose(nxt)
        if next_vis is None:
            continue  # blank / heading / table / code = not a wrap
        last = vis[-1]
        first = next_vis[0]
        if (last.islower() or last == ",") and first.islower():
            # mid-sentence break
            hits.append((i + 1, vis[-60:], next_vis[:60]))
        elif last in ".!?" and first.isupper() and nxt[:1].isspace():
            # sentence-boundary break (t1106 class — the indented continuation)
            hits.append((i + 1, vis[-60:], next_vis[:60]))
    return hits


def _scan_file(path: str) -> list[tuple[int, str, str]]:
    with open(path, encoding="utf-8", errors="replace") as fh:
        return _scan_text(fh.read())


def main(argv: list[str] | None = None) -> int:
    argv = argv if argv is not None else sys.argv[1:]
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__.split("\n\n")[1].strip(), file=sys.stderr)
        return 2
    targets: list[str] = []
    for a in argv:
        if a == "-":
            targets.append("-")
        elif os.path.isdir(a):
            for root, dirs, files in os.walk(a):
                dirs.sort()
                for f in sorted(files):
                    if is_doc_path(os.path.join(root, f)):
                        targets.append(os.path.join(root, f))
        else:
            targets.append(a)
    total = 0
    for t in targets:
        if t == "-":
            hits = _scan_text(sys.stdin.read())
        else:
            try:
                hits = _scan_file(t)
            except OSError as e:
                print(f"{t}: read error: {e}", file=sys.stderr)
                return 2
        for ln, tail, head in hits:
            print(f"{t}:{ln}: hard-wrapped prose: ...{tail!r} -> {head!r}...")
            total += 1
    return 1 if total else 0


if __name__ == "__main__":
    sys.exit(main())

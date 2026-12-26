#!/usr/bin/env python3
"""Independent proof that the engine diffs touch comment text only.

Strips C/C++ comments (tracking string/char literals) from both revisions of
each changed engine file and compares the remaining code byte for byte.
Exit 0 = code identical in every file; exit 1 = a non-comment change found.
"""

import subprocess
import sys

BASE = "origin/main"
HEAD = "origin/pr-22"
FILES = [
    "mlx/backend/rocm/allocator.cpp",
    "mlx/backend/rocm/event.hip",
    "mlx/backend/rocm/flash_attention_wmma.hip",
    "mlx/backend/rocm/quantized/qmm.hip",
]


def show(rev, path):
    return subprocess.run(
        ["git", "show", f"{rev}:{path}"],
        cwd="/srv/fleetwork/work/4476",
        check=True,
        stdout=subprocess.PIPE,
    ).stdout.decode()


def strip_comments(src):
    out = []
    i = 0
    n = len(src)
    state = "code"  # code, line, block, str, chr
    while i < n:
        c = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
        if state == "code":
            if c == "/" and nxt == "/":
                state = "line"
                i += 2
                continue
            if c == "/" and nxt == "*":
                state = "block"
                i += 2
                continue
            if c == '"':
                state = "str"
            elif c == "'":
                state = "chr"
            out.append(c)
            i += 1
        elif state == "line":
            if c == "\n":
                state = "code"
                out.append(c)
            i += 1
        elif state == "block":
            if c == "*" and nxt == "/":
                state = "code"
                i += 2
                continue
            if c == "\n":
                out.append(c)  # keep line structure
            i += 1
        else:  # str or chr
            out.append(c)
            if c == "\\" and i + 1 < n:
                out.append(src[i + 1])
                i += 2
                continue
            if (state == "str" and c == '"') or (state == "chr" and c == "'"):
                state = "code"
            i += 1
    return "\n".join(line.rstrip() for line in "".join(out).split("\n"))


fail = 0
for path in FILES:
    a, b = strip_comments(show(BASE, path)), strip_comments(show(HEAD, path))
    if a == b:
        print(f"CODE-IDENTICAL {path}")
    else:
        fail = 1
        print(f"CODE-CHANGED {path}")
        import difflib

        for line in list(
            difflib.unified_diff(a.split("\n"), b.split("\n"), lineterm="")
        )[2:20]:
            print("   " + line)
sys.exit(fail)

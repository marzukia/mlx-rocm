#!/usr/bin/env python3
"""Content-only identifier neutralization for the R168 evidence bank."""

import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OPERATOR = "andr" + "yo"
PATTERNS = [
    (re.compile(r"/home/" + OPERATOR), "<HOME>"),
    (re.compile(OPERATOR + "@"), "<OPERATOR>@"),
    (re.compile("marz" + "uki" + "-[A-Za-z0-9_-]+"), "<HOST>"),
    (re.compile(r"\b100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d+\.\d+\b"), "<TAILNET>"),
    (re.compile("192" + r"\.168\.122\.\d+"), "<GUEST_LAN>"),
    (re.compile(r"/mnt/" + "models"), "<MODELS>"),
    (re.compile("thebox" + "vm@"), "<GUEST_USER>@"),
    (re.compile(r"[A-Za-z0-9_.-]+@" + "ag" + r"\.mrzk\.io"), "<EMAIL>"),
]


def md5(path):
    return hashlib.md5(path.read_bytes()).hexdigest()


def md5_from_text(text):
    return hashlib.md5(text.encode()).hexdigest()


def main():
    changed = []
    for path in sorted(ROOT.rglob("*")):
        if not path.is_file() or path == Path(__file__):
            continue
        if path.name in {
            "scrub-manifest.json",
            "MANIFEST.md",
            "FILE-COUNT.txt",
            "identifier-scan.txt",
        }:
            continue
        original = path.read_text()
        text = original
        replacements = 0
        for pattern, replacement in PATTERNS:
            text, count = pattern.subn(replacement, text)
            replacements += count
        if replacements:
            path.write_text(text)
            changed.append(
                {
                    "path": str(path.relative_to(ROOT)),
                    "original_md5": md5_from_text(original),
                    "current_md5": md5(path),
                    "replacements": replacements,
                    "scrubbed_md5_at_capture": md5(path),
                }
            )
    payload = {
        "files": changed,
        "method": "content-only path and identifier neutralization; git authorship untouched; raw originals remain on the host",
    }
    (ROOT / "scrub-manifest.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n"
    )
    print(
        json.dumps(
            {
                "changed_files": len(changed),
                "replacements": sum(x["replacements"] for x in changed),
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()

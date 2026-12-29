#!/usr/bin/env python3
"""Content-only identifier neutralization for the R40e evidence bank."""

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
    (re.compile(r"[A-Za-z0-9_.-]+\." + "junk" + "yard" + r"\.sh"), "<PERSONAL_DOMAIN>"),
    (re.compile(r"\b" + OPERATOR + r"\b", re.IGNORECASE), "<OPERATOR>"),
]
SKIP = {
    "capture-md5sums.txt",
    "scrub-manifest.json",
    "MANIFEST.md",
    "FILE-COUNT.txt",
    "MD5SUMS",
    "path-scan.json",
    "line-wrap.json",
}


def md5_bytes(data):
    return hashlib.md5(data).hexdigest()


def main():
    changed = []
    for path in sorted(ROOT.rglob("*")):
        if not path.is_file() or path == Path(__file__) or path.suffix == ".npy":
            continue
        if path.name in SKIP:
            continue
        original_bytes = path.read_bytes()
        original = original_bytes.decode("utf-8", errors="replace")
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
                    "original_md5": md5_bytes(original_bytes),
                    "current_md5": hashlib.md5(path.read_bytes()).hexdigest(),
                    "replacements": replacements,
                }
            )
    payload = {
        "files": changed,
        "method": "content-only path and identifier neutralization; git authorship untouched; raw originals remain on the host",
        "binary_files_untouched": sorted(
            str(path.relative_to(ROOT)) for path in ROOT.rglob("*.npy")
        ),
    }
    (ROOT / "scrub-manifest.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n"
    )
    print(
        json.dumps(
            {
                "changed_files": len(changed),
                "replacements": sum(item["replacements"] for item in changed),
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Neutralize fleet identifiers inside a bank before its metadata is written."""

import hashlib
import json
import re
import sys
from pathlib import Path

OPERATOR = "andr" + "yo"
HOST = "marz" + "uki"
DOMAIN = "junk" + "yard\\.sh"
EMAIL_DOMAIN = "ag" + ".mrzk" + ".io"
PATTERNS = {
    "hostname": re.compile(HOST + r"-[A-Za-z0-9_-]+", re.IGNORECASE),
    "tailnet": re.compile(r"\b100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d+\.\d+\b"),
    "operator": re.compile(OPERATOR, re.IGNORECASE),
    "operator_home": re.compile("/home/" + OPERATOR),
    "guest_user": re.compile("the" + "box" + "vm@"),
    "guest_lan": re.compile(r"192\.168\.122\.\d+"),
    "box_lan": re.compile(r"192\.168\.1\.\d+\b"),
    "guest_models": re.compile("/mnt/" + "models"),
    "personal_domain": re.compile(DOMAIN, re.IGNORECASE),
    "personal_email": re.compile(r"[A-Za-z0-9_.-]+@" + EMAIL_DOMAIN),
}
METADATA = {
    "MD5SUMS",
    "FILE-COUNT.txt",
    "MANIFEST.md",
    "finalize.log",
    "scrub-manifest.json",
}
REPLACEMENTS = (
    (re.compile("/home/" + OPERATOR), "<HOME>"),
    (re.compile(HOST + r"-[A-Za-z0-9_-]+", re.IGNORECASE), "<HOST>"),
    (PATTERNS["tailnet"], "<TAILNET>"),
    (PATTERNS["operator"], "<OPERATOR>"),
    (PATTERNS["guest_user"], "<GUEST_USER>@"),
    (PATTERNS["guest_lan"], "<GUEST_LAN>"),
    (PATTERNS["box_lan"], "<BOX_LAN>"),
    (PATTERNS["guest_models"], "<MODELS>"),
    (PATTERNS["personal_domain"], "<DOMAIN>"),
    (PATTERNS["personal_email"], "<EMAIL>"),
)


def md5_file(path):
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def scan_bank(root):
    classes = {}
    files = [
        path for path in root.rglob("*") if path.is_file() and path.name not in METADATA
    ]
    for path in files:
        relative = path.relative_to(root).as_posix()
        text = path.read_text(errors="replace")
        for name, pattern in PATTERNS.items():
            hits = len(pattern.findall(relative)) + len(pattern.findall(text))
            if hits:
                item = classes.setdefault(name, {"occurrences": 0, "files": set()})
                item["occurrences"] += hits
                item["files"].add(relative)
    result = {
        name: {"occurrences": item["occurrences"], "files": sorted(item["files"])}
        for name, item in classes.items()
    }
    return {
        "occurrences": sum(item["occurrences"] for item in result.values()),
        "files": len({name for item in result.values() for name in item["files"]}),
        "classes": result,
    }


def scrub_bank(root):
    root = Path(root)
    changes = []
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.name in METADATA:
            continue
        before = path.read_text(errors="replace")
        after = before
        replacements = 0
        for pattern, replacement in REPLACEMENTS:
            after, count = pattern.subn(replacement, after)
            replacements += count
        if after != before:
            changes.append(
                {
                    "path": path.relative_to(root).as_posix(),
                    "before_md5": md5_file(path),
                    "replacements": replacements,
                }
            )
            path.write_text(after)
    tree_scope = scan_bank(root)
    manifest = {"changes": changes, "tree_scope": tree_scope}
    (root / "scrub-manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    )
    return manifest


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: bank_scrub.py BANK_ROOT")
    print(json.dumps(scrub_bank(sys.argv[1]), indent=2, sort_keys=True))

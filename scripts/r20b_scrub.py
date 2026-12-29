#!/usr/bin/env python3
"""Content-only identifier neutralization for the R20b evidence bank."""

import argparse
import hashlib
import json
import re
from pathlib import Path

OPERATOR = "andr" + "yo"
HOST = "marz" + "uki"
DOMAIN = "junk" + "yard\\.sh"
EMAIL_DOMAIN = "ag" + ".mrzk" + ".io"


def md5_bytes(data):
    return hashlib.md5(data).hexdigest()


def md5_file(path):
    return md5_bytes(path.read_bytes())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root")
    args = parser.parse_args()
    root = Path(args.root)
    patterns = [
        (re.compile(r"/home/" + OPERATOR), "<HOME>"),
        (re.compile(HOST + r"-[A-Za-z0-9_-]+", re.IGNORECASE), "<HOST>"),
        (
            re.compile(r"\b100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d+\.\d+\b"),
            "<TAILNET>",
        ),
        (re.compile(OPERATOR, re.IGNORECASE), "<OPERATOR>"),
        (re.compile("thebox" + "vm@"), "<GUEST_USER>@"),
        (re.compile(r"192\.168\.122\.\d+"), "<GUEST_LAN>"),
        (re.compile(r"192\.168\.1\.\d+\b"), "<BOX_LAN>"),
        (re.compile(r"/mnt/" + "models"), "<MODELS>"),
        (re.compile(DOMAIN, re.IGNORECASE), "<DOMAIN>"),
        (
            re.compile(r"[A-Za-z0-9_.-]+@" + EMAIL_DOMAIN),
            "<EMAIL>",
        ),
    ]
    renames = []
    directories = sorted(
        (p for p in root.rglob("*") if p.is_dir()),
        key=lambda p: len(p.parts),
        reverse=True,
    )
    for path in directories:
        if re.fullmatch(HOST + r"-[A-Za-z0-9_-]+", path.name, re.IGNORECASE):
            destination = path.with_name("node-a")
            if destination.exists():
                raise RuntimeError(f"rename destination exists: {destination}")
            path.rename(destination)
            renames.append(
                {
                    "from": re.sub(
                        HOST + r"-[A-Za-z0-9_-]+",
                        "<HOST>",
                        str(path.relative_to(root)),
                        flags=re.IGNORECASE,
                    ),
                    "to": str(destination.relative_to(root)),
                }
            )
    changed = []
    skipped_binary = 0
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.name in {
            "scrub-manifest.json",
            "MANIFEST.md",
            "FILE-COUNT.txt",
            "MD5SUMS",
            "path-scan.json",
        }:
            continue
        raw = path.read_bytes()
        try:
            original = raw.decode("utf-8")
        except UnicodeDecodeError:
            skipped_binary += 1
            continue
        text = original
        replacements = 0
        for pattern, replacement in patterns:
            text, count = pattern.subn(replacement, text)
            replacements += count
        if replacements:
            path.write_text(text)
            changed.append(
                {
                    "path": str(path.relative_to(root)),
                    "original_md5": md5_bytes(raw),
                    "current_md5": md5_file(path),
                    "replacements": replacements,
                    "scrubbed_md5_at_capture": md5_file(path),
                }
            )
    payload = {
        "files": changed,
        "path_renames": renames,
        "binary_files_skipped": skipped_binary,
        "method": "content-only path and identifier neutralization; git authorship untouched; raw originals remain on the host",
    }
    (root / "scrub-manifest.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n"
    )
    print(
        json.dumps(
            {
                "changed_files": len(changed),
                "replacements": sum(item["replacements"] for item in changed),
                "path_renames": len(renames),
                "binary_files_skipped": skipped_binary,
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()

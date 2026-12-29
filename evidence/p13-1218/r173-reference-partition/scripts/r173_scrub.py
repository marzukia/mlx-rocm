#!/usr/bin/env python3
"""Content-only identifier neutralization for the R173 evidence bank."""

import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OPERATOR = "andr" + "yo"
AGENT = "jim" + "my"
PATTERNS = [
    (re.compile(r"/home/" + OPERATOR), "<HOME>"),
    (re.compile(r"/home/" + AGENT), "<AGENT_HOME>"),
    (re.compile(OPERATOR + "@"), "<OPERATOR>@"),
    (re.compile("marz" + "uki" + "-[A-Za-z0-9_-]+"), "<HOST>"),
    (re.compile(r"\b100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d+\.\d+\b"), "<TAILNET>"),
    (re.compile("192" + r"\.168\.122\.\d+"), "<GUEST_LAN>"),
    (re.compile(r"/mnt/" + "models"), "<GUEST_MODELS>"),
    (re.compile("thebox" + "vm@"), "<GUEST_USER>@"),
    (re.compile(r"[A-Za-z0-9_.-]+@" + "ag" + r"\.mrzk\.io"), "<EMAIL>"),
    (re.compile(r"[A-Za-z0-9_.-]+\." + "junk" + "yard" + r"\.sh"), "<PERSONAL_DOMAIN>"),
    (re.compile(r"\b" + OPERATOR + r"\b", re.IGNORECASE), "<OPERATOR>"),
    (re.compile(r"\b" + AGENT + r"\b", re.IGNORECASE), "<AGENT>"),
]
SKIP = {
    "scrub-manifest.json",
    "MANIFEST.md",
    "FILE-COUNT.txt",
    "MD5SUMS",
    "path-scan.json",
    "line-wrap.json",
}


def md5_bytes(data):
    return hashlib.md5(data).hexdigest()


def neutralize(relative):
    text = relative.as_posix()
    for pattern, replacement in PATTERNS:
        text = pattern.sub(replacement, text)
    return Path(text)


def main():
    changed = []
    for path in sorted(ROOT.rglob("*")):
        if not path.is_file() or path.name in SKIP or path.suffix == ".npy":
            continue
        original_bytes = path.read_bytes()
        text = original_bytes.decode("utf-8", errors="replace")
        updated = text
        replacements = 0
        for pattern, replacement in PATTERNS:
            updated, count = pattern.subn(replacement, updated)
            replacements += count
        if replacements:
            path.write_text(updated)
            changed.append(
                {
                    "path": path.relative_to(ROOT).as_posix(),
                    "original_md5": md5_bytes(original_bytes),
                    "current_md5": md5_bytes(path.read_bytes()),
                    "replacements": replacements,
                }
            )

    path_renames = []
    directories = sorted(
        (p for p in ROOT.rglob("*") if p.is_dir()), key=lambda p: len(p.parts)
    )
    for path in directories:
        if not path.exists():
            continue
        relative = path.relative_to(ROOT)
        updated = neutralize(relative)
        if updated != relative:
            target = ROOT / updated
            target.parent.mkdir(parents=True, exist_ok=True)
            path.rename(target)
            path_renames.append(
                {
                    "original_path": neutralize(relative).as_posix(),
                    "current_path": updated.as_posix(),
                }
            )
    for path in sorted(
        (p for p in ROOT.rglob("*") if p.is_file()),
        key=lambda p: len(p.parts),
        reverse=True,
    ):
        if not path.exists() or path.name in SKIP:
            continue
        relative = path.relative_to(ROOT)
        updated = neutralize(relative)
        if updated != relative:
            target = ROOT / updated
            target.parent.mkdir(parents=True, exist_ok=True)
            original_md5 = md5_bytes(path.read_bytes())
            path.rename(target)
            path_renames.append(
                {
                    "original_path": neutralize(relative).as_posix(),
                    "current_path": updated.as_posix(),
                    "original_md5": original_md5,
                    "current_md5": md5_bytes(target.read_bytes()),
                }
            )

    payload = {
        "files": changed,
        "path_renames": path_renames,
        "method": "content-only path and identifier neutralization; git authorship untouched; raw originals remain outside the tracked tree",
        "binary_files_untouched": sorted(
            str(path.relative_to(ROOT)) for path in ROOT.rglob("*.npy")
        ),
        "raw_original_location": "/tmp/r173-raw",
    }
    (ROOT / "scrub-manifest.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n"
    )
    print(
        json.dumps(
            {
                "changed_files": len(changed),
                "replacements": sum(item["replacements"] for item in changed),
                "path_renames": len(path_renames),
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Scan evidence contents and relative paths for fleet identifiers."""

import argparse
import json
import re
import sys
from pathlib import Path

OPERATOR = "andr" + "yo"
PATTERNS = {
    "hostname": re.compile("marz" + "uki-[A-Za-z0-9_-]+", re.IGNORECASE),
    "tailnet": re.compile(r"\b100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d+\.\d+\b"),
    "operator": re.compile(OPERATOR, re.IGNORECASE),
    "operator_home": re.compile("/home/" + OPERATOR),
    "guest_user": re.compile("thebox" + "vm@"),
    "guest_lan": re.compile(r"192\.168\.122\.\d+"),
    "box_lan": re.compile(r"192\.168\.1\.\d+\b"),
    "guest_models": re.compile(r"/mnt/" + "models"),
    "personal_domain": re.compile("junk" + "yard\\.sh", re.IGNORECASE),
    "personal_email": re.compile(r"[A-Za-z0-9_.-]+@ag\.mrzk\.io"),
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("roots", nargs="+")
    parser.add_argument("--output")
    args = parser.parse_args()
    result = {
        "scope": "relative paths + file contents",
        "roots": args.roots,
        "classes": {},
    }
    total = 0
    for root_name in args.roots:
        root = Path(root_name)
        files = [path for path in root.rglob("*") if path.is_file()]
        for name, pattern in PATTERNS.items():
            item = result["classes"].setdefault(
                name, {"content_occurrences": 0, "path_occurrences": 0, "files": set()}
            )
            for path in files:
                relative = str(path.relative_to(root))
                path_hits = len(pattern.findall(relative))
                content_hits = len(pattern.findall(path.read_text(errors="replace")))
                if path_hits or content_hits:
                    item["files"].add(relative)
                item["path_occurrences"] += path_hits
                item["content_occurrences"] += content_hits
    for item in result["classes"].values():
        item["files"] = sorted(item["files"])
        item["total_occurrences"] = (
            item["content_occurrences"] + item["path_occurrences"]
        )
        total += item["total_occurrences"]
    result["total_occurrences"] = total
    result["verdict"] = "PASS" if total == 0 else "FAIL"
    text = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.output:
        Path(args.output).write_text(text)
    print(text, end="")
    return 0 if total == 0 else 1


if __name__ == "__main__":
    sys.exit(main())

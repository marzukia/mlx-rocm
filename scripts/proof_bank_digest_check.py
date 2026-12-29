#!/usr/bin/env python3
"""Check that each cited proof bank carries the body sentence's library digest."""

import argparse
import json
import re
import sys
from pathlib import Path

DIGEST = re.compile(r"[0-9a-f]{32}")


def bank_digests(root, bank):
    bank = bank.rstrip("/")
    digests = set()
    dry = root / bank / "DRY.log"
    if dry.is_file():
        digests.update(
            re.findall(r"wheel_md5=([0-9a-f]{32})", dry.read_text(errors="replace"))
        )
    provenance = root / bank / "provenance.json"
    if provenance.is_file():
        data = json.loads(provenance.read_text())
        digests.update(
            value for key, value in data.items() if key.endswith("wheel_md5")
        )
    for result in (root / bank).rglob("*-unprofiled.json"):
        try:
            data = json.loads(result.read_text())
        except (OSError, ValueError):
            continue
        if data.get("wheel_so_md5"):
            digests.add(data["wheel_so_md5"])
    return digests


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("body", type=Path)
    parser.add_argument("banks", nargs="+")
    args = parser.parse_args()
    root = args.root.resolve()
    lines = args.body.read_text().splitlines()
    failed = False
    for bank in args.banks:
        normalized = bank.rstrip("/")
        cited = [
            line
            for line in lines
            if normalized in line and re.search(r"library [0-9a-f]{32}", line)
        ]
        if not cited:
            print(f"FAIL {normalized}: library-bearing citation absent")
            failed = True
            continue
        match = re.search(r"library ([0-9a-f]{32})", cited[0])
        if not match:
            print(f"FAIL {normalized}: library digest absent from citation")
            failed = True
            continue
        expected = match.group(1)
        actual = bank_digests(root, normalized)
        if expected not in actual:
            print(f"FAIL {normalized}: expected {expected}, found {sorted(actual)}")
            failed = True
            continue
        print(f"PASS {normalized} library={expected}")
    print("PROOF_BANK_DIGEST_CHECK=" + ("FAIL" if failed else "PASS"))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

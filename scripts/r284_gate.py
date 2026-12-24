#!/usr/bin/env python3
"""Dry-mode adapter for the canonical runner publication gate.

The finalizer calls evaluate() before it writes terminal.md. The command-line
interface reads supplied JSON and terminal text and never starts a measurement
process.
"""

import argparse
import json
import sys
from pathlib import Path

import graded_numbers_check as canonical


def evaluate(analysis, terminal_text):
    """Return named publication failures; an empty list means PASS."""
    return canonical.publication_failures(analysis, terminal_text)


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--analysis", required=True)
    parser.add_argument("--terminal", required=True)
    parser.add_argument("--dry", action="store_true")
    args = parser.parse_args(argv)
    analysis = json.loads(Path(args.analysis).read_text())
    terminal_text = Path(args.terminal).read_text()
    failures = evaluate(analysis, terminal_text)
    payload = {
        "dry": bool(args.dry),
        "gate_read": "UNRESOLVED" if failures else "PASS",
        "failures": failures,
    }
    print(json.dumps(payload, sort_keys=True))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())

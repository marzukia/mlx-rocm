#!/usr/bin/env python3
"""Require a route record in the arm's own log or trace, never its summary."""

import argparse
import csv
import json
import sys
from pathlib import Path


def read_env(path):
    values = {}
    for line in Path(path).read_text(errors="replace").splitlines():
        if "=" in line and not line.lstrip().startswith("#"):
            key, value = line.split("=", 1)
            values[key] = value
    return values


def count_trace(path, needle):
    count = 0
    with Path(path).open(newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or "Kernel_Name" not in reader.fieldnames:
            raise ValueError(f"Kernel_Name header missing in {path}")
        for row in reader:
            count += needle in (row.get("Kernel_Name") or "")
    return count


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm-log", required=True)
    parser.add_argument("--arm-trace", action="append", default=[])
    parser.add_argument("--arm-env")
    parser.add_argument("--flag")
    parser.add_argument("--flag-value")
    parser.add_argument("--require-route", required=True)
    parser.add_argument("--output")
    args = parser.parse_args()

    log_path = Path(args.arm_log)
    log_text = log_path.read_text(errors="replace")
    log_records = log_text.count(args.require_route)
    trace_records = sum(
        count_trace(path, args.require_route) for path in args.arm_trace
    )
    flag_ok = None
    reason = "ROUTE_RECORD_ABSENT"
    if args.arm_env:
        values = read_env(args.arm_env)
        flag_ok = values.get(args.flag) == args.flag_value
        if not flag_ok:
            reason = "FLAG_MISMATCH"
    present = log_records > 0 or trace_records > 0
    passed = present and flag_ok is not False
    if present and flag_ok is not False:
        reason = "ROUTE_RECORD_PRESENT"
    payload = {
        "arm_log": str(log_path),
        "arm_traces": args.arm_trace,
        "runner_summary_used": False,
        "require_route": args.require_route,
        "log_route_records": log_records,
        "trace_kernel_records": trace_records,
        "flag_check": (
            {"flag": args.flag, "expected": args.flag_value, "match": flag_ok}
            if args.arm_env
            else None
        ),
        "route_present": present,
        "verdict": "PASS" if passed else "FAIL",
        "reason": reason,
    }
    text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    if args.output:
        Path(args.output).write_text(text)
    print(text, end="")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())

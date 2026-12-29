#!/usr/bin/env python3
"""Apply Cloudy's R144 strict-sweep gate to an existing comparison."""

import json
import sys
from pathlib import Path

CONTROLS = {"d32", "d96", "rows32"}


def main():
    if len(sys.argv) != 3:
        raise SystemExit("usage: r144_gate.py ANALYSIS_JSON GATE_JSON")
    source, destination = Path(sys.argv[1]), Path(sys.argv[2])
    payload = json.loads(source.read_text())
    rows = []
    for item in payload["cases"]:
        name = item["case"]
        difference = item["difference"]
        rows.append(
            {
                "case": name,
                "class": "control" if name in CONTROLS else "launched",
                "bitwise_equal": difference["bitwise_equal"],
                "max_abs": difference["max_abs"],
                "entries_above_1e-3": difference["entries_above_1e-3"],
            }
        )
    launched = [row for row in rows if row["class"] == "launched"]
    controls = [row for row in rows if row["class"] == "control"]
    launched_pass = sum(row["bitwise_equal"] for row in launched)
    control_pass = sum(row["bitwise_equal"] for row in controls)
    result = {
        "wheel_md5_control": payload["wheel_md5_control"],
        "wheel_md5_candidate": payload["wheel_md5_candidate"],
        "same_wheel": payload["same_wheel"],
        "all_input_digests_match": payload["all_input_digests_match"],
        "harness_case_count": len(rows),
        "launched_case_count": len(launched),
        "launched_bitwise_pass_count": launched_pass,
        "launched_bitwise_fail_count": len(launched) - launched_pass,
        "control_case_count": len(controls),
        "control_bitwise_pass_count": control_pass,
        "control_bitwise_fail_count": len(controls) - control_pass,
        "cases": rows,
    }
    result["strict_sweep_pass"] = bool(
        result["same_wheel"]
        and result["all_input_digests_match"]
        and len(launched) == 8
        and launched_pass == 8
        and len(controls) == 3
        and control_pass == 3
    )
    result["note"] = (
        "Eight launched cases and three named controls; no harness count is changed to fit a verdict."
    )
    destination.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(
        "R144-STRICT-SWEEP "
        + json.dumps(
            {
                key: result[key]
                for key in (
                    "strict_sweep_pass",
                    "launched_case_count",
                    "launched_bitwise_pass_count",
                    "launched_bitwise_fail_count",
                    "control_bitwise_pass_count",
                    "control_bitwise_fail_count",
                    "same_wheel",
                    "all_input_digests_match",
                )
            },
            sort_keys=True,
        )
    )
    return 0 if result["strict_sweep_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

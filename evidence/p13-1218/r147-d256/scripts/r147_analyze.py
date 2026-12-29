#!/usr/bin/env python3
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
expected_md5 = sys.argv[2]
analysis = json.loads((root / "analysis.json").read_text())
row_summary = json.loads((root / "row-profile" / "summary.json").read_text())
if len(analysis.get("cases", [])) != 1 or analysis["cases"][0]["case"] != "d256":
    raise RuntimeError("R147 comparison must contain exactly one d256 case")
if len(row_summary.get("cases", [])) != 1 or row_summary["cases"][0]["case"] != "d256":
    raise RuntimeError("R147 row profile must contain exactly one d256 case")
case = analysis["cases"][0]
row = row_summary["cases"][0]
if not analysis.get("same_wheel") or not analysis.get("all_input_digests_match"):
    raise RuntimeError("R147 provenance gate failed")
if (
    analysis.get("wheel_md5_control") != expected_md5
    or analysis.get("wheel_md5_candidate") != expected_md5
):
    raise RuntimeError("R147 wheel mismatch")
logs = {}
occupancy = []
route = {}
for flag in (0, 1):
    log_path = root / f"flag{flag}.log"
    lines = log_path.read_text(errors="replace").splitlines()
    logs[flag] = lines
    selected = [
        line for line in lines if "[wmma-layout]" in line or "[rescale-batch]" in line
    ]
    occupancy.extend(selected)
    meta = json.loads((root / f"flag{flag}" / "d256.json").read_text())
    route[str(flag)] = {
        "flag_value": meta["flag_value"],
        "route_counters": meta["route_counters"],
        "layout_line_count": sum(
            "[wmma-layout] dynamic_smem=" in line for line in lines
        ),
        "occupancy_line_count": sum(
            "[wmma-layout] blocks_per_CU=" in line for line in lines
        ),
        "rescale_batch_line_count": sum("[rescale-batch]" in line for line in lines),
        "sweep_arm_line_count": sum("R147-SWEEP-ARM" in line for line in lines),
    }
(root / "occupancy.txt").write_text("\n".join(occupancy) + "\n")
bitwise = case["difference"]["bitwise_equal"]
read = (
    "REOPEN_EXACTNESS_FLOAT32_P_NEXT"
    if bitwise
    else "SECOND_BUILT_NEGATIVE_MEMBER_PARKED"
)
gate = {
    "case": "d256",
    "wheel_md5": expected_md5,
    "same_wheel": analysis["same_wheel"],
    "input_digest_match": analysis["all_input_digests_match"],
    "bitwise_equal": bitwise,
    "difference": case["difference"],
    "row_profile": row,
    "route": route,
    "occupancy_lines": occupancy,
    "pre_registered_read": read,
    "built_negative": not bitwise,
    "family_status": "PARKED-OPEN",
    "unbuilt_members": [
        "float32-P staging build",
        "GPU re-tile that reproduces shipped summation order",
    ],
}
(root / "gate.json").write_text(json.dumps(gate, indent=2, sort_keys=True) + "\n")
lines = [
    "# R147 terminal",
    "",
    f"STATUS: {read}; FAMILY_STATUS=PARKED-OPEN; BUILD=false; PRODUCT_CHANGE=NONE.",
    f"PROVENANCE: wheel_md5={expected_md5}; source_head=89b39a4b1fb1fa91523c153d5bbca00fe922ff36; flag0_rc=0; flag1_rc=0; case=d256.",
    f"BITWISE: case=d256 bitwise_equal={str(bitwise).lower()} max_abs={case['difference']['max_abs']} entries_above_1e-3={case['difference']['entries_above_1e-3']} total_entries={case['difference']['total_entries']}.",
    f"ROW_PROFILE: differing_entries={row['differing_entries']} entries_above_1e-3={row['entries_above_1e-3']} max_residual={row['max_residual']} rows_below_32={row['rows_below_32']} rows_32_plus={row['rows_32_plus']} read={row['read']}.",
    "ROUTE_COUNTERS: " + json.dumps(route, sort_keys=True),
    "OCCUPANCY:",
]
lines.extend(occupancy)
lines.extend(
    [
        f"PRE_REGISTERED_READ: {read}; built_negative={str(not bitwise).lower()}; family_status=PARKED-OPEN.",
        "UNBUILT_MEMBERS: float32-P staging build; GPU re-tile that reproduces shipped summation order.",
        "SCOPE: build=false product_change=NONE vllm=UNTOUCHED pr=NONE merge=NONE.",
    ]
)
(root / "terminal.md").write_text("\n".join(lines) + "\n")
for line in lines:
    if line and not line.startswith("#"):
        print(line, flush=True)

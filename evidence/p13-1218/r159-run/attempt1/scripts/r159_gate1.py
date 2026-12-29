#!/usr/bin/env python3
import csv
import json
import re
import sys
from pathlib import Path

log_path = Path(sys.argv[1])
trace_root = Path(sys.argv[2])
out_path = Path(sys.argv[3])
text = log_path.read_text(errors="replace")
pattern = re.compile(
    r"\[wmma-layout\] blocks_per_CU=(\d+).*?dynamic_smem=(\d+).*?registers=(\d+)"
)
occupancy = []
for match in pattern.finditer(text):
    blocks, dynamic, registers = map(int, match.groups())
    if dynamic == 16384:
        occupancy.append(
            {"blocks_per_cu": blocks, "dynamic_smem": dynamic, "registers": registers}
        )
errors = []
if not occupancy:
    errors.append("NO_D128_OCCUPANCY_RECORD_WITH_REGISTERS")
for record in occupancy:
    if record["blocks_per_cu"] != 4:
        errors.append(f"BLOCKS_PER_CU_{record['blocks_per_cu']}_NE_4")
    if record["registers"] > 128:
        errors.append(f"REGISTERS_{record['registers']}_GT_128")
trace_rows = []
for path in sorted(trace_root.rglob("*_kernel_trace.csv")):
    with path.open(errors="replace", newline="") as handle:
        for row in csv.DictReader(handle):
            if row.get("Kind") == "KERNEL_DISPATCH" and "kernel_sdpa_flash_wmma" in (
                row.get("Kernel_Name") or ""
            ):
                trace_rows.append(
                    {
                        "kernel": row.get("Kernel_Name", ""),
                        "vgpr": int(row.get("VGPR_Count") or 0),
                        "scratch": int(row.get("Scratch_Size") or 0),
                        "lds": int(row.get("LDS_Block_Size") or 0),
                    }
                )
if not trace_rows:
    errors.append("NO_WMMA_TRACE_ROWS")
for row in trace_rows:
    if row["scratch"] != 0:
        errors.append(f"REGISTER_SPILL_SCRATCH_{row['scratch']}")
    if row["vgpr"] > 128:
        errors.append(f"TRACE_VGPR_{row['vgpr']}_GT_128")
result = {
    "status": "PASS" if not errors else "FAIL",
    "errors": sorted(set(errors)),
    "occupancy_records": occupancy,
    "wmma_trace_rows": len(trace_rows),
    "max_trace_vgpr": max((row["vgpr"] for row in trace_rows), default=None),
    "max_trace_scratch": max((row["scratch"] for row in trace_rows), default=None),
    "trace_lds_values": sorted({row["lds"] for row in trace_rows}),
}
out_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
for record in occupancy:
    print(
        f"R159-GATE1-OCCUPANCY blocks_per_cu={record['blocks_per_cu']} dynamic_smem={record['dynamic_smem']} registers={record['registers']}"
    )
print(
    f"R159-GATE1 status={result['status']} errors={json.dumps(result['errors'], sort_keys=True)}"
)
raise SystemExit(0 if not errors else 1)

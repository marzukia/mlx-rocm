#!/usr/bin/env python3
import importlib.util
import json
import sys
from pathlib import Path

spec = importlib.util.spec_from_file_location("analyzer", sys.argv[2])
a = importlib.util.module_from_spec(spec)
spec.loader.exec_module(a)
root = Path(sys.argv[1])
for name in ("shipped", "candidate"):
    payload = json.loads((root / "results" / f"{name}.json").read_text())
    trace = next((root / "traces" / name).rglob("*_kernel_trace.csv"))
    rows = [
        r
        for r in a.trace_rows(trace)
        if "kernel_sdpa_flash_wmma" in (r.get("Kernel_Name") or "")
    ]
    segments = a.log_segments(root / "logs" / f"{name}.log")
    print(name)
    for record in payload["reps"]:
        if record.get("cold"):
            continue
        rep = record["rep"]
        selected = [
            r
            for r in rows
            if record["start_ns"] <= int(r["Start_Timestamp"]) <= record["end_ns"]
        ]
        threads = {int(r["Workgroup_Size_X"]) for r in selected}
        if len(threads) != 1:
            print("rep", rep, "thread_values", threads)
            continue
        threads = threads.pop()
        vectors, incomplete, shapes = a.phase_vectors(segments[rep])
        groups = [vectors[i : i + threads] for i in range(0, len(vectors), threads)]
        mixed = []
        for index, group in enumerate(groups):
            phases = [
                phase for phase in range(10) if len({row[phase] for row in group}) > 1
            ]
            if phases:
                mixed.append((index, phases, group))
        print(
            "rep",
            rep,
            "vectors",
            len(vectors),
            "incomplete",
            incomplete,
            "groups",
            len(groups),
            "mixed_groups",
            len(mixed),
        )
        for index, phases, group in mixed[:2]:
            print(" group", index, "phases", phases)
            for row in group[:3]:
                print("  ", row)

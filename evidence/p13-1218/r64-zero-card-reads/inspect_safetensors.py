#!/usr/bin/env python3
import json
import struct
import sys
from collections import Counter
from pathlib import Path

path = Path(sys.argv[1])
with path.open("rb") as handle:
    header_size = struct.unpack("<Q", handle.read(8))[0]
    header = json.loads(handle.read(header_size))
metadata = header.get("__metadata__", {})
tensors = {name: value for name, value in header.items() if name != "__metadata__"}
dtypes = Counter(value["dtype"] for value in tensors.values())
rows = []
for name, value in tensors.items():
    shape = value["shape"]
    elements = 1
    for dimension in shape:
        elements *= dimension
    start, end = value["data_offsets"]
    packed_bytes = end - start
    if value["dtype"] == "U32":
        full_width_bytes = packed_bytes * 4
    elif value["dtype"] == "F16":
        full_width_bytes = packed_bytes
    else:
        full_width_bytes = elements * 2
    rows.append(
        {
            "name": name,
            "dtype": value["dtype"],
            "shape": shape,
            "elements": elements,
            "packed_bytes": packed_bytes,
            "full_width_bytes": full_width_bytes,
        }
    )
rows.sort(key=lambda row: row["full_width_bytes"], reverse=True)
result = {
    "file": str(path),
    "file_bytes": path.stat().st_size,
    "metadata": metadata,
    "tensor_count": len(tensors),
    "dtypes": dict(dtypes),
    "largest_tensors": rows[:30],
    "full_width_bytes_by_dtype": {
        dtype: sum(row["full_width_bytes"] for row in rows if row["dtype"] == dtype)
        for dtype in dtypes
    },
}
print(json.dumps(result, indent=2))

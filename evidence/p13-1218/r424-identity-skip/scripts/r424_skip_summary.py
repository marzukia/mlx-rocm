#!/usr/bin/env python3
import json
import re
import sys
from pathlib import Path

log = Path(sys.argv[1])
payload = Path(sys.argv[2])
text = log.read_text(errors="replace")
pattern = re.compile(
    r"\[identity-skip-summary\].*?skipped=(\d+) executed=(\d+) total=(\d+) realized_fraction=([0-9.]+)"
)
rows = pattern.findall(text)
if not rows:
    raise SystemExit("NO_IDENTITY_SKIP_SUMMARY")
skipped = sum(int(row[0]) for row in rows)
executed = sum(int(row[1]) for row in rows)
total = sum(int(row[2]) for row in rows)
if total == 0 or skipped + executed != total:
    raise SystemExit(
        f"BAD_SKIP_COUNT skipped={skipped} executed={executed} total={total}"
    )
data = json.loads(payload.read_text())
walls = data.get("steady", {}).get("walls_ms", [])
median = data.get("steady", {}).get("median_ms")
mean = sum(walls) / len(walls) if walls else None
fraction = skipped / total
print(
    f"R424_ARM_SKIP arm={log.parent.name} skipped={skipped} executed={executed} "
    f"total={total} realized_fraction={fraction:.9f} median_ms={median} mean_ms={mean}"
)

#!/usr/bin/env python3
"""R279 bounded VRAM teardown poll with pre-stop and settled evidence."""

import os
import sys
import time
from pathlib import Path


def main():
    if len(sys.argv) != 5:
        raise SystemExit(
            "usage: r23_vram_poll.py TOTAL_FILE USED_FILE PHASE PRE_STOP_FREE"
        )
    total_path, used_path, phase, pre_stop_free = sys.argv[1:]
    max_samples = int(os.environ.get("POLL_MAX", "50"))
    interval = float(os.environ.get("POLL_INTERVAL", "0.2"))
    sequence = os.environ.get("VRAM_USED_SEQUENCE")
    values = [int(x) for x in sequence.split(",")] if sequence else None
    previous = None
    settled = False
    total = used = free = 0
    for sample in range(1, max_samples + 1):
        total = int(Path(total_path).read_text())
        if values is not None:
            used = values[min(sample - 1, len(values) - 1)]
        else:
            used = int(Path(used_path).read_text())
        free = total - used
        print(
            f"R279-VRAM-SAMPLE phase={phase} sample={sample} total={total} used={used} free={free}",
            flush=True,
        )
        if previous == (used, free):
            settled = True
            break
        previous = (used, free)
        if sample < max_samples:
            time.sleep(interval)
    print(
        f"R279-VRAM phase={phase} pre_stop_free={pre_stop_free} samples={sample} total={total} used={used} free={free} settled={int(settled)}",
        flush=True,
    )
    return 0 if settled else 1


if __name__ == "__main__":
    sys.exit(main())

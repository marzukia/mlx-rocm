#!/usr/bin/env python3
"""Print the R268 host and device provenance from the card box."""

import hashlib
import json
import os
import platform
import pwd
import re
import subprocess
import sys
from pathlib import Path

ROCM_SMI = "/opt/rocm/bin/rocm-smi"


def holder_snapshot(phase, prefix):
    proc = subprocess.run(
        [ROCM_SMI, "--showmeminfo", "vram"], text=True, capture_output=True, check=False
    )
    if proc.returncode != 0:
        raise RuntimeError("rocm-smi memory probe failed")
    total = None
    used = None
    for line in proc.stdout.splitlines():
        match = re.match(
            r"GPU\[0\]\s*:\s*VRAM (Total Used|Total) Memory \(B\):\s*(\d+)", line
        )
        if match:
            if match.group(1) == "Total":
                total = int(match.group(2))
            else:
                used = int(match.group(2))
    if total is None or used is None:
        raise RuntimeError("VRAM counters missing")
    holders = []
    for maps in Path("/proc").glob("[0-9]*/maps"):
        pid = int(maps.parent.name)
        try:
            lines = maps.read_text().splitlines()
        except OSError:
            continue
        if not any("libmlx.so" in line for line in lines):
            continue
        try:
            owner = pwd.getpwuid(os.stat(maps.parent).st_uid).pw_name
        except (KeyError, OSError):
            owner = "unknown"
        try:
            cmdline = (
                Path("/proc/%d/cmdline" % pid)  # noqa: UP031
                .read_bytes()
                .replace(b"\0", b" ")
                .decode(errors="replace")[:500]
            )
        except OSError:
            cmdline = "unreadable"
        holders.append({"pid": pid, "owner": owner, "cmdline": cmdline})
    payload = {
        "phase": phase,
        "vram_total_bytes": total,
        "vram_used_bytes": used,
        "vram_free_bytes": total - used,
        "holders": holders,
    }
    print(f"{prefix}-HOLDER-SNAPSHOT {json.dumps(payload, sort_keys=True)}")


def main():
    expected_box = os.environ.get("BOX_NAME", "")
    prefix = os.environ.get("PROVENANCE_PREFIX", "R268")
    if len(sys.argv) > 1 and sys.argv[1] == "--holder":
        phase = sys.argv[2] if len(sys.argv) > 2 else "unknown"
        try:
            holder_snapshot(phase, prefix)
        except Exception as exc:  # noqa: BLE001
            print(f"{prefix}-HOLDER-ABORT {type(exc).__name__}: {exc}", file=sys.stderr)
            return 1
        return 0
    host = platform.node()
    if expected_box and host != expected_box:
        print(
            f"R268-PROBE-ABORT host_mismatch expected={expected_box} actual={host}",
            file=sys.stderr,
        )
        return 1
    proc = subprocess.run(
        [ROCM_SMI, "--showid", "--showproductname"],
        text=True,
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        print("R268-PROBE-ABORT rocm_smi_rc=%d" % proc.returncode, file=sys.stderr)  # noqa: UP031
        return 1
    fields = {}
    for line in proc.stdout.splitlines():
        match = re.match(r"GPU\[0\]\s*:\s*([^:]+):\s*(.*)", line)
        if match:
            fields[match.group(1).strip()] = match.group(2).strip()
    required = ("Device Name", "Device ID", "GUID")
    missing = [name for name in required if not fields.get(name)]
    if missing:
        print("R268-PROBE-ABORT missing={}".format(",".join(missing)), file=sys.stderr)
        return 1
    device = fields["Device Name"]
    device_id = fields["Device ID"]
    guid = fields["GUID"]
    gfx = fields.get("GFX Version", "not_reported")
    canonical = f"{device}|{device_id}|{guid}|{gfx}"
    checksum = hashlib.md5(canonical.encode()).hexdigest()
    print(f"{prefix}-HOST host={host}")
    print(
        f"{prefix}-DEVICE index=0 name={device} device_id={device_id} guid={guid} gfx={gfx}"
    )
    print(
        f"{prefix}-DEVICE-CHECKSUM algorithm=md5 canonical={canonical} checksum={checksum}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())

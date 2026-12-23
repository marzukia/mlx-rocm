#!/usr/bin/env python3
"""Print the R268 host and device provenance from the card box."""

import hashlib
import os
import platform
import re
import subprocess
import sys

ROCM_SMI = "/opt/rocm/bin/rocm-smi"


def main():
    expected_box = os.environ.get("BOX_NAME", "")
    prefix = os.environ.get("PROVENANCE_PREFIX", "R268")
    host = platform.node()
    if expected_box and host != expected_box:
        print("R268-PROBE-ABORT host_mismatch expected=%s actual=%s" % (expected_box, host), file=sys.stderr)
        return 1
    proc = subprocess.run([ROCM_SMI, "--showid", "--showproductname"], text=True, capture_output=True)
    if proc.returncode != 0:
        print("R268-PROBE-ABORT rocm_smi_rc=%d" % proc.returncode, file=sys.stderr)
        return 1
    fields = {}
    for line in proc.stdout.splitlines():
        match = re.match(r"GPU\[0\]\s*:\s*([^:]+):\s*(.*)", line)
        if match:
            fields[match.group(1).strip()] = match.group(2).strip()
    required = ("Device Name", "Device ID", "GUID")
    missing = [name for name in required if not fields.get(name)]
    if missing:
        print("R268-PROBE-ABORT missing=%s" % ",".join(missing), file=sys.stderr)
        return 1
    device = fields["Device Name"]
    device_id = fields["Device ID"]
    guid = fields["GUID"]
    gfx = fields.get("GFX Version", "not_reported")
    canonical = "|".join((device, device_id, guid, gfx))
    checksum = hashlib.md5(canonical.encode()).hexdigest()
    print("%s-HOST host=%s" % (prefix, host))
    print("%s-DEVICE index=0 name=%s device_id=%s guid=%s gfx=%s" % (prefix, device, device_id, guid, gfx))
    print("%s-DEVICE-CHECKSUM algorithm=md5 canonical=%s checksum=%s" % (prefix, canonical, checksum))
    return 0


if __name__ == "__main__":
    sys.exit(main())

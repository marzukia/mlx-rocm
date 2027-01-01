#!/usr/bin/env python3
"""Emit the prepared matched-build A/B manifest without running a battery."""

import json

SOURCE_HEAD = "def837d62b47c7724a214c6cce86abdec73148cd"
TOGGLE = "MLX_ROCM_PACKED_WORD_OUTPUT"

manifest = {
    "source_head": SOURCE_HEAD,
    "deviation_gate": "operator deviation for cancelled run 4956 must be recorded",
    "battery_launched": False,
    "toggle": TOGGLE,
    "arms": [
        {"name": "unpacked", TOGGLE: "0"},
        {"name": "packed", TOGGLE: "1"},
    ],
    "protocol": {
        "matched_wheel": True,
        "rotated_arms": True,
        "minimum_processes_per_arm": 5,
        "prefill_and_decode_together": True,
        "path_tracing": True,
        "full_stream_and_logits_hashes": True,
        "frozen_pins": True,
        "requested_counts": {"windowA": 70, "battery": 70, "mtp": 150},
    },
}

print(json.dumps(manifest, indent=2, sort_keys=True))

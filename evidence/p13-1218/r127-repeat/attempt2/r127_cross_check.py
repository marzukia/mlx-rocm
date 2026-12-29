import hashlib

import numpy as np

cases = [
    "d64",
    "d128",
    "rows32",
    "rows64",
    "rows128",
    "rows512",
    "rows978",
    "heads_single",
    "heads_grouped",
]
for flag in (0, 1):
    for case in cases:
        a = np.load(f"<HOME>/r124-sweep/flag{flag}/{case}.npy")
        b = np.load(f"<HOME>/r127-repeat-attempt2/flag{flag}/{case}.rep0.npy")
        delta = np.abs(a.astype(np.float64) - b.astype(np.float64))
        print(
            "CROSS",
            flag,
            case,
            "equal=",
            np.array_equal(a, b),
            "max_abs=",
            float(delta.max()),
            "a_sha=",
            hashlib.sha256(a.tobytes()).hexdigest(),
            "b_sha=",
            hashlib.sha256(b.tobytes()).hexdigest(),
        )

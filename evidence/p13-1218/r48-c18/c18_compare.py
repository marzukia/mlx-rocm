import hashlib
import json
import sys
from pathlib import Path

import numpy as np

out = Path(sys.argv[1])
arm = sys.argv[2]
logits_path = out / f"logits_arm{arm}.npy"
reference_path = out / "witness" / "reference_f64.npy"
logits = np.load(logits_path).reshape(-1).astype(np.float64)
reference = np.load(reference_path).reshape(-1).astype(np.float64)
if logits.shape != reference.shape:
    raise RuntimeError(f"shape mismatch: {logits.shape} != {reference.shape}")
delta = np.abs(logits - reference)
result = {
    "arm": int(arm),
    "job_form": "PREFILL_ONLY_NO_GENERATED_TOKENS",
    "logits_sha256": hashlib.sha256(np.load(logits_path).tobytes()).hexdigest(),
    "reference_md5": hashlib.md5(reference_path.read_bytes()).hexdigest(),
    "logits_shape": list(np.load(logits_path).shape),
    "reference_shape": list(np.load(reference_path).shape),
    "metrics_vs_f64": {
        "max_abs": float(delta.max()),
        "mean_abs": float(delta.mean()),
        "fraction_abs_gt_1e-2": float((delta > 1e-2).mean()),
    },
}
(out / "accuracy.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
print(json.dumps(result, sort_keys=True))

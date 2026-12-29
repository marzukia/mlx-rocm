import sys

import numpy as np

sys.path.insert(0, "<HOME>")
import r133_fit as f

for case in f.CASES:
    name = case["name"]
    q, k, v = f.make_inputs(case)
    group = case["query_heads"] // case["kv_heads"]
    ke = np.repeat(k, group, axis=1)
    ve = np.repeat(v, group, axis=1)
    scores = np.matmul(q, np.swapaxes(ke, -1, -2)) * np.float32(
        case["head_dim"] ** -0.5
    )
    rows = case["rows"]
    gr = np.arange(rows, dtype=np.int64)
    h1 = f.masked_softmax_output(scores, f.mask_for_key_end(gr, rows), ve)
    h2 = f.masked_softmax_output(scores, f.mask_for_key_end(gr % 32, rows), ve)
    candidate = np.load(f"<HOME>/r131-sweep/flag1/{name}.npy")
    control = np.load(f"<HOME>/r131-sweep/flag0/{name}.npy")
    print("CASE", name)
    for label, output in [("H1", h1), ("H2", h2)]:
        delta = np.abs(candidate - output).max(axis=-1)
        print(label, "max", float(delta.max()), "mean", float(delta.mean()))
        for row in sorted({0, 1, 31, 32, 33, rows - 1}):
            if row < rows:
                print(
                    label,
                    "row",
                    row,
                    "max",
                    float(delta[:, :, row].max()),
                    "mean",
                    float(delta[:, :, row].mean()),
                )
    delta = np.abs(control - h1).max(axis=-1)
    print("CONTROL_H1", "max", float(delta.max()), "mean", float(delta.mean()))

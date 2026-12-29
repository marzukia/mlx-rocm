import numpy as np

root = "<HOME>/r127-repeat-attempt2"
for case in ("d128", "rows64", "rows128"):
    a = np.load(f"{root}/flag0/{case}.rep0.npy")
    b = np.load(f"{root}/flag1/{case}.rep0.npy")
    print("OFFSET-CASE", case, a.shape)
    for row in (32, 33, 40, 63):
        if row >= a.shape[2]:
            continue
        scores = []
        for control_row in range(a.shape[2]):
            delta = np.abs(
                b[0, :, row, :].astype(np.float64)
                - a[0, :, control_row, :].astype(np.float64)
            )
            scores.append(
                (
                    float(delta.max()),
                    control_row,
                    bool(np.array_equal(b[0, :, row, :], a[0, :, control_row, :])),
                )
            )
        scores.sort()
        print("OFFSET-ROW", case, row, "best=", scores[:4])

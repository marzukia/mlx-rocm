import numpy as np

root = "<HOME>/r127-repeat-attempt2"
for case in ("d128", "rows64", "heads_grouped"):
    a = np.load(f"{root}/flag0/{case}.rep0.npy")
    b = np.load(f"{root}/flag1/{case}.rep0.npy")
    delta = np.abs(a.astype(np.float64) - b.astype(np.float64))
    print("HEAD-CASE", case, a.shape)
    for head in range(a.shape[1]):
        rows = np.any(delta[0, head] != 0, axis=1)
        first = int(np.argmax(rows)) if rows.any() else None
        print(
            "HEAD-ROW",
            case,
            head,
            "first=",
            first,
            "count=",
            int(rows.sum()),
            "max=",
            float(delta[0, head].max()),
        )

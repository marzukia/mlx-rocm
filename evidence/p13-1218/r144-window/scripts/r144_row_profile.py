#!/usr/bin/env python3
import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np


def main():
    if len(sys.argv) != 4:
        raise SystemExit("usage: r144_row_profile.py SWEEP_DIR OUT_DIR WHEEL_MD5")
    sweep_dir = Path(sys.argv[1])
    out_dir = Path(sys.argv[2])
    wheel_md5 = sys.argv[3]
    out_dir.mkdir(parents=True, exist_ok=True)
    start_iso = datetime.now(UTC).isoformat().replace("+00:00", "Z")
    start_epoch = int(time.time())
    failed = 0
    rc = 0
    try:
        results = []
        for meta0_path in sorted((sweep_dir / "flag0").glob("*.json")):
            name = meta0_path.stem
            meta0 = json.loads(meta0_path.read_text())
            meta1 = json.loads((sweep_dir / "flag1" / f"{name}.json").read_text())
            if meta0["input_sha256"] != meta1["input_sha256"]:
                raise RuntimeError(f"input digest mismatch for {name}")
            if meta0["wheel_md5"] != wheel_md5 or meta1["wheel_md5"] != wheel_md5:
                raise RuntimeError(f"wheel mismatch for {name}")
            a = np.load(sweep_dir / "flag0" / f"{name}.npy", allow_pickle=False)
            b = np.load(sweep_dir / "flag1" / f"{name}.npy", allow_pickle=False)
            if a.shape != b.shape or a.ndim != 4:
                raise RuntimeError(f"shape mismatch for {name}")
            delta = np.abs(b.astype(np.float64) - a.astype(np.float64))
            rows = a.shape[2]
            bands = []
            for start in range(0, rows, 32):
                end = min(start + 32, rows)
                part = delta[:, :, start:end, :]
                row_different = np.any(part != 0, axis=(0, 1, 3))
                bands.append(
                    {
                        "row_start": start,
                        "row_end": end - 1,
                        "differing_entries": int(np.count_nonzero(part)),
                        "entries_above_1e-3": int(np.count_nonzero(part > 1e-3)),
                        "max_residual": float(part.max()) if part.size else 0.0,
                        "differing_rows": int(np.count_nonzero(row_different)),
                    }
                )
            below = delta[:, :, : min(32, rows), :]
            above = delta[:, :, 32:, :] if rows > 32 else delta[:, :, :0, :]
            below_count = int(np.count_nonzero(below))
            above_count = int(np.count_nonzero(above))
            if below_count:
                read = "UNIFORM_ROUNDING_REASSOCIATION"
            elif above_count:
                read = "INDEX_DEPENDENT_STEP_REMAINS"
            else:
                read = "NO_DIFFERENCE"
            result = {
                "case": name,
                "input_sha256": meta0["input_sha256"],
                "wheel_md5": wheel_md5,
                "flag0_output_sha256": meta0["output_sha256"],
                "flag1_output_sha256": meta1["output_sha256"],
                "shape": list(a.shape),
                "differing_entries": int(np.count_nonzero(delta)),
                "entries_above_1e-3": int(np.count_nonzero(delta > 1e-3)),
                "max_residual": float(delta.max()),
                "rows_below_32": {
                    "differing_entries": below_count,
                    "entries_above_1e-3": int(np.count_nonzero(below > 1e-3)),
                    "max_residual": float(below.max()) if below.size else 0.0,
                    "differing_rows": int(
                        np.count_nonzero(np.any(below != 0, axis=(0, 1, 3)))
                    ),
                },
                "rows_32_plus": {
                    "differing_entries": above_count,
                    "entries_above_1e-3": int(np.count_nonzero(above > 1e-3)),
                    "max_residual": float(above.max()) if above.size else 0.0,
                    "differing_rows": int(
                        np.count_nonzero(np.any(above != 0, axis=(0, 1, 3)))
                    ),
                },
                "bands": bands,
                "read": read,
            }
            (out_dir / f"{name}.json").write_text(
                json.dumps(result, indent=2, sort_keys=True) + "\n"
            )
            results.append(result)
            print(
                "R144-ROW-PROFILE-CASE "
                + json.dumps(
                    {
                        key: result[key]
                        for key in (
                            "case",
                            "differing_entries",
                            "entries_above_1e-3",
                            "max_residual",
                            "rows_below_32",
                            "rows_32_plus",
                            "read",
                        )
                    },
                    sort_keys=True,
                ),
                flush=True,
            )
        overall_read = "NO_DIFFERENCE"
        if any(item["rows_below_32"]["differing_entries"] for item in results):
            overall_read = "UNIFORM_ROUNDING_REASSOCIATION"
        elif any(item["rows_32_plus"]["differing_entries"] for item in results):
            overall_read = "INDEX_DEPENDENT_STEP_REMAINS"
        summary = {
            "wheel_md5": wheel_md5,
            "cases": results,
            "overall_read": overall_read,
        }
        (out_dir / "summary.json").write_text(
            json.dumps(summary, indent=2, sort_keys=True) + "\n"
        )
        print(
            "R144-ROW-PROFILE-SUMMARY "
            + json.dumps(
                {
                    "wheel_md5": wheel_md5,
                    "overall_read": overall_read,
                    "cases": len(results),
                },
                sort_keys=True,
            ),
            flush=True,
        )
        rc = 0
    except Exception as error:
        failed = 1
        rc = 1
        print(
            f"R144-ROW-PROFILE-ABORT {type(error).__name__}: {error}",
            file=sys.stderr,
            flush=True,
        )
        raise
    finally:
        done_iso = datetime.now(UTC).isoformat().replace("+00:00", "Z")
        done_epoch = int(time.time())
        (out_dir / "session.env").write_text(
            f"start_iso={start_iso}\nstart_epoch={start_epoch}\ndone_iso={done_iso}\ndone_epoch={done_epoch}\n"
            f"elapsed_s={done_epoch - start_epoch}\nfailed={failed}\nrc={rc}\ngpu_used=false\nbuild=false\nwheel_md5={wheel_md5}\n"
        )
    print(f"R144-ROW-PROFILE-SESSION-DONE failed={failed} rc={rc}", flush=True)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())

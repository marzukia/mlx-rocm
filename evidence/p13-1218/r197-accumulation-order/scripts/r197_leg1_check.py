#!/usr/bin/env python3
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "evidence/p13-1218/r197-accumulation-order"
TRACES = {
    "A": ROOT / "evidence/p13-1218/r184a-20261222/traces/01-reference-profiled",
    "B_chunk1": ROOT / "evidence/p13-1218/r146-reference/attempt3/traces/profiled-a",
    "B_chunk2": ROOT / "evidence/p13-1218/r146-reference/attempt3/traces/profiled-b",
}
ROWS = {"A": 978, "B_chunk1": 512, "B_chunk2": 466}
EXPECTED_GRID_X = {"A": 15872, "B_chunk1": 8192, "B_chunk2": 7680}


def one_csv(directory):
    files = list(directory.rglob("*kernel_trace.csv"))
    if len(files) != 1:
        raise RuntimeError(f"expected one trace in {directory}, got {len(files)}")
    return files[0]


def main():
    result = {"status": "PASS", "forms": {}}
    for form, directory in TRACES.items():
        path = one_csv(directory)
        grids = set()
        projection_names = set()
        with path.open(errors="replace") as handle:
            for row in csv.DictReader(handle):
                name = row.get("Kernel_Name", "")
                if "flash_attn_ext_f16<128, 128, 16, 4" in name:
                    grids.add(int(row["Grid_Size_X"]))
                if (
                    "mul_mat_q<(ggml_type)8, 128, false, (ggml_prec)30, false, false>"
                    in name
                ):
                    projection_names.add(name)
        if EXPECTED_GRID_X[form] not in grids:
            raise RuntimeError(
                f"{form}: expected grid {EXPECTED_GRID_X[form]} not in {sorted(grids)}"
            )
        if not projection_names:
            raise RuntimeError(f"{form}: projection kernel not found")
        ntiles_x = (ROWS[form] + 15) // 16
        ntiles_dst = ntiles_x * 8
        grid_x = EXPECTED_GRID_X[form]
        if grid_x != 32 * ntiles_dst:
            raise RuntimeError(f"{form}: grid arithmetic failed")
        result["forms"][form] = {
            "trace": str(path.relative_to(ROOT)),
            "ubatch_rows": ROWS[form],
            "ntiles_dst": ntiles_dst,
            "grid_x": grid_x,
            "observed_grid_x": sorted(grids),
            "blocks_per_tile": grid_x // ntiles_dst,
            "projection_kernel_confirmed": True,
        }
    (OUT / "leg1-check.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n"
    )
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()

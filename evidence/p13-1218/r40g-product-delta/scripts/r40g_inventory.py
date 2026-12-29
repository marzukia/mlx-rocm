#!/usr/bin/env python3
"""Reproduce the R40g commit inventory from raw mirror logs."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def commits(name):
    rows = []
    for line in (ROOT / "raw" / name).read_text().splitlines():
        if line.strip():
            commit, subject = line.split(" ", 1)
            rows.append({"commit": commit, "subject": subject})
    return rows


def main():
    range_rows = commits("range-commits.log")
    product_rows = commits("product-commits.log")
    if len(range_rows) != 14 or len(product_rows) != 15:
        raise RuntimeError("unexpected commit counts")
    classes = {
        "226e445": "RE_TILE_LAYOUT_AND_LAUNCH",
        "0cbec29": "SMEM_ABI_COMPAT",
        "50d449a": "RE_TILE_LAYOUT",
        "530fb20": "SMEM_ABI_COMPAT",
        "be75e0a": "LAYOUT_PADDING",
        "8a1d3b7": "SYNCHRONIZATION",
        "9687258": "SYNCHRONIZATION",
        "176f374": "SYNCHRONIZATION",
        "8f1b30f": "SYNCHRONIZATION",
        "43715b5": "RESCALE_STAGING",
        "89b39a4": "RESCALE_STATE",
        "0eed94f": "PHASE_SYNC_PROFILER",
        "44a0812": "PHASE_SYNC_ACCUMULATOR",
        "226039c": "QMM_FUSED_UNPACK",
        "ba7c28d": "R159_REGISTER_RESCALE_AND_HALVED_STAGING",
    }
    for row in product_rows:
        row["behaviour_class"] = classes[row["commit"][:7]]
    for row in range_rows:
        row["behaviour_class"] = "RECORD_ONLY"
    ranked = [
        {
            "rank": 1,
            "class": "R159_REGISTER_RESCALE_AND_HALVED_STAGING",
            "commits": ["ba7c28d"],
            "lines": [
                "flash_attention_wmma.hip:35-38",
                "flash_attention_wmma.hip:111-115",
                "flash_attention_wmma.hip:411-425",
                "flash_attention_wmma.hip:678-718",
            ],
        },
        {
            "rank": 2,
            "class": "RESCALE_STAGING_AND_STATE",
            "commits": ["43715b5", "89b39a4"],
            "lines": [
                "flash_attention_wmma.hip:388-420",
                "flash_attention_wmma.hip:606-620",
                "flash_attention_wmma.hip:666-760",
                "flash_attention_wmma.hip:206-212",
                "flash_attention_wmma.hip:375-383",
                "flash_attention_wmma.hip:416-424",
            ],
        },
        {
            "rank": 3,
            "class": "QMM_FUSED_UNPACK",
            "commits": ["226039c"],
            "lines": ["qmm.hip:4178-4210"],
        },
        {
            "rank": 4,
            "class": "PHASE_SYNC_ACCUMULATOR_AND_PROFILER",
            "commits": ["44a0812", "0eed94f"],
            "lines": [
                "flash_attention_wmma.hip:162-175",
                "flash_attention_wmma.hip:200-222",
            ],
        },
        {
            "rank": 5,
            "class": "RE_TILE_LAYOUT_AND_PADDING",
            "commits": ["226e445", "50d449a", "be75e0a"],
            "lines": [
                "flash_attention_wmma.hip:109-145",
                "flash_attention_wmma.hip:178-190",
                "flash_attention_wmma.hip:633-724",
            ],
        },
        {
            "rank": 6,
            "class": "SYNCHRONIZATION",
            "commits": ["8a1d3b7", "9687258", "176f374", "8f1b30f"],
            "lines": ["flash_attention_wmma.hip:513-518"],
        },
        {
            "rank": 7,
            "class": "SMEM_ABI_COMPAT",
            "commits": ["0cbec29", "530fb20"],
            "lines": ["flash_attention_wmma.hip:591-598"],
        },
    ]
    payload = {
        "scope": "CPU-only bare-mirror inventory; no card, build, GPU run, or revert",
        "known_good": "ba7c28dfcd769a49b804f5d7c5306606d000cd55",
        "pr": "ff7bb2589018cc079e375d65d5d44e89dc19fffc",
        "merge_base": "d4428f7d9473a36ad9015d6aa018ed0bcfb541ca",
        "range_record_only_count": len(range_rows),
        "product_commit_count": len(product_rows),
        "record_only_commits": range_rows,
        "product_commits": product_rows,
        "ranked_candidates": ranked,
        "diff_stat": (ROOT / "raw/diff-stat.log").read_text(),
    }
    (ROOT / "inventory.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n"
    )
    print(
        json.dumps(
            {
                "record_only": len(range_rows),
                "product": len(product_rows),
                "ranked_classes": len(ranked),
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()

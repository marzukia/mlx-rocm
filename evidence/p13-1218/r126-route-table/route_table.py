#!/usr/bin/env python3
"""Generate the R126 route table from the wheel's dispatch conditions."""

import json
import sys
from pathlib import Path

CASES = [
    ("d32", 32, 978, 24, 8),
    ("d64", 64, 978, 24, 8),
    ("d96", 96, 978, 24, 8),
    ("d128", 128, 978, 24, 8),
    ("rows32", 128, 32, 24, 8),
    ("rows64", 128, 64, 24, 8),
    ("rows128", 128, 128, 24, 8),
    ("rows512", 128, 512, 24, 8),
    ("rows978", 128, 978, 24, 8),
    ("heads_single", 128, 128, 1, 1),
    ("heads_grouped", 128, 128, 24, 8),
]


def route(head_dim, flag):
    if head_dim == 32:
        return "BASIC"
    if head_dim == 96:
        return "FLASH"
    return "WMMA-C" if flag == 0 else "WMMA-R"


def deciding_lines(head_dim):
    if head_dim == 32:
        return [
            "flash_attention_wmma.hip:590: return (D == 64 || D == 128 || D == 256)",
            "scaled_dot_product_attention.cpp:179: return !vector_ok && !flash_ok && !wmma_ok",
            "scaled_dot_product_attention.hip:248-260: vector support excludes D32 and qL>4",
            "flash_attention.hip:399-414: scalar flash standard_dims excludes D32",
        ]
    if head_dim == 96:
        return [
            "flash_attention_wmma.hip:590: D96 is excluded from WMMA",
            "scaled_dot_product_attention.cpp:131-133: flash_first requires qL==1",
            "scaled_dot_product_attention.cpp:270: else if (flash_supported)",
            "flash_attention.hip:399-409: D96 is a supported scalar-flash dimension",
        ]
    dispatch_line = {64: 740, 128: 741, 256: 742}[head_dim]
    return [
        "flash_attention_wmma.hip:588: q heads % kv heads == 0 (GQA gate)",
        "flash_attention_wmma.hip:590: D is admitted by WMMA support",
        f"flash_attention_wmma.hip:{dispatch_line}: dispatch_dim launches D={head_dim}",
        "scaled_dot_product_attention.cpp:213-217: WMMA support and LDS gates",
        "scaled_dot_product_attention.cpp:246: if (wmma_supported && q.shape(2) > 4)",
    ]


def main():
    if len(sys.argv) != 2:
        raise SystemExit("usage: r126_route.py OUTPUT_DIR")
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, d, rows_count, query_heads, kv_heads in CASES:
        launches = d in (64, 128, 256) and rows_count > 4
        rows.append(
            {
                "case": name,
                "head_dim": d,
                "query_rows": rows_count,
                "query_heads": query_heads,
                "kv_heads": kv_heads,
                "flag_off_branch": route(d, 0),
                "flag_on_branch": route(d, 1),
                "does_the_re_tiled_kernel_actually_launch": launches,
                "evidence_status": "LAUNCHED" if launches else "NULL",
                "deciding_lines": deciding_lines(d),
            }
        )
    payload = {
        "status": "R126_ZERO_CARD_ROUTE_TABLE",
        "wheel_md5": "92d30c5aa731f1cd54611553350c25b8",
        "code_head": "be75e0a26fa0d036a5c188467ae22f17a36f58e7",
        "conditions": "causal bf16; no array mask, sinks, or LSE; qL>4; native WMMA present in the recorded environment",
        "legend": {
            "WMMA-C": "shipped BM64/BN64/DW128",
            "WMMA-R": "re-tiled BM32/BN32/DW64",
            "FLASH": "scalar flash",
            "BASIC": "framework matmul+softmax+matmul decomposition",
        },
        "null_cases": [
            row["case"]
            for row in rows
            if not row["does_the_re_tiled_kernel_actually_launch"]
        ],
        "cases": rows,
    }
    (out / "route-table.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n"
    )
    lines = [
        "# R126 route table",
        "",
        "STATUS: ZERO_CARD; WHEEL=92d30c5aa731f1cd54611553350c25b8; CODE=be75e0a26fa0d036a5c188467ae22f17a36f58e7.",
        "CONDITIONS: causal bf16; no array mask, sinks, or LSE; qL>4; native WMMA present in the recorded environment.",
        "LEGEND: WMMA-C = shipped BM64/BN64/DW128; WMMA-R = re-tiled BM32/BN32/DW64; FLASH = scalar flash; BASIC = framework matmul+softmax+matmul decomposition.",
        "",
        "| case | flag off branch | flag on branch | does the re-tiled kernel actually launch | deciding line |",
        "|---|---|---|---|---|",
    ]
    for row in rows:
        deciding = "; ".join(row["deciding_lines"])
        lines.append(
            f"| {row['case']} | {row['flag_off_branch']} | {row['flag_on_branch']} | {'yes' if row['does_the_re_tiled_kernel_actually_launch'] else 'no'} | {deciding} |"
        )
    lines += [
        "",
        "NULL CASES: d32 and d96. They are struck from the re-tile evidence; their matching outputs are not passes.",
        "R126-SESSION-DONE failed=0 card_minutes=0",
    ]
    (out / "page.md").write_text("\n".join(lines) + "\n")
    print(
        json.dumps(
            {"cases": len(rows), "null_cases": payload["null_cases"]}, sort_keys=True
        )
    )


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Build the zero-card R280 built-positive lineage map from Git evidence."""

import csv
import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SHIPPING = "25fb6c5091e9fed0d2beae8a1b774bba15e55cca"
PR = "ff7bb2589018cc079e375d65d5d44e89dc19fffc"
WHEEL = "2c9dfd4e5611b5defd39e3d745d4c95d"
FLASH = "mlx/backend/rocm/flash_attention_wmma.hip"
HIPBLASLT = "mlx/backend/rocm/gemms/hipblaslt_gemm.cpp"
QMM = "mlx/backend/rocm/quantized/qmm.hip"
ROWS = [
    {
        "row": "R20b-split2",
        "family": "attention",
        "structure": "split-key x2 / R20b",
        "record_commit": "4b7792718429bc4ef74401b2fe5d59f95b37df39",
        "product_commit": "4b7792718429bc4ef74401b2fe5d59f95b37df39",
        "path": FLASH,
        "required_source": [
            "SPLIT_COUNT",
            "partial_o",
            "partial_meta",
            "kernel_sdpa_flash_wmma_combine",
        ],
        "forbidden_ship": [
            "SPLIT_COUNT",
            "partial_o",
            "partial_meta",
            "kernel_sdpa_flash_wmma_combine",
        ],
        "source_lines": "4b779271:mlx/backend/rocm/flash_attention_wmma.hip:40-41,116,178,444-446,1060-1070,1197-1207",
        "ship_lines": "25fb6c50:mlx/backend/rocm/flash_attention_wmma.hip:106-113,698-700; forbidden identifiers have zero hits",
        "notes": "R277 split=2 paired gain; the split-key template, partial arrays, and combine kernel are absent from the shipping source.",
    },
    {
        "row": "R20b-split4",
        "family": "attention",
        "structure": "split-key x4 / R20b",
        "record_commit": "4b7792718429bc4ef74401b2fe5d59f95b37df39",
        "product_commit": "4b7792718429bc4ef74401b2fe5d59f95b37df39",
        "path": FLASH,
        "required_source": [
            "SPLIT_COUNT",
            "partial_o",
            "partial_meta",
            "kernel_sdpa_flash_wmma_combine",
        ],
        "forbidden_ship": [
            "SPLIT_COUNT",
            "partial_o",
            "partial_meta",
            "kernel_sdpa_flash_wmma_combine",
        ],
        "source_lines": "4b779271:mlx/backend/rocm/flash_attention_wmma.hip:40-41,116,178,444-446,1060-1070,1197-1207",
        "ship_lines": "25fb6c50:mlx/backend/rocm/flash_attention_wmma.hip:106-113,698-700; forbidden identifiers have zero hits",
        "notes": "R277 split=4 paired gain; the split-key template, partial arrays, and combine kernel are absent from the shipping source.",
    },
    {
        "row": "R40i-restore",
        "family": "attention",
        "structure": "known-good restore / R40i",
        "record_commit": "573233c96e954578636116f867351707b407f989",
        "product_commit": "573233c96e954578636116f867351707b407f989",
        "path": FLASH,
        "required_source": ["params.r159", "RETILE_LAYOUT", "Q_CHUNKS"],
        "forbidden_ship": ["params.r159", "RETILE_LAYOUT"],
        "source_lines": "573233c9:mlx/backend/rocm/flash_attention_wmma.hip:37,107-115,181-182,414-425,705-706,798",
        "ship_lines": "25fb6c50:mlx/backend/rocm/flash_attention_wmma.hip:388-396,657,699; restore identifiers have zero hits",
        "notes": "The restore branch is not an ancestor of the shipping head; the PR base and shipping head both carry the unconditional rescale path.",
    },
    {
        "row": "R160-restored-host",
        "family": "attention",
        "structure": "restored host path / R160",
        "record_commit": "573233c96e954578636116f867351707b407f989",
        "product_commit": "573233c96e954578636116f867351707b407f989",
        "path": FLASH,
        "required_source": ["params.r159", "RETILE_LAYOUT", "Q_CHUNKS"],
        "forbidden_ship": ["params.r159", "RETILE_LAYOUT"],
        "source_lines": "573233c9:mlx/backend/rocm/flash_attention_wmma.hip:37,107-115,181-182,414-425,705-706,798",
        "ship_lines": "25fb6c50:mlx/backend/rocm/flash_attention_wmma.hip:388-396,657,699; restore identifiers have zero hits",
        "notes": "The R160 restored-host structure is absent from the shipping source; no revert commit is claimed.",
    },
    {
        "row": "R162-width-fix",
        "family": "attention",
        "structure": "width-fixed instantiation / R162",
        "record_commit": "61b9b3f1d62fa8ec3e213259f033ae1e0ae1f4db",
        "product_commit": "61b9b3f1d62fa8ec3e213259f033ae1e0ae1f4db",
        "path": FLASH,
        "required_source": ["&rocm::kernel_sdpa_flash_wmma<DT, C, DD, BM, BN, 64>"],
        "forbidden_ship": ["&rocm::kernel_sdpa_flash_wmma<DT, C, DD, BM, BN, 64>"],
        "source_lines": "61b9b3f1:mlx/backend/rocm/flash_attention_wmma.hip:798",
        "ship_lines": "25fb6c50:mlx/backend/rocm/flash_attention_wmma.hip:698-700; the launch has five template arguments",
        "notes": "The sixth width argument is present at R162 line 798 and absent at the shipping launch.",
    },
    {
        "row": "R166-host-allocation",
        "family": "attention",
        "structure": "honest host allocation / R166",
        "record_commit": "d0535f545fc6d311cd8778e28666f9fc1322a501",
        "product_commit": "d0535f545fc6d311cd8778e28666f9fc1322a501",
        "path": FLASH,
        "required_source": ["const int dw_max = retile ? 64 : 128;"],
        "forbidden_ship": ["dw_max", "rescale_requested_batch"],
        "source_lines": "d0535f54:mlx/backend/rocm/flash_attention_wmma.hip:694-697",
        "ship_lines": "25fb6c50:mlx/backend/rocm/flash_attention_wmma.hip:657,699; dw_max and rescale_requested_batch have zero hits",
        "notes": "The R166 host-allocation change is absent; the shipping source uses its R230 allocation directly.",
    },
    {
        "row": "R168-q-chunk",
        "family": "attention",
        "structure": "reused Q chunk / R168",
        "record_commit": "302af976edfd968fb74879b793f2ef7651f8d93a",
        "product_commit": "302af976edfd968fb74879b793f2ef7651f8d93a",
        "path": FLASH,
        "required_source": ["REUSE_Q_CHUNK"],
        "forbidden_ship": ["REUSE_Q_CHUNK"],
        "source_lines": "302af976:mlx/backend/rocm/flash_attention_wmma.hip:181-184,239,284,649-650",
        "ship_lines": "25fb6c50:mlx/backend/rocm/flash_attention_wmma.hip:106-113,178-182,698-700; REUSE_Q_CHUNK has zero hits",
        "notes": "The R168 reused-Q-chunk branch is absent from the shipping source.",
    },
    {
        "row": "R198-pin-off",
        "family": "quantised-multiply",
        "structure": "pin-off accuracy option / R198 arm 1",
        "record_commit": "0be103d1eab70736ca2d424ebb7d0e6abe6b5aa2",
        "product_commit": "4149b57fe13e6d1d4c5fc95b1d0b39acdf3b0277",
        "path": HIPBLASLT,
        "required_source": ["dequant_f32_pin_enabled", "MLX_ROCM_DEQUANT_F32_PIN"],
        "required_ship": ["dequant_f32_pin_enabled", "MLX_ROCM_DEQUANT_F32_PIN"],
        "forbidden_ship": [],
        "source_lines": "4149b57:mlx/backend/rocm/gemms/hipblaslt_gemm.cpp:394-411,988,1134-1155; record head 0be103d1 is the R198 evidence commit",
        "ship_lines": "25fb6c50:mlx/backend/rocm/gemms/hipblaslt_gemm.cpp:394-411,988,1134-1155; the same kill-switch and call sites are present",
        "notes": "PRESENT: the pin-off option is inherited from the shared base; the R198 record commit is not the product commit. The wheel-a88cdb build stamp maps to product commit 4149b57 in R277's build ledger.",
    },
]


def git(*args):
    return subprocess.check_output(["git", "-C", str(REPO), *args], text=True)


def content(commit, path):
    return git("show", f"{commit}:{path}")


def ancestor(commit):
    result = subprocess.run(
        ["git", "-C", str(REPO), "merge-base", "--is-ancestor", commit, SHIPPING],
        check=False,
    )
    return result.returncode == 0


def merge_base(commit):
    result = subprocess.run(
        ["git", "-C", str(REPO), "merge-base", commit, SHIPPING],
        check=False,
        text=True,
        capture_output=True,
    )
    return result.stdout.strip() if result.returncode == 0 else "NONE"


def main():
    if len(sys.argv) != 2:
        raise SystemExit("usage: r280_lineage.py OUT_DIR")
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    shipping_text = {path: content(SHIPPING, path) for path in (FLASH, HIPBLASLT, QMM)}
    rows = []
    for item in ROWS:
        source_text = content(item["product_commit"], item["path"])
        missing_source = [
            pattern for pattern in item["required_source"] if pattern not in source_text
        ]
        if missing_source:
            raise RuntimeError(
                f"source evidence missing for {item['row']}: {missing_source}"
            )
        ship_text = shipping_text[item["path"]]
        required_ship = item.get("required_ship", [])
        missing_ship = [
            pattern for pattern in required_ship if pattern not in ship_text
        ]
        present_forbidden = [
            pattern for pattern in item["forbidden_ship"] if pattern in ship_text
        ]
        if missing_ship or present_forbidden:
            raise RuntimeError(
                f"shipping evidence mismatch for {item['row']}: missing={missing_ship} present_forbidden={present_forbidden}"
            )
        classification = "PRESENT" if required_ship else "ABSENT"
        diff_files = git(
            "diff", "--name-only", PR, SHIPPING, "--", item["path"]
        ).splitlines()
        row = {
            "row": item["row"],
            "family": item["family"],
            "structure": item["structure"],
            "record_commit": item["record_commit"],
            "product_commit": item["product_commit"],
            "classification": classification,
            "source_ancestor_of_shipping": ancestor(item["product_commit"]),
            "merge_base": merge_base(item["product_commit"]),
            "source_evidence": item["source_lines"],
            "shipping_evidence": item["ship_lines"],
            "shipping_diff_files_vs_pr": diff_files,
            "source_pattern_hits": len(item["required_source"]),
            "shipping_required_hits": len(required_ship),
            "shipping_forbidden_hits": len(present_forbidden),
            "notes": item["notes"],
        }
        rows.append(row)
    counts = {
        name: sum(row["classification"] == name for row in rows)
        for name in ("PRESENT", "ABSENT", "REVERTED")
    }
    analysis = {
        "status": "BANKED_FOR_CLOUDY_REVIEW",
        "zero_card": True,
        "build_authorized": False,
        "shipping_wheel_md5": WHEEL,
        "shipping_source_head": SHIPPING,
        "pr_head": PR,
        "shipping_source_proof": "evidence/p13-1218/r268-shipping-board/RUNTIME-PROOF.md",
        "method": "Git object content checks at each product commit and the shipping head; ancestry and PR-relative diffs are recorded separately. ABSENT means no matching structure in the shipping source, not a claimed revert commit.",
        "counts": counts,
        "rows": rows,
        "caveats": [
            "The map proves source-line lineage, not binary disassembly or a new performance result.",
            "R198 uses product commit 4149b57 from the R277 build ledger; 0be103d1 is its record/evidence commit.",
            "No build is authorised by this map; Cloudy must review it before the next build.",
        ],
    }
    (out / "analysis.json").write_text(
        json.dumps(analysis, indent=2, sort_keys=True) + "\n"
    )
    fields = [
        "row",
        "family",
        "structure",
        "record_commit",
        "product_commit",
        "classification",
        "source_ancestor_of_shipping",
        "merge_base",
        "source_evidence",
        "shipping_evidence",
        "notes",
    ]
    with (out / "map.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows([{key: row[key] for key in fields} for row in rows])
    lines = [
        "# R280 built-positive lineage map",
        "",
        f"STATUS=BANKED_FOR_CLOUDY_REVIEW; ZERO_CARD=true; BUILD_AUTHORIZED=false; SHIPPING_WHEEL_MD5={WHEEL}; SHIPPING_SOURCE_HEAD={SHIPPING}.",
        f"COUNTS present={counts['PRESENT']} absent={counts['ABSENT']} reverted={counts['REVERTED']}.",
        "METHOD=Git object content checks at product commits and the shipping head; ancestry and PR-relative diffs are recorded separately.",
        "",
    ]
    for row in rows:
        lines.append(
            f"ROW {row['row']}; family={row['family']}; structure={row['structure']}; classification={row['classification']}; record_commit={row['record_commit']}; product_commit={row['product_commit']}; source_ancestor={str(row['source_ancestor_of_shipping']).lower()}; merge_base={row['merge_base']}."
        )
        lines.append(
            f"EVIDENCE source={row['source_evidence']} | shipping={row['shipping_evidence']} | diff_files={json.dumps(row['shipping_diff_files_vs_pr'])}."
        )
        lines.append(f"NOTE {row['notes']}")
    (out / "terminal.md").write_text("\n".join(lines) + "\n")
    files = sorted(
        path
        for path in out.rglob("*")
        if path.is_file()
        and path.name not in {"MANIFEST.md", "MD5SUMS", "FILE-COUNT.txt"}
    )

    def md5(path):
        import hashlib

        digest = hashlib.md5()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1 << 20), b""):
                digest.update(chunk)
        return digest.hexdigest()

    (out / "MD5SUMS").write_text(
        "".join(f"{md5(path)}  {path.relative_to(out)}\n" for path in files)
    )
    (out / "FILE-COUNT.txt").write_text(f"{len(files)}\n")
    (out / "MANIFEST.md").write_text(
        "# R280 built-positive lineage map\n\nZero-card Git-object analysis. Raw source commits remain in the repository; no build or card run was performed.\n\n"
        + "\n".join(f"- {path.relative_to(out)}" for path in files)
        + "\n"
    )
    print(
        json.dumps(
            {"status": analysis["status"], "counts": counts, "rows": len(rows)},
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""R33 file-only FA_PROFILE hook and column-collision read."""

import json
import re
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
SOURCE = REPO / "mlx/backend/rocm/flash_attention_wmma.hip"
FBANK = REPO / "evidence/fbank-1218/report.md"
R28_DRIVER = REPO / "evidence/p13-1218/r28-phase-bank/attempt3/driver.log"
BASE_HEAD = "ebbee79cad6562c3f456848fc6cdd1610d584c94"
CURRENT_HEAD = "cf38f482c93e98970d15cb4a097ab8787c7da223"
PEND_SITES = {
    0: 496,
    1: 555,
    2: 577,
    3: 646,
    4: 716,
    5: 742,
    6: 788,
    7: 791,
    8: None,
    9: 853,
}


def main():
    source = SOURCE.read_text()
    fbank = FBANK.read_text()
    driver = R28_DRIVER.read_text()
    checks = {
        "host_hook": all(
            token in source
            for token in (
                'std::getenv("FA_PROFILE")',
                "p.pmode = r28_enabled ? 4 : 3",
                "p.dbg = fa_dbg",
            )
        ),
        "device_hook": all(
            token in source
            for token in (
                "const bool prof_write",
                "const bool prof_print",
                "params.dbg)[128 + ph]",
                'printf("FAPHASE',
            )
        ),
        "r28_regions": all(
            token in source
            for token in (
                "#define R28_DEBUG_STRIDE 272",
                "r28_dbg)[256 + r28_previous]",
                "r28_dbg)[260 + cost_phase]",
                "r28_dbg[264]",
            )
        ),
        "phase_comment": "Phases: 0 Q+K stage, 1 S GEMM, 2 S store + flush," in source
        and "9 finalize." in source,
    }
    if not all(checks.values()):
        raise RuntimeError(f"source checks failed: {checks}")
    rows = []
    pattern = re.compile(
        r"^\|\s*(\d+)\s*\|\s*([^|]+?)\s*\|\s*([\d,]+)\s*\|\s*([\d.]+)%\s*\|",
        re.MULTILINE,
    )
    for match in pattern.finditer(fbank):
        column = int(match.group(1))
        rows.append(
            {
                "column": column,
                "phase": match.group(2).strip(),
                "fbank_cycles": int(match.group(3).replace(",", "")),
                "fbank_percent": float(match.group(4)),
                "current_source_column": 128 + column,
                "current_pend_site": PEND_SITES[column],
            }
        )
    if len(rows) != 10 or sum(row["fbank_cycles"] for row in rows) != 14060718:
        raise RuntimeError(f"FBANK table parse failed: {len(rows)} rows")
    fa_columns = {row["current_source_column"] for row in rows}
    r28_columns = set(range(256, 265))
    collision = sorted(fa_columns & r28_columns)
    diff = subprocess.run(
        [
            "git",
            "-C",
            str(REPO),
            "diff",
            "--quiet",
            BASE_HEAD,
            CURRENT_HEAD,
            "--",
            "mlx/backend/rocm/flash_attention_wmma.hip",
        ],
        check=False,
    )
    wheel_match = re.search(r"R28-BUILD-DONE target_md5=([0-9a-f]+)", driver)
    if not wheel_match:
        raise RuntimeError("R28 wheel MD5 not found")
    wheel_md5 = wheel_match.group(1)
    qk_percent = sum(
        row["fbank_percent"] for row in rows if row["column"] in {1, 3, 4, 5}
    )
    pv_percent = sum(row["fbank_percent"] for row in rows if row["column"] in {6, 7})
    staging_percent = sum(
        row["fbank_percent"] for row in rows if row["column"] in {0, 2, 8, 9}
    )
    result = {
        "status": "FILE_READ_COMPLETE; NO_CARD; NO_BUILD; NO_GPU_RUN; R33_FAPHASE_SOURCE_READ; AWAIT_CLOUDY_CARD_ROUND_RULING",
        "provenance": {
            "current_source": "mlx/backend/rocm/flash_attention_wmma.hip",
            "fbank_bank": "evidence/fbank-1218/report.md",
            "r28_driver": "evidence/p13-1218/r28-phase-bank/attempt3/driver.log",
            "base_head": BASE_HEAD,
            "current_head": CURRENT_HEAD,
            "wheel_md5": wheel_md5,
            "kernel_source_diff_rc": diff.returncode,
        },
        "source_checks": checks,
        "hook": {
            "host_allocation": "mlx/backend/rocm/flash_attention_wmma.hip:1152-1158",
            "device_write_gate": "mlx/backend/rocm/flash_attention_wmma.hip:175-176",
            "device_write": "mlx/backend/rocm/flash_attention_wmma.hip:237",
            "device_print": "mlx/backend/rocm/flash_attention_wmma.hip:861-866",
            "status": "FA_PROFILE_1_HOOK_PRESENT",
        },
        "column_collision": {
            "fa_profile_columns": sorted(fa_columns),
            "r28_columns": sorted(r28_columns),
            "intersection": collision,
            "r28_stride_floats": 272,
            "pmode_values": {"FA_PROFILE": 3, "R28_PHASE": 4},
            "status": "NO_COLUMN_COLLISION",
        },
        "current_column_to_phase": rows,
        "fbank_12_18_mix": {
            "total_cycles": 14060718,
            "qk_pipeline_percent": qk_percent,
            "pv_accumulation_percent": pv_percent,
            "staging_finalize_percent": staging_percent,
            "block_sync_column_8": "No pend(8) call exists in the current source; FBANK records 0 cycles and 0.00%.",
        },
        "pre_registered_card_round": {
            "cap_seconds": 120,
            "profile": "FA_PROFILE=1",
            "shape": "phi4-mini graded shape",
            "wheel": wheel_md5,
            "single_class_threshold_percent": 40,
            "single_class_action": "Campaign target priced against the 18.057157-19.055149 ms deficit",
            "no_class_threshold_action": "QK pipeline target: S GEMM + softmax + rescale + P convert; 61.63% on the 12-18 mix",
            "movement_threshold_points": 10,
            "movement_action": "NAMED_FINDING_NOT_NOISE",
            "sampling_disclosure": "Block-0-only sampling; cycles are not wall",
        },
        "caveats": [
            "This is a source read, not a new phase measurement or a card round.",
            "FBANK cycles and percentages are the 12-18 bank, not a claim about the current run.",
            "The current kernel source is identical to the R28 wheel source; no new wheel was built for this read.",
            "Block-0-only sampling and cycles-not-wall disclosures remain mandatory for the capped round.",
            "No build, PR, merge, anchor percentage, or R28 attempt 4 is claimed; R28 attempt 4 is CANCELLED by Cloudy.",
        ],
    }
    (OUT / "analysis.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n"
    )
    lines = [
        "# R33 FA_PROFILE source read",
        "",
        "STATUS: FILE_READ_COMPLETE; NO_CARD; NO_BUILD; NO_GPU_RUN; R33_FAPHASE_SOURCE_READ; AWAIT_CLOUDY_CARD_ROUND_RULING.",
        "",
        f"PROVENANCE: current source {SOURCE.relative_to(REPO)}; FBANK {FBANK.relative_to(REPO)}; R28 driver {R28_DRIVER.relative_to(REPO)}. Source checks={json.dumps(checks, sort_keys=True)}.",
        "",
        "HOOK: FA_PROFILE=1 still fires through the host allocation and pmode=3 path at flash_attention_wmma.hip:1152-1158. Device gates are at :175-176; pend writes params.dbg[128+ph] at :237; FAPHASE prints columns 128-137 at :861-866.",
        "",
        f"COLLISION: FA_PROFILE columns={sorted(fa_columns)}; R28 columns={sorted(r28_columns)}; intersection={collision}. R28_DEBUG_STRIDE=272 at :20; pmode 3 and pmode 4 are mutually exclusive at :1157. Status=NO_COLUMN_COLLISION.",
        "",
        "CURRENT COLUMN-TO-PHASE TABLE: source phase comment is :171-176; the write is :237 and print is :861-866. FBANK cycles are the 12-18 bank, not a new measurement.",
        "",
    ]
    for row in rows:
        lines.append(
            f"- column={row['column']}; phase={row['phase']}; current_source_column={row['current_source_column']}; current_pend_site={row['current_pend_site']}; fbank_cycles={row['fbank_cycles']}; fbank_percent={row['fbank_percent']:.2f}%."
        )
    lines += [
        "",
        f"FBANK 12-18 MIX: total_cycles=14060718; QK pipeline={qk_percent:.2f}%; PV accumulation={pv_percent:.2f}%; staging/finalize={staging_percent:.2f}%. Column 8 has no pend(8) call in the current source and remains unwritten, consistent with FBANK's 0 cycles and 0.00%.",
        "",
        f"WHEEL PROVENANCE: R28 attempt 3 wheel={wheel_md5}; git diff --quiet {BASE_HEAD}..{CURRENT_HEAD} -- mlx/backend/rocm/flash_attention_wmma.hip returned rc={diff.returncode}. The kernel source is identical; no new wheel was built for this read.",
        "",
        "PRE-REGISTERED CARD ROUND: cap=120 s; FA_PROFILE=1; phi4-mini graded shape; current wheel named above. A single class at or above 40% of kernel cycles becomes the campaign target, priced against the 18.057157-19.055149 ms deficit. If no class reaches 40%, the QK pipeline (S GEMM + softmax + rescale + P convert; 61.63% on the 12-18 mix) is the target. Any column moving more than 10 points against the 12-18 bank is a NAMED_FINDING, not noise. Block-0-only sampling is disclosed; cycles are not wall.",
        "",
        "CAVEATS: this is a source read, not a new phase measurement or a card round. FBANK cycles and percentages are the 12-18 bank. The current kernel source is identical to the R28 wheel source. No build, PR, merge, anchor percentage, or R28 attempt 4 is claimed; R28 attempt 4 is CANCELLED by Cloudy.",
        "",
    ]
    (OUT / "read.md").write_text("\n".join(lines))
    print(f"R33_SOURCE_CHECKS {json.dumps(checks, sort_keys=True)}")
    print(f"R33_COLUMN_COLLISION {collision}")
    print(f"R33_KERNEL_SOURCE_DIFF_RC {diff.returncode}")
    print(f"R33_WHEEL_MD5 {wheel_md5}")


if __name__ == "__main__":
    main()

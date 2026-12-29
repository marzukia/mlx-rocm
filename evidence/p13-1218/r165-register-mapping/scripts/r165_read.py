#!/usr/bin/env python3
"""R165 no-GPU read of the restored register-rescale mapping."""

import hashlib
import json
import subprocess
import sys
import time
import traceback
from pathlib import Path

RESTORED = "573233c96e954578636116f867351707b407f989"
SOURCE = "mlx/backend/rocm/flash_attention_wmma.hip"


def git(root, *args):
    return subprocess.check_output(["git", "-C", str(root), *args], text=True)


def quote(text, start, end):
    lines = text.splitlines()
    return "\n".join(
        f"{i + 1}: {lines[i]}" for i in range(start - 1, min(end, len(lines)))
    )


def main():
    root = (
        Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1]
    )
    out = (
        Path(sys.argv[2])
        if len(sys.argv) > 2
        else root / "evidence/p13-1218/r165-register-mapping"
    )
    if (out / "result.json").exists():
        raise RuntimeError("prior R165 result present")
    (out / "logs").mkdir(parents=True, exist_ok=True)
    start = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    log_path = out / "logs/driver.log"

    def log(message):
        with log_path.open("a") as handle:
            handle.write(message + "\n")
            handle.flush()

    log(f"R165-START iso={start} gpu=false build=false card=false")
    status = "R165_ABORT"
    error = None
    try:
        source = git(root, "show", f"{RESTORED}:{SOURCE}")
        required = (
            "int BLOCK_DW = 128>",
            "constexpr int WT = 16;",
            "constexpr int D_TILES = (D + WT - 1) / WT;",
            "using frag_acc   = rocwmma::fragment<rocwmma::accumulator, WT, WT, WT, float>;",
            "float scale_reg[WT];",
            "const int local_row = (lane < 16) ? e : 8 + e;",
            "o_acc[d].x[e] *= scale_reg[local_row];",
            "const int dw_max = retile ? 64 : (r159 ? 64 : 128);",
            "&rocm::kernel_sdpa_flash_wmma<DT, C, DD, BM, BN>",
        )
        for text in required:
            if text not in source:
                raise RuntimeError(f"missing expected restored source text: {text}")
        excerpts = {
            "template_and_width_constants": quote(source, 107, 142),
            "fragment_and_scale_state": quote(source, 192, 227),
            "register_rescale": quote(source, 414, 424),
            "host_width_and_allocation": quote(source, 688, 707),
            "launch": quote(source, 792, 801),
        }
        (out / "source-excerpt.hip").write_text(
            "# Restored source: "
            + RESTORED
            + " "
            + SOURCE
            + "\n\n"
            + "\n\n".join(excerpts.values())
            + "\n"
        )
        result = {
            "status": "R165_SOURCE_READ_COMPLETE",
            "start_iso": start,
            "scope": {
                "gpu": False,
                "build": False,
                "card": False,
                "pr": "NONE",
                "merge": "NONE",
                "vllm": "UNTOUCHED",
                "anchor_change": "NONE",
            },
            "provenance": {
                "restored_source_head": RESTORED,
                "source_file": SOURCE,
                "source_sha256": hashlib.sha256(source.encode()).hexdigest(),
                "read_method": "read-only git show; no GPU process, build, card, or product edit",
            },
            "question": "Is the register-rescale lane/element mapping tile-width dependent, meaning that it assumes the default 128-wide accumulator layout?",
            "answer": {
                "mapping_tile_width_dependent_on_block_dw": False,
                "assumes_default_128_wide_accumulator_layout": False,
                "actual_assumption": "The fixed 16x16 WMMA accumulator fragment layout with WT=16; BLOCK_DW does not appear in the local_row index calculation.",
                "source_basis": [
                    "WT=16 at restored line 126; frag_acc is accumulator<WT,WT,WT,float> at line 196.",
                    "D_TILES at line 142 is computed from D and WT, not BLOCK_DW.",
                    "scale_reg[WT] at line 225 and local_row at line 420 index within that 16-row fragment layout.",
                    "BLOCK_DW=128 at line 113 is a template default for the head-dim staging path, not the accumulator fragment shape.",
                ],
                "correct_64_wide_build_could_reproduce_reference_words": True,
                "qualification": "A correct 64-wide build could reproduce the reference words if it preserves full D=128 two-chunk accumulation and matches host/device staging. The R162 one-line BLOCK_DW=64 launch change did not prove that path: with BM=64 and BN=64, RETILE_LAYOUT remains false, Q_CHUNKS remains 1 while N_DCHUNKS is 2, and the Q staging destination is not chunked.",
            },
            "quotes": excerpts,
            "prediction": "A contract-correct 64-wide two-chunk build with matching host/device allocation will emit stream adc48af7fc0a03dc and first8=[976,88835,540,52186,382,261,9800,3675]; a different stream falsifies the prediction that the register mapping alone preserves the reference class and requires another computed-value contract to be investigated.",
        }
        (out / "result.json").write_text(
            json.dumps(result, indent=2, sort_keys=True) + "\n"
        )
        mechanism = [
            "# R165 register-rescale mapping read",
            "",
            "STATUS=R165_SOURCE_READ_COMPLETE GPU_RUN=false BUILD=false CARD=false PRODUCT_CHANGE=NONE VLLM=UNTOUCHED ANCHOR=UNCHANGED.",
            "ANSWER=NO_BLOCK_DW_DEPENDENCE. The mapping assumes the fixed 16x16 WMMA accumulator fragment layout, not the default BLOCK_DW=128 head-dim layout.",
            "CORRECT_64_WIDE_BUILD_COULD_REPRODUCE_REFERENCE_WORDS=YES, provided full D=128 two-chunk accumulation and host/device staging are correct.",
            "R162_QUALIFICATION=The one-line launch change did not establish that path: BM=64 and BN=64 keep RETILE_LAYOUT=false, Q_CHUNKS=1 while N_DCHUNKS=2, and Q staging is not chunked.",
            "PREDICTION=A contract-correct 64-wide two-chunk build with matching host/device allocation emits adc48af7fc0a03dc and first8=[976,88835,540,52186,382,261,9800,3675]; another stream requires another computed-value contract to be investigated.",
            "",
            "## Restored register-rescale lines",
            "",
            "```hip",
            excerpts["register_rescale"],
            "```",
            "",
            "## Fragment and width constants",
            "",
            "```hip",
            excerpts["template_and_width_constants"],
            excerpts["fragment_and_scale_state"],
            "```",
            "",
            "## Host width and launch",
            "",
            "```hip",
            excerpts["host_width_and_allocation"],
            excerpts["launch"],
            "```",
        ]
        (out / "mechanism.md").write_text("\n".join(mechanism) + "\n")
        log(
            f"R165-PROVENANCE restored_head={RESTORED} source_sha256={result['provenance']['source_sha256']}"
        )
        log(
            "R165-ANSWER mapping_tile_width_dependent_on_block_dw=false correct_64_wide_build_could_reproduce_reference_words=true"
        )
        status = result["status"]
    except Exception as exc:  # noqa: BLE001
        error = f"{type(exc).__name__}: {exc}"
        log(f"R165-ABORT {error}")
        log(traceback.format_exc())
        result = {
            "status": "R165_ABORT",
            "start_iso": start,
            "error": error,
            "scope": {"gpu": False, "build": False},
        }
        (out / "result.json").write_text(
            json.dumps(result, indent=2, sort_keys=True) + "\n"
        )
    done = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    log(f"R165-DONE iso={done} status={status}")
    (out / "terminal.md").write_text(
        "# R165 no-GPU mapping terminal\n\n"
        f"R165-START iso={start} GPU_RUN=false BUILD=false CARD=false\n"
        f"R165-DONE iso={done} STATUS={status}\n"
        "DECODE=FROZEN BUILD=NOT_RUN PR=NONE MERGE=NONE VLLM=UNTOUCHED ANCHOR=UNCHANGED NO_PERCENTAGE_IN_TERMINAL=TRUE\n"
    )
    if error is not None:
        print(error, file=sys.stderr)
        return 1
    print(
        json.dumps(
            {
                "status": status,
                "result": str(out / "result.json"),
                "source_sha256": result["provenance"]["source_sha256"],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

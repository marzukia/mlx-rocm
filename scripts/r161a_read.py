#!/usr/bin/env python3
"""R161a no-GPU revert mechanism read; standard library and git only."""

import hashlib
import json
import subprocess
import sys
import time
import traceback
from pathlib import Path

PR = "ff7bb2589018cc079e375d65d5d44e89dc19fffc"
RESTORED = "573233c96e954578636116f867351707b407f989"
SOURCE = "mlx/backend/rocm/flash_attention_wmma.hip"
PR_LIB = "637ff91e27b1ed966bec41335bd6e674"
RESTORED_LIB = "0af191d941185962de2ba32eb3b8503f"


def git(root, *args, text=True):
    return subprocess.check_output(["git", "-C", str(root), *args], text=text)


def lines(text, start, end):
    return "\n".join(text.splitlines()[start - 1 : end])


def main():
    root = (
        Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1]
    )
    out = (
        Path(sys.argv[2])
        if len(sys.argv) > 2
        else root / "evidence/p13-1218/r161a-revert-mechanism"
    )
    for directory in (out, out / "logs"):
        directory.mkdir(parents=True, exist_ok=True)
    if (out / "result.json").exists():
        raise RuntimeError("prior R161a result present")
    start_iso = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    log_path = out / "logs/driver.log"

    def log(message):
        with log_path.open("a") as handle:
            handle.write(message + "\n")
            handle.flush()

    log(f"R161A-START iso={start_iso} gpu=false build=false")
    status = "R161A_ABORT"
    error = None
    result = None
    try:
        diff = git(
            root,
            "diff",
            "--no-ext-diff",
            "--unified=12",
            f"{PR}..{RESTORED}",
            "--",
            SOURCE,
        )
        names = git(root, "diff", "--name-only", f"{PR}..{RESTORED}").splitlines()
        numstat = git(root, "diff", "--numstat", f"{PR}..{RESTORED}").splitlines()
        if names != [SOURCE]:
            raise RuntimeError(f"unexpected diff scope: {names}")
        restored_source = git(root, "show", f"{RESTORED}:{SOURCE}")
        pr_source = git(root, "show", f"{PR}:{SOURCE}")
        required_restored = (
            "int BLOCK_DW = 128>",
            "const int dw_max = retile ? 64 : (r159 ? 64 : 128);",
            "&rocm::kernel_sdpa_flash_wmma<DT, C, DD, BM, BN>",
            "o_acc[d].x[e] *= scale_reg[local_row];",
            "l_reg = old_l * scale_old + local_sum;",
            "rocwmma::synchronize_workgroup();",
        )
        required_pr = (
            "const int DW = D < 128 ? D : 128;",
            "int smem = sdpa_flash_wmma_smem(D);",
            "float s = scale_reg;",
            "l_reg = old_l * scale_old + local_sum;",
            "rocwmma::synchronize_workgroup();",
        )
        for text in required_restored:
            if text not in restored_source:
                raise RuntimeError(f"restored source missing expected line: {text}")
        for text in required_pr:
            if text not in pr_source:
                raise RuntimeError(f"PR source missing expected line: {text}")
        diff_sha = hashlib.sha256(diff.encode()).hexdigest()
        result = {
            "status": "R161A_SOURCE_READ_COMPLETE",
            "start_iso": start_iso,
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
                "pr_source_head": PR,
                "restored_source_head": RESTORED,
                "pr_library_md5": PR_LIB,
                "restored_library_md5": RESTORED_LIB,
                "diff_file": SOURCE,
                "diff_sha256": diff_sha,
                "diff_numstat": numstat,
                "provenance_read": "read-only git diff/git show plus Thebox md5sum and git rev-parse; no GPU process",
            },
            "mechanism": {
                "name": "WIDTH_CONTRACT_MISMATCH",
                "statement": "The revert selects a 64-wide host path while the non-re-tile device template still defaults to 128-wide storage. The changed register-resident rescale consumes that mismatched tile contract; the softmax accumulation sequence and the named rescale fence are not new.",
                "quotes": {
                    "restored_template": lines(restored_source, 107, 132),
                    "restored_host": lines(restored_source, 692, 707),
                    "restored_launch": lines(restored_source, 792, 801),
                    "restored_softmax": lines(restored_source, 340, 402),
                    "restored_rescale": lines(restored_source, 414, 424),
                    "pr_host": lines(pr_source, 633, 645),
                    "pr_rescale": lines(pr_source, 367, 425),
                },
                "numeric_differences": {
                    "width_contract": "host dw_max=64 versus device BLOCK_DW=128 at D=128; host Q/K/V request=16384 B versus device 32768 B region",
                    "rescale": "restored register fragment scale_reg[local_row] versus PR LDS store/scale/reload with scalar scale_reg",
                    "softmax": "both retain cooperative wave-32 online softmax and l_reg=old_l*scale_old+local_sum; no source-level reorder claimed",
                    "barrier": "both contain __threadfence and rocwmma::synchronize_workgroup at the named rescale site; missing barrier is not the named cause",
                    "tile_boundary": "restored RETILE_LAYOUT is limited to BM32/BN32/BLOCK_DW64; the R159 non-re-tile launch does not override BLOCK_DW",
                },
            },
            "numeric_evidence": {
                "source": "banked R40q/COPE-1221b output comparison and R160 raw output; no new GPU measurement in R161a",
                "pr_first8": [976, 88835, 540, 52186, 382, 261, 9800, 3675],
                "restored_first8": [705, 5130, 258, 279, 705, 5130, 258, 279],
                "pr_stream_sha": "adc48af7fc0a03dc",
                "restored_stream_sha": "8d3892b72d6fff2d",
                "pr_logits_sha256": "db90f0326f0b0c001bde9c943805ac8646ecc875015cd7b23486d16c145c2fc4",
                "restored_logits_sha256": "6fe69fcffe3f499153cd499fc239710f9d1e783d701e2f1ffc51175046decb74",
                "different_logit_positions": 200064,
                "mean_abs_logit_delta": 15.525927,
                "max_abs_logit_delta": 41.062904357910156,
                "top10_value_collapse": "41.258446 -> 11.465701",
            },
            "prediction": "R161b will generate eight distinct tokens and print REPEATS=no on the frozen reference vehicle with the same gguf and 978-token prompt. A repeated four-token cycle would falsify uniqueness to the reverted kernel and support shared reference behaviour.",
            "scrub_item_2c": 'scripts/r20b_scrub.py already carries DOMAIN as the one-line split "junk" + "yard\\\\.sh"; no additional helper edit',
        }
        status = result["status"]
        (out / "result.json").write_text(
            json.dumps(result, indent=2, sort_keys=True) + "\n"
        )
        mechanism_lines = [
            "# R161a revert mechanism",
            "",
            "STATUS=R161A_SOURCE_READ_COMPLETE GPU_RUN=false BUILD=false PRODUCT_CHANGE=NONE VLLM=UNTOUCHED ANCHOR=UNCHANGED.",
            "MECHANISM=WIDTH_CONTRACT_MISMATCH. The restored host selects dw_max=64 while the non-re-tile device template still defaults BLOCK_DW=128; the launch does not override that template parameter.",
            "RESCALE=restored lines 414-424 multiply register fragments with scale_reg[local_row]; PR lines 387-434 use the LDS store/scale/reload path with scalar scale_reg.",
            "SOFTMAX=both sources retain cooperative wave-32 online softmax and l_reg=old_l*scale_old+local_sum; no source-level reorder is claimed.",
            "BARRIER=both sources contain the named rescale fence and rocwmma::synchronize_workgroup; a missing barrier is not the named cause.",
            "NUMERIC_EVIDENCE=PR emits eight distinct tokens; restored emits [705,5130,258,279] repeated. Different logit positions=200064; mean_abs_logit_delta=15.525927; max_abs_logit_delta=41.062904357910156.",
            "PREDICTION=R161b will produce eight distinct reference tokens and REPEATS=no; a four-token reference cycle would support shared behaviour.",
            "",
            "## Restored host and launch quotes",
            "",
            "```hip",
            lines(restored_source, 692, 707),
            lines(restored_source, 792, 801),
            "```",
            "",
            "## Restored rescale quote",
            "",
            "```hip",
            lines(restored_source, 414, 424),
            "```",
            "",
            "## PR host quote",
            "",
            "```hip",
            lines(pr_source, 633, 645),
            "```",
        ]
        (out / "mechanism.md").write_text("\n".join(mechanism_lines) + "\n")
        log(
            f"R161A-PROVENANCE pr_head={PR} restored_head={RESTORED} pr_library_md5={PR_LIB} restored_library_md5={RESTORED_LIB} diff_sha256={diff_sha}"
        )
        log(
            "R161A-NUMERIC pr_first8=[976,88835,540,52186,382,261,9800,3675] restored_first8=[705,5130,258,279,705,5130,258,279] different_logit_positions=200064 max_abs_logit_delta=41.062904357910156"
        )
    except Exception as exc:  # noqa: BLE001
        error = f"{type(exc).__name__}: {exc}"
        log(f"R161A-ABORT {error}")
        log(traceback.format_exc())
        result = {
            "status": "R161A_ABORT",
            "start_iso": start_iso,
            "error": error,
            "scope": {"gpu": False, "build": False},
        }
        (out / "result.json").write_text(
            json.dumps(result, indent=2, sort_keys=True) + "\n"
        )
    done_iso = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    log(f"R161A-DONE iso={done_iso} status={status}")
    (out / "terminal.md").write_text(
        "# R161a no-GPU mechanism terminal\n\n"
        f"R161A-START iso={start_iso} GPU_RUN=false BUILD=false\n"
        f"R161A-DONE iso={done_iso} STATUS={status}\n"
        "DECODE=FROZEN BUILD=NOT_RUN NO_PERCENTAGE_IN_TERMINAL=TRUE PR=NONE MERGE=NONE VLLM=UNTOUCHED ANCHOR=UNCHANGED\n"
    )
    if error is not None:
        print(error, file=sys.stderr)
        return 1
    print(
        json.dumps(
            {
                "status": status,
                "result": str(out / "result.json"),
                "diff_sha256": result["provenance"]["diff_sha256"],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

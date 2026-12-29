#!/usr/bin/env python3
"""File-only R195 source read and reference-artifact audit."""

import json
import re
from pathlib import Path

ROOT = Path.cwd()
OUT = ROOT / "evidence/p13-1218/r195-dtype-exactness"


def require_root():
    required = [
        "mlx/backend/rocm/flash_attention_wmma.hip",
        "mlx/backend/rocm/quantized/qmm_wmma_kernel.hip",
        "mlx/backend/rocm/quantized/qmm.hip",
        "mlx/backend/rocm/gemms/hipblaslt_gemm.cpp",
        "evidence/p13-1218/r184a-20261222",
        "evidence/p13-1218/r146-reference",
    ]
    missing = [name for name in required if not (ROOT / name).exists()]
    if missing:
        raise RuntimeError("missing required inputs: " + ", ".join(missing))


def lines(relative):
    return (ROOT / relative).read_text(errors="replace").splitlines()


def find_lines(relative, needle):
    return [index + 1 for index, line in enumerate(lines(relative)) if needle in line]


def evidence(relative, needle, occurrence=0):
    found = find_lines(relative, needle)
    if not found:
        raise RuntimeError(f"not found: {relative}: {needle}")
    index = occurrence if occurrence < len(found) else 0
    number = found[index]
    text = lines(relative)[number - 1].strip()
    return {"path": relative, "line": number, "text": text}


def all_evidence(relative, needle):
    found = find_lines(relative, needle)
    if not found:
        raise RuntimeError(f"not found: {relative}: {needle}")
    return [evidence(relative, needle, index) for index in range(len(found))]


def json_keys(value, prefix=""):
    found = []
    if isinstance(value, dict):
        for key, child in value.items():
            path = f"{prefix}.{key}" if prefix else key
            if any(word in key.lower() for word in ("logit", "score", "dtype")):
                found.append(path)
            found.extend(json_keys(child, path))
    elif isinstance(value, list):
        for index, child in enumerate(value[:3]):
            found.extend(json_keys(child, f"{prefix}[{index}]"))
    return found


def read_json(relative):
    return json.loads((ROOT / relative).read_text())


def pass_sizes(relative):
    text = (ROOT / relative).read_text(errors="replace")
    batches = sorted(set(re.findall(r"n_batch\s+=\s+(\d+)", text)), key=int)
    ubatches = sorted(set(re.findall(r"n_ubatch\s+=\s+(\d+)", text)), key=int)
    return {"n_batch_values": batches, "n_ubatch_values": ubatches, "log": relative}


def audit_bank(name, relative):
    root = ROOT / relative
    arrays = sorted(
        str(path.relative_to(ROOT))
        for path in root.rglob("*")
        if path.is_file() and path.suffix.lower() in {".npy", ".npz"}
    )
    reference_arrays = [
        name for name in arrays if "reference" in Path(name).name.lower()
    ]
    score_keys = []
    for path in sorted(root.rglob("*.json")):
        try:
            value = json.loads(path.read_text())
        except Exception:  # noqa: BLE001, S112
            continue
        keys = json_keys(value)
        if keys:
            score_keys.append({"path": str(path.relative_to(ROOT)), "keys": keys})
    return {
        "bank": name,
        "path": relative,
        "array_files": arrays,
        "reference_array_files": reference_arrays,
        "score_payload_present": bool(reference_arrays),
        "json_files_with_score_or_logits_keys": score_keys,
    }


def main():
    require_root()
    attention = "mlx/backend/rocm/flash_attention_wmma.hip"
    wmma = "mlx/backend/rocm/quantized/qmm_wmma_kernel.hip"
    qmm = "mlx/backend/rocm/quantized/qmm.hip"
    hipblaslt = "mlx/backend/rocm/gemms/hipblaslt_gemm.cpp"
    source = {
        "attention": {
            "score_store_allocation": evidence(attention, "float* S_global = scratch"),
            "scratch_allocation": evidence(
                attention, "array scratch({(int)scratch_floats}, float32"
            ),
            "accumulator_type": evidence(attention, "using frag_acc"),
            "score_accumulator_both_branches": all_evidence(
                attention, "frag_acc s_acc"
            ),
            "score_mma_both_branches": all_evidence(
                attention, "rocwmma::mma_sync(s_acc"
            ),
            "score_store_both_branches": all_evidence(
                attention, "S_global + wave * WT * S_PAD"
            ),
            "output_rounding_both_branches": all_evidence(
                attention, "KV_sh[r * P_PAD + half * CHUNK_N + c] = static_cast<T>"
            ),
            "branch_note": "KEY128 lines 287-321 and default/retile lines 469-528 use the same float accumulator and float score store; P converts to T at lines 684-697.",
            "verdict": "FLOAT32_ACCUMULATION_AND_SCORE_STORE; BF16_OUTPUT_ROUNDING_WHEN_T_IS_BF16",
        },
        "projection_wmma": {
            "shared_score_store": all_evidence(wmma, "__shared__ float sC"),
            "accumulator_type": all_evidence(wmma, "using frag_acc"),
            "accumulator": all_evidence(wmma, "frag_acc cf"),
            "mma": all_evidence(wmma, "rocwmma::mma_sync(cf"),
            "store": all_evidence(wmma, "rocwmma::store_matrix_sync(&sC"),
            "output_rounding": all_evidence(wmma, "static_cast<T>(sC"),
            "production_launch": evidence(
                qmm, "&rocm::qmm_wmma_dense_kernel<hip_bfloat16"
            ),
            "verdict": "FLOAT32_ACCUMULATION_AND_SHARED_SCORE_STORE; BF16_OUTPUT_ROUNDING_WHEN_T_IS_BF16",
        },
        "projection_hipblaslt": {
            "compute_descriptor": evidence(
                hipblaslt, "&matmul_guard.desc, HIPBLAS_COMPUTE_32F"
            ),
            "scale_type": evidence(hipblaslt, "hipDataType scale_type = HIP_R_32F"),
            "caller": evidence(qmm, "rocm::hipblaslt_gemm_raw(", occurrence=1),
            "bf16_data_hint": evidence(qmm, "2 = bfloat16"),
            "verdict": "HIPBLASLT_COMPUTE_32F_WITH_BF16_DATA_AND_OUTPUT",
        },
        "overall": "NOT_BF16_THROUGHOUT; FLOAT32_ACCUMULATION_WITH_DTYPE_ROUNDING_AT_STORE",
    }

    r184a = "evidence/p13-1218/r184a-20261222"
    r146 = "evidence/p13-1218/r146-reference"
    audits = [
        audit_bank("R184a_reference_arm", r184a),
        audit_bank("R146_anchor_form_bank", r146),
    ]
    forms = [
        {
            "form": "prompt_only_max_tokens_0",
            "bank": "R184a_reference_arm",
            "result": f"{r184a}/results/01-reference-profiled.json",
            "pass_size_evidence": pass_sizes(
                f"{r184a}/logs/01-reference-profiled-server.log"
            ),
            "score_array_present": False,
        },
        {
            "form": "prompt_only_max_tokens_1",
            "bank": "R146_anchor_form_bank",
            "result": f"{r146}/attempt3/raw/reference-profiled-a.json",
            "pass_size_evidence": pass_sizes(
                f"{r146}/attempt3/logs/reference-profiled-a-server.log"
            ),
            "score_array_present": False,
        },
        {
            "form": "generation_attached_cli_n512_threads8",
            "bank": "R146_anchor_form_bank",
            "result": f"{r146}/attempt2/raw/anchor-form/result.json",
            "pass_size_evidence": pass_sizes(
                f"{r146}/attempt2/raw/anchor-form/run.log"
            ),
            "score_array_present": False,
        },
    ]
    for form in forms:
        value = read_json(form["result"])
        form["result_keys"] = sorted(value) if isinstance(value, dict) else []
        form["result_contains_score_array"] = any(
            "array" in key.lower() or "logit" in key.lower() or "score" in key.lower()
            for key in form["result_keys"]
        )

    profiled = read_json(f"{r184a}/results/02-ours-profiled.json")
    unprofiled = read_json(f"{r184a}/results/03-ours-unprofiled-a.json")
    checksum_observation = {
        "source_files": [
            f"{r184a}/results/02-ours-profiled.json",
            f"{r184a}/results/03-ours-unprofiled-a.json",
        ],
        "profiled_reference_logits_sha256": profiled["reference"]["logits_sha256"],
        "unprofiled_reference_logits_sha256": unprofiled["reference"]["logits_sha256"],
        "interpretation": "CHECKSUM_METADATA_ONLY; NOT_A_SUBSTITUTE_FOR_REFERENCE_SCORE_ARRAYS",
    }
    pairs = []
    for name, first, second in [
        ("R184a_reference__R146_profiled", forms[0], forms[1]),
        ("R146_profiled__R146_anchor_form", forms[1], forms[2]),
    ]:
        pairs.append(
            {
                "pair": name,
                "forms": [first["form"], second["form"]],
                "status": "BLOCKED_MISSING_REFERENCE_SCORE_ARRAYS",
                "changed_element_count": "NOT_COMPUTABLE",
                "max_abs_delta": "NOT_COMPUTABLE",
                "per_element_rounding_step_distribution": "NOT_COMPUTABLE",
            }
        )
    blocking_artifacts = [
        f"{r184a}/results/01-reference-profiled.json",
        f"{r184a}/scripts/r184a_reference_client.py",
        f"{r146}/scripts/r146_client.py",
        f"{r146}/scripts/r146_anchor_form.py",
        f"{r146}/attempt2/raw/anchor-form/result.json",
    ]
    reference = {
        "status": "BLOCKED_MISSING_REFERENCE_SCORE_ARRAYS",
        "reference_byte_exact_against_itself": "NOT_ESTABLISHED",
        "blocking_artifact": "REFERENCE_SCORE_ARRAY_NOT_BANKED",
        "blocking_artifacts": blocking_artifacts,
        "banks": audits,
        "forms_and_pass_size_evidence": forms,
        "pairs": pairs,
        "checksum_observation": checksum_observation,
        "substitution_rule": "OURS_LOGITS_WERE_NOT_USED_AS_REFERENCE_SCORES",
    }
    result = {
        "order": "R195 CHASE; file only; no card, build, GPU run, PR, merge, or speed sentence",
        "scope": {
            "card": "NONE",
            "build": "NOT_RUN",
            "gpu_run": "NOT_RUN",
            "pr": "NONE",
            "merge": "NONE",
        },
        "source_read": source,
        "reference_self_exactness": reference,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "analysis.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n"
    )
    (OUT / "reference-artifact-audit.json").write_text(
        json.dumps(reference, indent=2, sort_keys=True) + "\n"
    )
    print("R195_ANALYSIS=COMPLETE")
    print("SOURCE_VERDICT=" + source["overall"])
    print("REFERENCE_STATUS=" + reference["status"])
    print(
        "REFERENCE_ARRAY_COUNTS="
        + str([len(bank["reference_array_files"]) for bank in audits])
    )


if __name__ == "__main__":
    main()

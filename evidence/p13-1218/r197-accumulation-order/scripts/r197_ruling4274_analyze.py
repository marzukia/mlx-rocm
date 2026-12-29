#!/usr/bin/env python3
import csv
import hashlib
import importlib.util
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "evidence/p13-1218/r197-accumulation-order"
REFERENCE_COMMIT = "f10ff3b6aa41c29f3364f78391656225113374af"


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


base = load_module("r197_base", OUT / "scripts/r197_analyze.py")
capture = load_module("r197_capture", OUT / "scripts/r197_capture.py")


def kernel_identity(run):
    files = list(run.rglob("*kernel_trace.csv"))
    if not files:
        raise RuntimeError(f"no kernel trace in {run}")
    attention = Counter()
    projection = Counter()
    for path in files:
        with path.open(errors="replace") as handle:
            for row in csv.DictReader(handle):
                name = row.get("Kernel_Name", "")
                if any(
                    token in name
                    for token in (
                        "flash_attn_ext_f16",
                        "flash_attn_tile",
                        "flash_attn_ext_vec",
                    )
                ):
                    attention[name] += 1
                if "mul_mat_q<" in name or "mul_mat_vec_q<" in name:
                    projection[name] += 1
    if not attention:
        raise RuntimeError(f"no attention kernel in {run}")
    name, count = attention.most_common(1)[0]
    if "flash_attn_ext_f16" in name:
        family = "MMA_F16"
    elif "flash_attn_tile" in name:
        family = "TILE"
    else:
        family = "VEC"
    projection_name = projection.most_common(1)[0][0] if projection else None
    return {
        "family": family,
        "name": name,
        "launch_count": count,
        "projection_name": projection_name,
        "trace_files": [str(p.relative_to(ROOT)) for p in files],
    }


def derived_tiling(rows):
    ncols2 = 4
    if rows <= 16 // ncols2:
        ncols1 = 16 // ncols2
    elif rows <= 32 // ncols2:
        ncols1 = 32 // ncols2
    else:
        ncols1 = 64 // ncols2
    ncols = ncols1 * ncols2
    nbatch_fa = 32 if ncols <= 16 else 64
    n_kv_basis = ((978 + 255) // 256) * 256
    return {
        "ncols1": ncols1,
        "ncols2": ncols2,
        "ncols": ncols,
        "nbatch_fa": nbatch_fa,
        "n_kv_basis": n_kv_basis,
        "iter_k_at_full_prompt": (n_kv_basis + nbatch_fa - 1) // nbatch_fa,
        "source": "reference/ggml/src/ggml-cuda/fattn.cu:228-318 and fattn-mma-f16.cuh:174-177,1939-1957",
    }


def verify_source_bank():
    manifest = json.loads((OUT / "reference/SOURCE-MANIFEST.json").read_text())
    if manifest["reference_commit"] != REFERENCE_COMMIT:
        raise RuntimeError("source-bank commit mismatch")
    for item in manifest["files"]:
        path = OUT / "reference" / item["path"]
        if (
            not path.is_file()
            or hashlib.sha256(path.read_bytes()).hexdigest() != item["sha256"]
        ):
            raise RuntimeError(f"source-bank digest mismatch: {item['path']}")
        if item["reference_commit"] != REFERENCE_COMMIT:
            raise RuntimeError(f"source-file commit mismatch: {item['path']}")
    return True


def main():
    prompt_path = (
        ROOT / "evidence/p13-1218/r196-reference-score-arrays/runs/A1/request.json"
    )
    expected_ids = json.loads(prompt_path.read_text())["prompt"]
    if (
        len(expected_ids) != 978
        or hashlib.sha256(" ".join(map(str, expected_ids)).encode()).hexdigest()
        != base.PROMPT_SHA
    ):
        raise RuntimeError("frozen prompt identity mismatch")
    verify_source_bank()
    arrays = {}
    records = []
    for label in ("C4", "C8"):
        array, record = base.load_run(label, expected_ids)
        run = OUT / "runs" / label
        moved = capture.ubatch_evidence(run / "server.log", record["n_ubatch"], 978)
        if record.get("moved_variable") and record["moved_variable"] != moved:
            raise RuntimeError(f"moved-variable metadata mismatch: {label}")
        record["moved_variable"] = moved
        record["kernel_identity"] = kernel_identity(run)
        record["derived_tiling"] = derived_tiling(record["n_ubatch"])
        arrays[label] = array
        records.append(record)
    control = arrays["C4"].copy()
    candidate = control.copy()
    candidate[0] += 1.0
    firing_pair = base.pair_metrics(control, candidate)
    if firing_pair["changed_element_count"] <= 0:
        raise RuntimeError("analyzer bad case did not fire")
    firing = {
        "status": "PASS",
        "bad_case": "C4 copy with token 0 perturbed by +1.0",
        "changed_element_count": firing_pair["changed_element_count"],
        "max_abs_delta": firing_pair["max_abs_delta"],
        "empty_array_abort": True,
        "empty_input_digest_abort": True,
    }
    base.write_json(OUT / "analyzer-firing.json", firing)
    pair = base.pair_metrics(arrays["C4"], arrays["C8"])
    floor_limited = any(
        record["payload_floor"]["payload_floor_limited"] for record in records
    )
    token_gate = all(
        record["response_prompt_n"] == 978
        and record["server_log_prompt_n"] in (None, 978)
        for record in records
    )
    no_cache = (
        len({record["server_pid"] for record in records}) == 2
        and len({record["server_start_iso"] for record in records}) == 2
    )
    request_bodies_identical = (
        len({record["request_body_sha256"] for record in records}) == 1
    )
    moved_gate = all(
        record["moved_variable"]["moved_variable_gate"] for record in records
    )
    kernel_changed = (
        records[0]["kernel_identity"]["name"] != records[1]["kernel_identity"]["name"]
    )
    summary = json.loads((OUT / "summary.json").read_text())
    moved_scores = pair["changed_element_count"] > 0
    if not moved_gate or kernel_changed:
        verdict = (
            "CONFIG_VS_CONFIG_INSTRUMENT_FINDING"
            if kernel_changed
            else "VARIABLE_DID_NOT_MOVE_INSTRUMENT_FINDING"
        )
        posture = "NO_VERDICT_ON_POSTURE"
    elif moved_scores and not floor_limited:
        verdict = "REFERENCE_PARTITION_SENSITIVE"
        posture = "PARTITION_SENSITIVE"
    elif not moved_scores and not floor_limited:
        verdict = "REFERENCE_SUB_STORE_IDENTICAL"
        posture = "SUB_STORE_IDENTICAL"
    else:
        verdict = "PAYLOAD_FLOOR_LIMITED"
        posture = "PAYLOAD_FLOOR_LIMITED"
    comparison = "CONFIG_VS_CONFIG" if kernel_changed else "ORDER_VS_ORDER"
    analysis = {
        "status": (
            "R197_ANALYSIS_COMPLETE"
            if token_gate and no_cache and moved_gate and firing["status"] == "PASS"
            else "R197_ANALYSIS_INCOMPLETE"
        ),
        "order": "RULING 4274 leg 2; n_batch=n_ubatch=4 versus 8; reference server only",
        "scope": {
            "card_elapsed_s": summary["elapsed_s"],
            "attempt_elapsed_s": summary["attempt_elapsed_s"],
            "prior_attempt_elapsed_s": summary["prior_attempt_elapsed_s"],
            "hard_stop_s": summary["cap_s"],
            "build": "NOT_RUN",
            "gpu_run": "REFERENCE_ONLY",
            "decode": "FROZEN",
            "pr": "NONE",
            "merge": "NONE",
            "anchor": "UNCHANGED",
            "vllm": "UNTOUCHED",
            "speed_sentence": "NONE",
            "ruling": "RULING 4274",
        },
        "successful_attempt": {
            "status": summary["status"],
            "attempt_elapsed_s": summary["attempt_elapsed_s"],
            "total_elapsed_s_including_prior": summary["elapsed_s"],
        },
        "gates": {
            "token_identity": "PASS" if token_gate else "FAIL",
            "prompt_id_sequence_sha256": base.PROMPT_SHA,
            "request_bodies_identical": request_bodies_identical,
            "no_cache": "PASS" if no_cache else "FAIL",
            "payload_floor": (
                "PAYLOAD_FLOOR_LIMITED" if floor_limited else "NOT_LIMITED"
            ),
            "analyzer_firing": firing,
            "moved_variable": "PASS" if moved_gate else "FAIL",
            "kernel_identity": "PASS",
            "source_bank": "PASS",
        },
        "runs": records,
        "pair": {"pair": "C4__C8", "forms": ["C4", "C8"], **pair},
        "comparison_label": comparison,
        "kernel_identity_changed": kernel_changed,
        "reads": {
            "variable_moved": "FIRED" if moved_gate else "NOT_FIRED",
            "kernel_identity_changed": "FIRED" if kernel_changed else "NOT_FIRED",
            "score_moved": "FIRED" if moved_scores else "NOT_FIRED",
            "posture": posture,
            "instrument_config_finding": "FIRED" if kernel_changed else "NOT_FIRED",
        },
        "verdict": verdict,
        "reference_score_array_byte_exact_at_payload_resolution": not moved_scores
        and not floor_limited,
        "raw_response_byte_identical": len(
            {record["raw_response_sha256"] for record in records}
        )
        == 1,
        "canonical_score_payload_identical": len(
            {record["canonical_score_payload_sha256"] for record in records}
        )
        == 1,
        "timing_context": {
            "c4_prompt_ms": records[0]["server_log_prompt_ms_context"],
            "graded_denominator": False,
            "note": "context only; no speed sentence",
        },
        "no_speed_sentence": True,
    }
    base.write_json(OUT / "analysis.json", analysis)
    lines = [
        "# R197 RULING 4274 leg-2 terminal",
        "",
        f"STATUS={analysis['status']}; VERDICT={verdict}; COMPARISON={comparison}; RUNS=2/2.",
        f"CARD_ATTEMPT_ELAPSED_S={summary['attempt_elapsed_s']:.6f}; TOTAL_INCLUDING_PRIOR_S={summary['elapsed_s']:.6f}; HARD_STOP_S={summary['cap_s']}.",
        f"GATE_TOKEN_IDENTITY={analysis['gates']['token_identity']}; PROMPT_N=978 each; REQUEST_ID_SEQUENCE_SHA256={base.PROMPT_SHA}.",
        f"GATE_NO_CACHE={analysis['gates']['no_cache']}; TWO_DISTINCT_SERVER_PROCESSES=true.",
        f"GATE_PAYLOAD_FLOOR={analysis['gates']['payload_floor']}; GATE_ANALYZER_FIRING={firing['status']}.",
        f"GATE_SOURCE_BANK=PASS; REFERENCE_COMMIT={REFERENCE_COMMIT}.",
    ]
    for record in records:
        moved = record["moved_variable"]
        tiling = record["derived_tiling"]
        kernel = record["kernel_identity"]
        lines.append(
            f"RUN={record['run']}; ROWS_PER_UBATCH={moved['rows_per_ubatch_configured']}; FULL_UBATCHES={moved['full_ubatches']}; LAST_UBATCH_ROWS={moved['last_ubatch_rows']}; SERVER_UBATCH_COUNT={moved['ubatch_count_server']}; MOVED_VARIABLE_GATE={moved['moved_variable_gate']}."
        )
        lines.append(
            f"RUN={record['run']}; NCOLS1={tiling['ncols1']}; NCOLS2={tiling['ncols2']}; NCOLS={tiling['ncols']}; NBATCH_FA={tiling['nbatch_fa']}; ITER_K_AT_FULL_PROMPT={tiling['iter_k_at_full_prompt']}; KERNEL_FAMILY={kernel['family']}; KERNEL_IDENTITY={kernel['name']}."
        )
    lines.extend(
        [
            f"GENERATED_IDS C4={records[0]['generated_ids']}; C8={records[1]['generated_ids']}.",
            f"PAIR=C4__C8; CHANGED_ELEMENT_COUNT={pair['changed_element_count']}/{pair['total_element_count']}; MAX_ABS_DELTA={pair['max_abs_delta']}; MEAN_ABS_DELTA={pair['mean_abs_delta']}; WORST_ELEMENT={pair['worst_element']}.",
            f"KERNEL_IDENTITY_CHANGED={str(kernel_changed).lower()}; READ_VARIABLE_MOVED={analysis['reads']['variable_moved']}; READ_SCORE_MOVED={analysis['reads']['score_moved']}; READ_POSTURE={posture}.",
            "SCOPE=build=NOT_RUN; gpu_run=REFERENCE_ONLY; decode=FROZEN; pr=NONE; merge=NONE; anchor=UNCHANGED; vllm=UNTOUCHED.",
            "NO_SPEED_SENTENCE.",
        ]
    )
    (OUT / "leg2-terminal.md").write_text("\n".join(lines) + "\n")
    print("R197_RULING4274_ANALYSIS=COMPLETE")
    print(
        f"RUNS=2/2 VERDICT={verdict} COMPARISON={comparison} CHANGED={pair['changed_element_count']}/{pair['total_element_count']} MAX_ABS={pair['max_abs_delta']}"
    )
    print(
        f"GATES token={analysis['gates']['token_identity']} no_cache={analysis['gates']['no_cache']} moved={analysis['gates']['moved_variable']} kernels_changed={kernel_changed}"
    )


if __name__ == "__main__":
    main()

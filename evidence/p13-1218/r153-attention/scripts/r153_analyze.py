#!/usr/bin/env python3
"""R153 gate analysis from preserved same-wheel control/candidate artifacts."""

import csv
import itertools
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else "/tmp/r153-attention").resolve()
ARMS = ("control-prefill", "candidate-prefill", "control-both", "candidate-both")
EXPECTED_HEAD = "226039ca11b4d5e206bfad8ba7f80c86e0a93f57"
EXPECTED_MD5 = "d1e936ff4f1df78e38c46354023ea8e1"
ACCEPTED_SET = [152.378, 154.119, 154.631, 155.810, 156.367, 157.832]


def load_arm(name):
    return json.loads((ROOT / "results" / f"{name}.json").read_text())


def steady(payload):
    return [
        r for r in payload.get("reps", []) if not r.get("cold") and not r.get("error")
    ]


def trace_path(arm):
    paths = sorted((ROOT / "traces" / arm).rglob("*_kernel_trace.csv"))
    if len(paths) != 1:
        raise RuntimeError(f"{arm}: expected one kernel trace, found {len(paths)}")
    return paths[0]


def trace_rows(path):
    with path.open(errors="replace", newline="") as handle:
        return [r for r in csv.DictReader(handle) if r.get("Kind") == "KERNEL_DISPATCH"]


def duration_ms(row):
    return max(0, int(row["End_Timestamp"]) - int(row["Start_Timestamp"])) / 1e6


def is_matrix(name):
    value = name.lower()
    return "cijk_" in value or "qmm_wmma_dense" in value


def is_unpack(name):
    value = name.lower()
    return "affine_dequantize_packed" in value or "affine_dequantize_tiled_64" in value


def is_qmv(name):
    return "qmv_wide_kernel" in name.lower()


def clean_passes(arm, payload):
    rows = trace_rows(trace_path(arm))
    passes = []
    for record in steady(payload):
        selected = [
            r
            for r in rows
            if record["start_ns"] <= int(r["Start_Timestamp"]) <= record["end_ns"]
        ]
        selected.sort(key=lambda r: int(r["Start_Timestamp"]))
        if not selected:
            raise RuntimeError(f"{arm}: empty trace window")
        gaps = [
            (int(second["Start_Timestamp"]) - int(first["End_Timestamp"]), index)
            for index, (first, second) in enumerate(itertools.pairwise(selected))
        ]
        if not gaps:
            raise RuntimeError(f"{arm}: insufficient trace rows")
        _, index = max(gaps)
        boundary = index + 1
        prefill = selected[:boundary]
        matrix_launches = sum(is_matrix(r.get("Kernel_Name") or "") for r in prefill)
        if len(prefill) != 666 or matrix_launches != 125:
            raise RuntimeError(
                f"{arm}: clean-boundary gate rows={len(prefill)} matrix={matrix_launches}"
            )
        classes = defaultdict(lambda: [0, 0.0])
        exact = defaultdict(lambda: [0, 0.0])
        for row in prefill:
            name = row.get("Kernel_Name") or "(unnamed)"
            value = name.lower()
            if is_matrix(name):
                cls = "matrix"
            elif is_unpack(name) or "dequant" in value or "quantize" in value:
                cls = "weight_unpack_dequant"
            elif any(
                token in value for token in ("sdpa", "attention", "flash", "logsumexp")
            ):
                cls = "attention"
            elif any(
                token in value
                for token in ("copy", "slice", "gather", "staging", "fillbuffer")
            ):
                cls = "copies_staging"
            else:
                cls = "other"
            classes[cls][0] += 1
            classes[cls][1] += duration_ms(row)
            exact[(cls, name)][0] += 1
            exact[(cls, name)][1] += duration_ms(row)
        passes.append(
            {
                "rep": record.get("rep"),
                "rows": len(prefill),
                "decode_rows_excluded": len(selected) - boundary,
                "matrix_launches": matrix_launches,
                "classes": classes,
                "exact": exact,
            }
        )
    if len(passes) != 3:
        raise RuntimeError(f"{arm}: expected three steady passes, got {len(passes)}")
    return passes


def aggregate(passes, exact=False):
    keys = set()
    for item in passes:
        keys.update(item["exact" if exact else "classes"])
    result = []
    for key in sorted(keys, key=str):
        values = [
            item["exact" if exact else "classes"].get(key, [0, 0.0]) for item in passes
        ]
        launches = [v[0] for v in values]
        times = [v[1] for v in values]
        row = {
            "launches_total": sum(launches),
            "gpu_ms_total": sum(times),
            "launches_per_pass": sum(launches) / len(passes),
            "gpu_ms_per_pass": sum(times) / len(passes),
            "median_launches_per_pass": statistics.median(launches),
            "median_gpu_ms_per_pass": statistics.median(times),
        }
        if exact:
            row.update({"class": key[0], "kernel_name": key[1]})
        else:
            row["class"] = key
        result.append(row)
    return result


def all_trace_mechanism(arm):
    payload = load_arm(arm)
    rows = trace_rows(trace_path(arm))
    output_passes = 2 if payload.get("output_gate", {}).get("count") == 8 else 0
    windows = len(payload.get("reps", [])) + output_passes
    result = {"trace_pass_windows": windows, "classes": {}}
    for label, predicate in (
        ("matrix", is_matrix),
        ("unpack", is_unpack),
        ("qmv", is_qmv),
    ):
        selected = [r for r in rows if predicate(r.get("Kernel_Name") or "")]
        result["classes"][label] = {
            "kernel_names": sorted({r.get("Kernel_Name") or "" for r in selected}),
            "launches_total": len(selected),
            "gpu_ms_total": sum(duration_ms(r) for r in selected),
            "launches_per_trace_window": len(selected) / windows,
            "gpu_ms_per_trace_window": sum(duration_ms(r) for r in selected) / windows,
        }
    return result


def wall_summary(payload):
    s = payload["steady"]
    return {
        "steady_n": s["n"],
        "median_ms": s["median_ms"],
        "median_full_ms": s["median_full_ms"],
        "median_decode_ms": s["median_decode_ms"],
        "decode_tok_s": s["decode_tok_s"],
        "walls_ms": s["walls_ms"],
        "full_walls_ms": s["full_walls_ms"],
        "decode_walls_ms": s["decode_walls_ms"],
        "spread_ms": s["spread_ms"],
    }


def route_summary(payload):
    return [
        {
            k: r.get(k)
            for k in (
                "rep",
                "cold",
                "hits",
                "inserts",
                "evictions",
                "resident_entries",
                "resident_bytes",
                "cache_peak",
                "effective_cap",
            )
        }
        for r in payload.get("reps", [])
    ]


def identity_summary(payload):
    gate = payload.get("output_gate", {})
    return {
        "valid": payload.get("valid"),
        "complete": payload.get("complete"),
        "stream_stable": payload.get("stream_stable"),
        "stream_bank_match": payload.get("stream_bank_match"),
        "counter_layout_valid": payload.get("counter_layout_valid"),
        "generated_token_ids": gate.get("generated_token_ids"),
        "stream_sha": gate.get("stream_sha"),
        "logits_sha256": gate.get("logits_sha256"),
        "rep_stream_shas": sorted(
            {r.get("stream_sha") for r in payload.get("reps", [])}
        ),
        "rep_generated_token_counts": [
            len(r.get("generated_token_ids", [])) for r in payload.get("reps", [])
        ],
    }


def json_safe(value):
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [json_safe(item) for item in value]
    if isinstance(value, tuple):
        return [json_safe(item) for item in value]
    return value


def main():
    payloads = {arm: load_arm(arm) for arm in ARMS}
    provenance = {
        "expected_head": EXPECTED_HEAD,
        "expected_wheel_so_md5": EXPECTED_MD5,
        "arms": {
            arm: {
                "repo_head": p.get("repo_head"),
                "wheel_so_md5": p.get("wheel_so_md5"),
                "prompt_tokens": p.get("prompt_tokens"),
                "prompt_sha256": p.get("prompt_sha256"),
                "packed_model_file_bytes": p.get("packed_model_file_bytes"),
                "job_form": p.get("job_form"),
            }
            for arm, p in payloads.items()
        },
    }
    provenance["pass"] = (
        all(
            p.get("repo_head") == EXPECTED_HEAD
            and p.get("wheel_so_md5") == EXPECTED_MD5
            for p in payloads.values()
        )
        and len({p.get("prompt_sha256") for p in payloads.values()}) == 1
    )

    clean = {
        arm: clean_passes(arm, payloads[arm])
        for arm in ("control-prefill", "candidate-prefill")
    }
    clean_aggregate = {arm: aggregate(passes) for arm, passes in clean.items()}
    clean_exact = {arm: aggregate(passes, exact=True) for arm, passes in clean.items()}
    all_mechanism = {
        arm: all_trace_mechanism(arm)
        for arm in ("control-prefill", "candidate-prefill")
    }

    def class_value(arm, cls):
        return next(row for row in clean_aggregate[arm] if row["class"] == cls)

    control_matrix = class_value("control-prefill", "matrix")
    candidate_matrix = class_value("candidate-prefill", "matrix")
    control_unpack = class_value("control-prefill", "weight_unpack_dequant")
    candidate_unpack = class_value("candidate-prefill", "weight_unpack_dequant")
    control_all = all_mechanism["control-prefill"]["classes"]
    candidate_all = all_mechanism["candidate-prefill"]["classes"]
    control_resident = [
        r.get("resident_bytes") for r in steady(payloads["control-prefill"])
    ]
    candidate_resident = [
        r.get("resident_bytes") for r in steady(payloads["candidate-prefill"])
    ]
    control_cijk_launches = sum(
        row["launches_total"]
        for row in clean_exact["control-prefill"]
        if row["class"] == "matrix" and "cijk_" in row["kernel_name"].lower()
    )
    candidate_cijk_launches = sum(
        row["launches_total"]
        for row in clean_exact["candidate-prefill"]
        if row["class"] == "matrix" and "cijk_" in row["kernel_name"].lower()
    )
    mechanism_gate = {
        "dequant_staging_shrink_or_disappear": candidate_all["unpack"]["launches_total"]
        < control_all["unpack"]["launches_total"],
        "full_width_cache_disappear": all(v == 0 for v in candidate_resident)
        and any(v > 0 for v in control_resident),
        "cijk_family_shrink": candidate_cijk_launches < control_cijk_launches,
        "cijk_launches_total": {
            "control": control_cijk_launches,
            "candidate": candidate_cijk_launches,
        },
        "qmv_wide_not_shrink": candidate_all["qmv"]["launches_total"]
        >= control_all["qmv"]["launches_total"],
        "clean_prefill_unpack_launches_per_pass": {
            "control": control_unpack["launches_per_pass"],
            "candidate": candidate_unpack["launches_per_pass"],
        },
        "all_trace": {"control": control_all, "candidate": candidate_all},
        "clean_matrix": {"control": control_matrix, "candidate": candidate_matrix},
        "clean_unpack": {"control": control_unpack, "candidate": candidate_unpack},
        "resident_bytes_steady": {
            "control": control_resident,
            "candidate": candidate_resident,
        },
    }
    mechanism_gate["pass"] = all(
        mechanism_gate[k]
        for k in (
            "dequant_staging_shrink_or_disappear",
            "full_width_cache_disappear",
            "cijk_family_shrink",
            "qmv_wide_not_shrink",
        )
    )

    identities = {arm: identity_summary(payloads[arm]) for arm in ARMS}
    unprofiled_stream_match = (
        identities["control-both"]["stream_sha"]
        == identities["candidate-both"]["stream_sha"]
        and identities["control-both"]["generated_token_ids"]
        == identities["candidate-both"]["generated_token_ids"]
    )
    unprofiled_logits_match = (
        identities["control-both"]["logits_sha256"]
        == identities["candidate-both"]["logits_sha256"]
    )
    profiled_stream_match = (
        identities["control-prefill"]["stream_sha"]
        == identities["candidate-prefill"]["stream_sha"]
        and identities["control-prefill"]["generated_token_ids"]
        == identities["candidate-prefill"]["generated_token_ids"]
    )
    profiled_logits_match = (
        identities["control-prefill"]["logits_sha256"]
        == identities["candidate-prefill"]["logits_sha256"]
    )
    identity_gate = {
        "basis": "same-wheel unprofiled control-both/candidate-both output gate; profiled pair retained as context",
        "unprofiled_token_stream_match": unprofiled_stream_match,
        "unprofiled_logits_digest_match": unprofiled_logits_match,
        "profiled_token_stream_match": profiled_stream_match,
        "profiled_logits_digest_match": profiled_logits_match,
        "pass": unprofiled_stream_match and unprofiled_logits_match,
        "note": "stream_bank_match=false on 512-token arms is expected because the pin is for the one-token form; direct same-form control/candidate comparison is used",
    }

    walls = {
        "profiled_prefill": {
            arm: wall_summary(payloads[arm])
            for arm in ("control-prefill", "candidate-prefill")
        },
        "unprofiled_both_prefill": {
            arm: {
                "median_prefill_ms": statistics.median(
                    [r.get("prefill_wall_ms") for r in steady(payloads[arm])]
                ),
                "prefill_walls_ms": [
                    r.get("prefill_wall_ms") for r in steady(payloads[arm])
                ],
            }
            for arm in ("control-both", "candidate-both")
        },
        "unprofiled_both_decode": {
            arm: wall_summary(payloads[arm])
            for arm in ("control-both", "candidate-both")
        },
        "accepted_set_ms": ACCEPTED_SET,
        "accepted_set_min_ms": min(ACCEPTED_SET),
        "accepted_set_max_ms": max(ACCEPTED_SET),
    }
    unprofiled_control_wall = walls["unprofiled_both_prefill"]["control-both"][
        "median_prefill_ms"
    ]
    unprofiled_candidate_wall = walls["unprofiled_both_prefill"]["candidate-both"][
        "median_prefill_ms"
    ]
    profiled_control_wall = walls["profiled_prefill"]["control-prefill"]["median_ms"]
    profiled_candidate_wall = walls["profiled_prefill"]["candidate-prefill"][
        "median_ms"
    ]
    wall_gate = {
        "basis": "unprofiled same-session prefill component; profiled pair is context",
        "accepted_set_range_ms": [min(ACCEPTED_SET), max(ACCEPTED_SET)],
        "control_median_ms": unprofiled_control_wall,
        "candidate_median_ms": unprofiled_candidate_wall,
        "control_within_accepted_set": min(ACCEPTED_SET)
        <= unprofiled_control_wall
        <= max(ACCEPTED_SET),
        "candidate_within_accepted_set": min(ACCEPTED_SET)
        <= unprofiled_candidate_wall
        <= max(ACCEPTED_SET),
        "profiled_control_median_ms": profiled_control_wall,
        "profiled_candidate_median_ms": profiled_candidate_wall,
        "pass": min(ACCEPTED_SET) <= unprofiled_candidate_wall <= max(ACCEPTED_SET),
        "label_if_fail": "BASELINE_REGRESSION",
    }

    class_gate = {
        "basis": "three clean steady prefill passes; largest inter-kernel gap; cold and decode rows excluded",
        "control_matrix_ms_per_pass": control_matrix["gpu_ms_per_pass"],
        "candidate_matrix_ms_per_pass": candidate_matrix["gpu_ms_per_pass"],
        "control_unpack_ms_per_pass": control_unpack["gpu_ms_per_pass"],
        "candidate_unpack_ms_per_pass": candidate_unpack["gpu_ms_per_pass"],
        "candidate_matrix_fall": candidate_matrix["gpu_ms_per_pass"]
        < control_matrix["gpu_ms_per_pass"],
        "candidate_combined_fall": (
            candidate_matrix["gpu_ms_per_pass"] + candidate_unpack["gpu_ms_per_pass"]
        )
        < (control_matrix["gpu_ms_per_pass"] + control_unpack["gpu_ms_per_pass"]),
        "pass": candidate_matrix["gpu_ms_per_pass"] < control_matrix["gpu_ms_per_pass"],
    }

    gates = {
        "provenance": provenance["pass"],
        "mechanism": mechanism_gate["pass"],
        "matrix_class_fall": class_gate["pass"],
        "phi4_wall_acceptance": wall_gate["pass"],
        "stream_bit_identical": identity_gate["unprofiled_token_stream_match"]
        and identity_gate["profiled_token_stream_match"],
        "route_counters_printed": all(
            all(k in r for k in ("hits", "inserts", "evictions", "resident_bytes"))
            for p in payloads.values()
            for r in p.get("reps", [])
        ),
        "both_legs_measured": all(
            p.get("complete") and p.get("valid") for p in payloads.values()
        ),
        "precision_bit_exact": identity_gate["pass"],
    }
    status = "R153_GATE_PASS" if all(gates.values()) else "R153_GATE_FAIL"
    analysis = {
        "status": status,
        "provenance": provenance,
        "arm_validity": {
            arm: {
                k: payloads[arm].get(k)
                for k in (
                    "valid",
                    "complete",
                    "stream_stable",
                    "stream_bank_match",
                    "counter_layout_valid",
                )
            }
            for arm in ARMS
        },
        "identity": {"arms": identities, "gate": identity_gate},
        "walls": walls,
        "wall_gate": wall_gate,
        "clean_trace": {
            arm: {
                "passes": passes,
                "classes": clean_aggregate[arm],
                "exact": clean_exact[arm],
            }
            for arm, passes in clean.items()
        },
        "mechanism": mechanism_gate,
        "class_gate": class_gate,
        "route_counters": {arm: route_summary(payloads[arm]) for arm in ARMS},
        "gates": gates,
        "scope": {
            "build": True,
            "product_change": "PACKED_OPT_IN",
            "answer_key_change": "NONE",
            "pr": "NONE",
            "merge": "NONE",
            "vllm": "UNTOUCHED",
        },
    }
    out = ROOT / "r153-analysis.json"
    out.write_text(json.dumps(json_safe(analysis), indent=2, sort_keys=True) + "\n")
    print(
        json.dumps(
            {
                "status": status,
                "gates": gates,
                "identity_gate": identity_gate,
                "wall_gate": wall_gate,
                "class_gate": class_gate,
                "mechanism_pass": mechanism_gate["pass"],
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())

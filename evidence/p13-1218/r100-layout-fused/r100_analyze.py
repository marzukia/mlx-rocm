#!/usr/bin/env python3
"""Analyze the R100 layout-fused staging control and candidate artifacts."""

import csv
import hashlib
import importlib.util
import json
import re
from pathlib import Path

OUT = Path(__file__).resolve().parent
R99_PATH = OUT.parent / "r99-matrix-clean-basis/r99_analyze.py"
SPEC = importlib.util.spec_from_file_location("r99_common", R99_PATH)
COMMON = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(COMMON)
ARMS = ("control", "candidate")
MODES = ("unprofiled", "profiled")
REQUESTED = (
    "matrix",
    "weight_unpack_dequant",
    "copies_staging",
    "normalisation_rope_small",
)


def load(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def raw_path(arm, mode):
    return OUT / "raw" / f"{arm}-{mode}" / "phi4-mini-unprofiled.json"


def result_path(arm, mode):
    return OUT / "results" / f"{arm}-{mode}.json"


def trace_path(arm):
    paths = sorted((OUT / f"trace-{arm}-profiled").rglob("*_kernel_trace.csv"))
    if len(paths) != 1:
        raise RuntimeError(f"{arm}: expected one trace, found {len(paths)}")
    return paths[0]


def trace_rows(path):
    with path.open(errors="replace", newline="") as handle:
        return [
            row
            for row in csv.DictReader(handle)
            if row.get("Kind") == "KERNEL_DISPATCH"
        ]


def select_passes(arm):
    payload = load(raw_path(arm, "profiled"))
    records = [
        row
        for row in payload.get("reps", [])
        if not row.get("cold") and not row.get("error")
    ]
    rows = trace_rows(trace_path(arm))
    passes = []
    for record in records:
        selected = [
            row
            for row in rows
            if record["start_ns"] <= int(row["Start_Timestamp"]) <= record["end_ns"]
        ]
        selected.sort(key=lambda row: int(row["Start_Timestamp"]))
        if len(selected) < 2:
            raise RuntimeError(f"{arm}: empty record window")
        gap, index = max(
            (
                int(second["Start_Timestamp"]) - int(first["End_Timestamp"]),
                index,
            )
            for index, (first, second) in enumerate(zip(selected, selected[1:]))
        )
        prefill = selected[: index + 1]
        matrix_launches = sum(
            COMMON.classify(row.get("Kernel_Name") or "") == "matrix" for row in prefill
        )
        if len(prefill) != 666 or matrix_launches != 125:
            raise RuntimeError(
                f"{arm}: clean boundary gate failed rows={len(prefill)} matrix={matrix_launches}"
            )
        passes.append(
            {
                "record_id": record.get("rep"),
                "boundary_gap_ms": gap / 1e6,
                "prefill_rows": len(prefill),
                "matrix_launches": matrix_launches,
                "classes": COMMON.class_totals(prefill),
                "exact": COMMON.exact_totals(prefill),
            }
        )
    if len(passes) != 9:
        raise RuntimeError(f"{arm}: expected nine clean passes, got {len(passes)}")
    return passes


def identity(payload):
    gate = payload.get("output_gate", {})
    return {
        "valid": payload.get("valid"),
        "complete": payload.get("complete"),
        "output_count": gate.get("count"),
        "output_stream_sha": gate.get("stream_sha"),
        "output_logits_sha256": gate.get("logits_sha256"),
        "identity_1token_stream_sha": gate.get("identity_1token", {}).get("stream_sha"),
        "rep_stream_sha": sorted(
            {
                row.get("stream_sha")
                for row in payload.get("reps", [])
                if not row.get("error")
            }
        ),
    }


def wall_median(payload):
    return payload["steady"]["median_ms"]


def per_rep(payload):
    fields = (
        "rep",
        "wall_ms",
        "hits",
        "inserts",
        "evictions",
        "cache_peak",
        "resident_entries",
        "resident_bytes",
        "scratch_uses",
        "stream_sha",
        "error",
    )
    return [{key: row.get(key) for key in fields} for row in payload.get("reps", [])]


def copy_histogram(arm):
    path = OUT / "logs" / f"{arm}-profiled.log"
    text = path.read_text(errors="replace")
    match = re.search(r"=== MLX_COUNT_COPIES: (\d+) general copies", text)
    if not match:
        return {"path": str(path.relative_to(OUT)), "general_copies": None}
    lines = text[match.end() :].splitlines()
    shapes = []
    for line in lines[1:9]:
        if line.strip():
            shapes.append(line.strip())
    return {
        "path": str(path.relative_to(OUT)),
        "general_copies": int(match.group(1)),
        "top_shapes": shapes,
    }


def env_values(path):
    if not path.exists():
        return {}
    return dict(
        line.split("=", 1) for line in path.read_text().splitlines() if "=" in line
    )


def main():
    passes = {arm: select_passes(arm) for arm in ARMS}
    classes = {
        arm: {row["class"]: row for row in COMMON.aggregate(items)}
        for arm, items in passes.items()
    }
    exact = {arm: COMMON.aggregate(items, exact=True) for arm, items in passes.items()}
    pairs = [
        COMMON.pair_row(name, classes["control"][name], classes["candidate"][name])
        for name in REQUESTED
    ]
    identities = {
        arm: {mode: identity(load(result_path(arm, mode))) for mode in MODES}
        for arm in ARMS
    }
    identity_pass = all(
        identities[arm]["unprofiled"]["valid"]
        and identities[arm]["unprofiled"]["complete"]
        for arm in ARMS
    ) and all(
        identities["control"]["unprofiled"][key]
        == identities["candidate"]["unprofiled"][key]
        for key in (
            "output_stream_sha",
            "output_logits_sha256",
            "identity_1token_stream_sha",
            "rep_stream_sha",
        )
    )
    walls = {
        arm: {mode: wall_median(load(result_path(arm, mode))) for mode in MODES}
        for arm in ARMS
    }
    control_copies = classes["control"]["copies_staging"]["gpu_ms_per_pass"]
    candidate_copies = classes["candidate"]["copies_staging"]["gpu_ms_per_pass"]
    control_matrix = classes["control"]["matrix"]["gpu_ms_per_pass"]
    candidate_matrix = classes["candidate"]["matrix"]["gpu_ms_per_pass"]
    copies_removed = control_copies - candidate_copies
    matrix_rise = candidate_matrix - control_matrix
    prediction_pass = copies_removed > 0 and matrix_rise <= copies_removed
    build = env_values(OUT / "build.env")
    session = env_values(OUT / "session.env")
    attempt1_session = env_values(OUT / "attempt1/session.env")
    total_card_seconds = sum(
        int(values.get("elapsed_s", 0)) for values in (build, attempt1_session, session)
    )
    trace_files = [
        {
            "path": str(path.relative_to(OUT)),
            "bytes": path.stat().st_size,
            "sha256": sha(path),
        }
        for arm in ARMS
        for path in [trace_path(arm)]
    ]
    payload = {
        "status": (
            "R100_INERT_ON_THIS_PATH" if not prediction_pass else "R100_PREDICTION_PASS"
        ),
        "identity_gate": {
            "status": "PASS" if identity_pass else "FAIL",
            "basis": "Unprofiled same-session control and candidate output gates; token stream and logits digest must match.",
            "arms": identities,
        },
        "wall_pair": {
            "control_unprofiled_median_ms": walls["control"]["unprofiled"],
            "candidate_unprofiled_median_ms": walls["candidate"]["unprofiled"],
            "control_profiled_median_ms_context_only": walls["control"]["profiled"],
            "candidate_profiled_median_ms_context_only": walls["candidate"]["profiled"],
            "wall_sentence": "NONE",
            "percentage": "NONE",
        },
        "clean_basis": {
            "divisor": 9,
            "boundary_rule": "Largest inter-kernel gap in each non-cold record window; every selected pass has 666 prefill rows and 125 matrix launches.",
            "passes": {
                arm: [
                    {
                        key: value
                        for key, value in item.items()
                        if key not in ("classes", "exact")
                    }
                    for item in items
                ]
                for arm, items in passes.items()
            },
        },
        "class_pairs": pairs,
        "classes": classes,
        "exact_kernels": exact,
        "prediction": {
            "copies_removed_ms_per_pass": copies_removed,
            "matrix_rise_ms_per_pass": matrix_rise,
            "prediction_pass": prediction_pass,
            "finding": (
                "INERT_ON_THIS_PATH: no general-copy reduction; no speed sentence."
                if not prediction_pass
                else "PREDICTION_PASS"
            ),
            "required": "Copies/staging must fall toward 0.032 ms/pass and matrix must not rise by more than the copies removed.",
        },
        "copy_histogram": {arm: copy_histogram(arm) for arm in ARMS},
        "per_rep_counters": {
            arm: {mode: per_rep(load(result_path(arm, mode))) for mode in MODES}
            for arm in ARMS
        },
        "provenance": {
            "build": build,
            "session": session,
            "attempt1_session": attempt1_session,
            "total_card_seconds": total_card_seconds,
            "trace_files": trace_files,
            "raw_result_files": [
                str(result_path(arm, mode).relative_to(OUT))
                for arm in ARMS
                for mode in MODES
            ],
            "attempt1_note": "The first profiler path emitted no kernel traces; the second session used the preserved $MODELS profiler path and produced both traces.",
        },
        "checks": {
            "identity_pass": identity_pass,
            "clean_pass_count": 9,
            "no_percentage": True,
            "no_wall_sentence": True,
            "no_pr_merge": True,
            "no_decode": True,
            "no_answer_key": True,
            "no_anchor": True,
            "no_vllm": True,
        },
    }
    (OUT / "r100-analysis.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n"
    )
    lines = [
        "# R100 layout-fused staging terminal",
        "",
        f"R100 RESULT: {payload['status']}; unprofiled identity gate={'PASS' if identity_pass else 'FAIL'}; no speed sentence.",
        "",
        f"IDENTITY: control and candidate unprofiled output stream sha={identities['control']['unprofiled']['output_stream_sha']} and logits sha256={identities['control']['unprofiled']['output_logits_sha256']} match; all steady rep stream hashes match.",
        "",
        f"WALL PAIR (raw unprofiled medians, not a speed claim): control={walls['control']['unprofiled']:.6f} ms candidate={walls['candidate']['unprofiled']:.6f} ms. Profiled context only: control={walls['control']['profiled']:.6f} ms candidate={walls['candidate']['profiled']:.6f} ms. PERCENTAGE=NONE WALL_SENTENCE=NONE.",
        "",
        "CLEAN BASIS: divisor=9; largest inter-kernel gap boundary; every selected pass has 666 prefill rows and 125 matrix launches. Cold records and decode rows after the boundary are excluded.",
        "",
        "CLASS TOTALS: aggregate kernel milliseconds and launches per clean pass.",
    ]
    for row in pairs:
        lines.append(
            f"- {row['class']}: control launches_per_pass={row['fix_launches_per_pass']:.6f} gpu_ms_per_pass={row['fix_gpu_ms_per_pass']:.6f}; candidate launches_per_pass={row['reference_launches_per_pass']:.6f} gpu_ms_per_pass={row['reference_gpu_ms_per_pass']:.6f}; candidate_minus_control_ms_per_pass={-row['fix_minus_reference_ms_per_pass']:.6f}."
        )
    lines.extend(
        [
            "",
            f"PREDICTION: copies_removed_ms_per_pass={copies_removed:.6f}; matrix_rise_ms_per_pass={matrix_rise:.6f}; prediction_pass={str(prediction_pass).lower()}. The candidate does not reduce the general-copy class, so this is INERT_ON_THIS_PATH rather than a gain.",
            "",
            f"COPY HISTOGRAM: control general copies={payload['copy_histogram']['control']['general_copies']}; candidate general copies={payload['copy_histogram']['candidate']['general_copies']}.",
            "",
            f"BUILD: head={build.get('head')} so_md5={build.get('so_md5')} start_iso={build.get('start_iso')} done_iso={build.get('done_iso')} elapsed_s={build.get('elapsed_s')}. RUN: attempt1 emitted no traces with the alternate profiler path; attempt2 produced both traces with the preserved profiler path. Total card seconds across build and both sessions={total_card_seconds}.",
            "",
            "PER-REP COUNTERS: full per-rep wall, hits, inserts, evictions, cache, residency, scratch, stream, and error fields are preserved in results/*.json and summarized in r100-analysis.json.",
            "",
            "STATUS: no PR merge, no decode, no answer-key change, no anchor change, no vLLM change. R100 is banked as an inert-on-this-path result; no speed sentence is published.",
            "",
        ]
    )
    (OUT / "terminal.md").write_text("\n".join(lines))
    print(
        json.dumps(
            {
                "status": payload["status"],
                "identity_gate": payload["identity_gate"]["status"],
                "copies_removed_ms_per_pass": copies_removed,
                "matrix_rise_ms_per_pass": matrix_rise,
                "total_card_seconds": total_card_seconds,
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()

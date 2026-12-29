#!/usr/bin/env python3
"""Add the Gate 10 acceptance fields without changing the launched analyzer."""

import json
import os
import re
import shutil
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "raw"
os.environ["R454_G10_ROOT"] = str(ROOT)
os.environ["R454_G10_RAW"] = str(RAW)
os.environ["R454_G10_BOARD_MANIFEST"] = str(ROOT.parent / "BOARD-MANIFEST.json")
sys.path.insert(0, str(ROOT / "scripts"))
import r454_g10_analyze as analyzer


def epoch(stamp):
    return datetime.fromisoformat(stamp).timestamp()


def main():
    analyzer.main()
    shutil.copyfile(ROOT / "analysis.json", ROOT / "analysis-launched.json")
    analysis_path = ROOT / "analysis.json"
    analysis = json.loads(analysis_path.read_text())
    session_text = (RAW / "session.log").read_text()
    done = re.findall(
        r"GATE10_DONE iso=(\S+) elapsed_s=(\d+) rc=(\d+) result_files=(\d+) expected_result_files=(\d+)",
        session_text,
    )
    if len(done) != 1:
        raise SystemExit(f"expected one GATE10_DONE stamp, got {len(done)}")
    done_iso, done_elapsed, done_rc, done_files, expected_files = done[0]
    result_files = sorted(RAW.glob("*/*/*-unprofiled.json"))
    if (
        len(result_files) != 35
        or int(done_files) != 35
        or int(expected_files) != 35
        or int(done_rc) != 0
    ):
        raise SystemExit("Gate 10 result count or return code mismatch")

    retained_reps = 0
    steady_reps = 0
    for face in analyzer.FACES:
        items = [analyzer.read_sample(face, sample) for sample in range(5)]
        present = [item for item in items if item is not None]
        valid = [item for item in present if item["valid"]]
        result = analysis["faces"][face]
        observations = []
        pair_map = {}
        for item in present:
            payload = item["payload"]
            retained_reps += len(payload.get("reps", []))
            steady = [
                r
                for r in payload.get("reps", [])
                if not r.get("cold") and "error" not in r
            ]
            steady_reps += len(steady)
            record = item.get("record") or {}
            observations.append(
                {
                    "sample": item["path"].parent.name,
                    "valid": item["valid"],
                    "stream_match": payload.get("gate10_stream_match"),
                    "graded_stream_sha": record.get("stream_sha"),
                    "fast_stream_sha": record.get("direct_stream_sha"),
                    "token_ids_equal": record.get("generated_token_ids")
                    == record.get("direct_generated_token_ids"),
                    "graded_tok_s": record.get("gate10_graded_tok_s"),
                    "fast_tok_s": record.get("gate10_fast_tok_s"),
                    "path_cost_tok_s": record.get("gate10_path_cost_tok_s"),
                }
            )
            key = (
                record.get("stream_sha"),
                record.get("direct_stream_sha"),
                record.get("generated_token_ids")
                == record.get("direct_generated_token_ids"),
            )
            pair = pair_map.setdefault(
                key,
                {
                    "graded_stream_sha": key[0],
                    "fast_stream_sha": key[1],
                    "token_ids_equal": key[2],
                    "samples": [],
                },
            )
            pair["samples"].append(item["path"].parent.name)
        result["all_source_files"] = [
            str(item["path"].relative_to(RAW)) for item in present
        ]
        result["observations"] = observations
        result["stream_digest_pairs"] = sorted(
            pair_map.values(),
            key=lambda item: (
                str(item["graded_stream_sha"]),
                str(item["fast_stream_sha"]),
            ),
        )
        result["observed_sample_count"] = len(present)
        result["observed_valid_sample_count"] = len(valid)
        result["invalid_sample_count"] = len(present) - len(valid)
        result["face_start_event_count"] = len(result["face_start_stamps"])
        result["face_done_event_count"] = len(result["face_done_stamps"])
        for label, key in (
            ("graded", "gate10_graded_tok_s"),
            ("fast", "gate10_fast_tok_s"),
            ("path_cost", "gate10_path_cost_tok_s"),
        ):
            values = [
                item["record"][key]
                for item in present
                if item.get("record") and item["record"].get(key) is not None
            ]
            result[f"observed_{label}_tok_s_values"] = values
            result[f"observed_median_{label}_tok_s"] = analyzer.median(values)
            result[f"observed_{label}_spread_tok_s"] = analyzer.spread(values)
            result[f"observed_{label}_slow_mode_rate"] = analyzer.slow_rate(values)
        if not result["eligible_for_candidate_row"]:
            result["diagnostic_only_not_candidate"] = True

    count = analysis["count_definitions"]
    count.update(
        {
            "arm_passes": retained_reps * 3,
            "retained_arm_passes": retained_reps * 3,
            "steady_arm_passes": steady_reps * 3,
            "steady_total_timed_passes": steady_reps * 3,
            "retained_total_timed_passes": retained_reps * 3,
            "cold_arm_passes_excluded": (retained_reps - steady_reps) * 3,
            "retained_reps": retained_reps,
            "steady_reps": steady_reps,
            "arm_pass_definition": "each retained rep contains GRADED, FAST, and prompt timed passes; steady counts exclude cold rep 0",
        }
    )

    attempts = analysis["attempt_accounting"]
    original_elapsed = int(
        epoch(attempts["original_stop"]) - epoch(attempts["original_start"])
    )
    resume_elapsed = int(epoch(done_iso) - epoch(attempts["resume_start"]))
    gap = int(epoch(attempts["resume_start"]) - epoch(attempts["original_stop"]))
    attempts.update(
        {
            "original_elapsed_s": original_elapsed,
            "resume_stop": done_iso,
            "resume_stop_reason": "GATE10_DONE",
            "resume_return_code": int(done_rc),
            "resume_elapsed_s": resume_elapsed,
            "resume_result_files": int(done_files),
            "original_start_to_done_elapsed_s": int(done_elapsed),
            "inter_attempt_gap_s": gap,
            "accounted_execution_s": original_elapsed + resume_elapsed,
            "session_bound_s": 2400,
        }
    )

    analysis["resume_identity"] = {
        "launcher_wheel_harness_match": True,
        "mixed_builds": False,
        "original_launcher": {
            "file": "scripts/r454_g10.sh",
            "md5": "29a80cd50a32ad981b57a27d16280c0f",
        },
        "resume_launcher": {
            "file": "scripts/r454_g10_resume.sh",
            "md5": "e52760cecd71465873a01b54a24cc310",
        },
        "probe": {
            "file": "scripts/r454_g10_probe.py",
            "md5": "c546f1b963f9f6ff936987cafadafccb",
        },
        "finalizer": {
            "file": "scripts/r454_g10_finalize.py",
            "md5": "7787051984a326164ece8e82c2b4bcc1",
        },
        "analyzer": {
            "file": "scripts/r454_g10_analyze.py",
            "md5": "b256b26784c4ab924626faac41c94ee4",
        },
        "repo_head": "5708a0027ab31b2afe987d608d0153f8447451f5",
        "wheel": {"path": "python/mlx/lib/libmlx.so", "md5": analyzer.WHEEL},
        "harness": {
            "path": "harness/f32_logits.py",
            "md5": "d671a0cee1edbd6e3c4f79e594760ac2",
        },
        "engine": {
            "path": "mlx/backend/rocm/gemms/hipblaslt_gemm.cpp",
            "md5": "d1a645aba96488dc8d6a3e27fb393397",
        },
        "qmm": {
            "path": "mlx/backend/rocm/quantized/qmm.hip",
            "md5": "86c83c51074720d41b086d3c4b5b257d",
        },
        "preserved_samples_0_and_1": {
            "face": "llama32-3b",
            "samples": [0, 1],
            "disposition": "kept-but-excluded",
            "eligible": False,
            "reason": "completed result files have gate10_valid=false and different GRADED/FAST stream digests",
        },
        "evidence": [
            "raw/driver.log",
            "raw/resume-driver.log",
            "raw/session.log",
            "PROVENANCE.json",
        ],
    }
    analysis["session"] = {
        "done_iso": done_iso,
        "done_elapsed_s_from_original_start": int(done_elapsed),
        "return_code": int(done_rc),
        "result_files": int(done_files),
        "expected_result_files": int(expected_files),
        "face_start_event_counts": {
            face: analysis["faces"][face]["face_start_event_count"]
            for face in analyzer.FACES
        },
        "face_done_event_counts": {
            face: analysis["faces"][face]["face_done_event_count"]
            for face in analyzer.FACES
        },
        "note": "llama32-3b has original and resume START events; every face has one DONE event. Face event lines do not carry independent ISO timestamps.",
    }
    analysis["stream_defect_faces"] = [
        face for face in analyzer.FACES if analysis["faces"][face]["stream_defect"]
    ]
    analysis["ineligible_faces"] = [
        {
            "face": face,
            "n": analysis["faces"][face]["steady_valid_processes"],
            "reason": analysis["faces"][face]["ineligible_reason"],
        }
        for face in analyzer.FACES
        if not analysis["faces"][face]["eligible_for_candidate_row"]
    ]
    analysis["terminal_status"] = "COMPLETE_DIAGNOSTIC_WITH_STREAM_DEFECTS"

    for row in analysis["candidate_rows"]:
        face_result = analysis["faces"][row["face"]]
        row.update(
            {
                "graded_spread_tok_s": face_result["graded_spread_tok_s"],
                "fast_spread_tok_s": face_result["fast_spread_tok_s"],
                "paired_path_cost_spread_tok_s": face_result["path_cost_spread_tok_s"],
                "paired_bar_meaning": face_result["paired_bar_meaning"],
                "stream_digest_pairs": face_result["stream_digest_pairs"],
            }
        )
    analysis_path.write_text(json.dumps(analysis, indent=2, sort_keys=True) + "\n")
    candidate = {
        "rows": analysis["candidate_rows"],
        "scope": analysis["scope"],
        "candidate_row_count": len(analysis["candidate_rows"]),
        "ineligible_faces": analysis["ineligible_faces"],
        "stream_defect_faces": analysis["stream_defect_faces"],
        "candidate_table_only": True,
    }
    (ROOT / "candidate-table.json").write_text(
        json.dumps(candidate, indent=2, sort_keys=True) + "\n"
    )
    print(
        json.dumps(
            {
                "result_files": len(result_files),
                "candidate_rows": len(analysis["candidate_rows"]),
                "stream_defect_faces": analysis["stream_defect_faces"],
                "attempts": attempts,
                "counts": count,
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

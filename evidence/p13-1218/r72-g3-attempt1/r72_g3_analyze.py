#!/usr/bin/env python3
"""R72 G3 identity-pair and multi-process death-rate analyzer."""

import json
import sys
from pathlib import Path

FACES = ("mistral-7b", "llama31-8b", "phi4-mini")
ARMS = ("board", "candidate")
PROCESSES = range(1, 5)
EXPECTED = {
    "mistral-7b": {
        "stream": "1f9c64a3064d39df",
        "logits": "99f46d9930f80cc168fcdec84eb3962f009c46943a231435cd5d9a5e8fb01a64",
    },
    "phi4-mini": {
        "one_stream": "3cb65cad26f0a517",
        "stream": "adc48af7fc0a03dc",
        "logits": "db90f0326f0b0c001bde9c943805ac8646ecc875015cd7b23486d16c145c2fc4",
    },
}


def allocation_error(text):
    value = str(text or "").lower()
    return any(word in value for word in ("malloc", "unable to allocate", "hbm full"))


def load_process(root, face, arm, process):
    raw = root / f"{face}-{arm}-process{process}-raw"
    payloads = sorted(raw.glob("*.json"))
    if not payloads:
        raise RuntimeError(f"missing payload for {face} {arm} process {process}")
    payload = json.loads(payloads[0].read_text())
    log_path = root / f"{face}-{arm}-process{process}-run.log"
    rc_path = root / f"{face}-{arm}-process{process}-run.rc"
    log = log_path.read_text(errors="replace") if log_path.exists() else ""
    rc = int(rc_path.read_text().strip()) if rc_path.exists() else None
    return payload, log, rc


def output_summary(payload, rc):
    gate = payload.get("output_gate", {})
    one = gate.get("identity_1token", {}) or {}
    eight = gate.get("identity_8token", {}) or {}
    return {
        "rc": rc,
        "valid": payload.get("valid"),
        "complete": payload.get("complete"),
        "identity_error": payload.get("identity_error") or payload.get("error"),
        "one_stream": one.get("stream_sha"),
        "stream": eight.get("stream_sha") or gate.get("stream_sha"),
        "logits": eight.get("logits_sha256") or gate.get("logits_sha256"),
        "tokens": eight.get("generated_token_ids") or gate.get("generated_token_ids"),
    }


def pair_check(root, face, process=1):
    board, _board_log, board_rc = load_process(root, face, "board", process)
    candidate, _candidate_log, candidate_rc = load_process(
        root, face, "candidate", process
    )
    bo = output_summary(board, board_rc)
    co = output_summary(candidate, candidate_rc)
    errors = []
    for field in ("one_stream", "stream", "logits", "tokens"):
        if bo[field] is None or co[field] is None or bo[field] != co[field]:
            errors.append(f"identity_mismatch_{field}")
    for field, expected in EXPECTED.get(face, {}).items():
        if co[field] != expected:
            errors.append(f"candidate_expected_mismatch_{field}")
    result = {
        "status": "PASS" if not errors else "FAIL_G1_EXTENDED",
        "face": face,
        "process": process,
        "errors": errors,
        "board": bo,
        "candidate": co,
        "wall_scored": False,
    }
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if not errors else 1


def process_record(root, face, arm, process):
    payload, log, rc = load_process(root, face, arm, process)
    reps = payload.get("reps", []) or []
    allocation_reps = [rep for rep in reps if allocation_error(rep.get("error"))]
    top_error = payload.get("error") or payload.get("identity_error")
    process_allocation = bool(allocation_reps) or allocation_error(top_error)
    if rc not in (0, None) and not reps and allocation_error(log):
        process_allocation = True
    summary = output_summary(payload, rc)
    summary.update(
        {
            "process": process,
            "allocation_failure": process_allocation,
            "attempted_reps": len(reps),
            "failed_reps": len(allocation_reps),
            "errors": [rep.get("error") for rep in reps if rep.get("error")],
        }
    )
    return summary, len(reps), len(allocation_reps), int(process_allocation)


def full_analysis(root):
    result = {
        "battery": "R72_G3",
        "wall_scored": False,
        "speed_sentence": "NONE",
        "processes_per_arm": 4,
        "reps_per_process": 10,
        "faces": {},
        "errors": [],
    }
    candidate_allocation_failures = 0
    face_verdicts = {}
    for face in FACES:
        face_result = {"arms": {}}
        for arm in ARMS:
            records = []
            total_reps = 0
            failed_reps = 0
            allocation_processes = 0
            nonzero_rc = 0
            for process in PROCESSES:
                try:
                    record, attempted, failed, allocation = process_record(
                        root, face, arm, process
                    )
                except Exception as exc:  # noqa: BLE001
                    result["errors"].append(
                        f"{face}_{arm}_process{process}: {type(exc).__name__}: {exc}"
                    )
                    continue
                records.append(record)
                total_reps += attempted
                failed_reps += failed
                allocation_processes += allocation
                nonzero_rc += int(record["rc"] not in (0, None))
            face_result["arms"][arm] = {
                "processes": records,
                "process_count": len(records),
                "failed_processes": allocation_processes,
                "failed_processes_over_processes": f"{allocation_processes}/{len(records)}",
                "nonzero_rc_processes": nonzero_rc,
                "failed_reps": failed_reps,
                "total_reps": total_reps,
                "failed_reps_over_total_reps": f"{failed_reps}/{total_reps}",
                "planned_reps": len(records) * 10,
                "output_digests": [
                    {
                        key: record[key]
                        for key in ("process", "rc", "one_stream", "stream", "logits")
                    }
                    for record in records
                ],
            }
            if arm == "candidate":
                candidate_allocation_failures += failed_reps + allocation_processes
        face_result["identity_mismatches"] = []
        for process in PROCESSES:
            try:
                board, _, board_rc = load_process(root, face, "board", process)
                candidate, _, candidate_rc = load_process(
                    root, face, "candidate", process
                )
            except Exception as exc:  # noqa: BLE001
                face_result["identity_mismatches"].append(f"process{process}: {exc}")
                continue
            bo = output_summary(board, board_rc)
            co = output_summary(candidate, candidate_rc)
            for field in ("one_stream", "stream", "logits", "tokens"):
                if bo[field] is None or co[field] is None or bo[field] != co[field]:
                    face_result["identity_mismatches"].append(
                        f"process{process}: {field}"
                    )
        if face in ("mistral-7b", "llama31-8b"):
            board = face_result["arms"]["board"]
            candidate = face_result["arms"]["candidate"]
            if candidate["failed_reps"] or candidate["failed_processes"]:
                verdict = "FAIL_DEATH_RATE_GATE"
            elif board["failed_reps"] or board["failed_processes"]:
                verdict = "PACKED_READ_CLASS_DELETE"
            else:
                verdict = "NO_MEASURED_DEATH_RATE_WIN"
            face_verdicts[face] = verdict
        face_result["verdict"] = face_verdicts.get(face, "CONTROL")
        result["faces"][face] = face_result
    if result["errors"] or any(
        face["identity_mismatches"] for face in result["faces"].values()
    ):
        result["status"] = "INCOMPLETE_OR_G1_EXTENDED_FAIL"
    elif candidate_allocation_failures:
        result["status"] = "FAIL_DEATH_RATE_GATE"
    elif face_verdicts and all(
        value == "PACKED_READ_CLASS_DELETE" for value in face_verdicts.values()
    ):
        result["status"] = "PACKED_READ_CLASS_DELETE"
    else:
        result["status"] = "NO_MEASURED_DEATH_RATE_WIN"
    result["face_verdicts"] = face_verdicts
    result["candidate_allocation_failures"] = candidate_allocation_failures
    print(json.dumps(result, indent=2, sort_keys=True))
    return (
        1
        if result["status"]
        in ("INCOMPLETE_OR_G1_EXTENDED_FAIL", "FAIL_DEATH_RATE_GATE")
        else 0
    )


def main():
    if len(sys.argv) in (4, 5) and sys.argv[1] == "PAIR":
        process = int(sys.argv[4]) if len(sys.argv) == 5 else 1
        return pair_check(Path(sys.argv[2]), sys.argv[3], process)
    if len(sys.argv) == 2:
        return full_analysis(Path(sys.argv[1]))
    raise SystemExit("usage: r72_g3_analyze.py ROOT | PAIR ROOT FACE [PROCESS]")


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:  # noqa: BLE001
        print(
            json.dumps(
                {
                    "status": "ANALYZER_ERROR",
                    "errors": [f"{type(exc).__name__}: {exc}"],
                },
                indent=2,
            )
        )
        sys.exit(1)

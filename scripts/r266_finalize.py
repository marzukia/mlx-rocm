#!/usr/bin/env python3
"""Finalize R266 survival-control evidence with both arms printed."""

import hashlib
import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SPECS = [
    ("l31s1on", "llama31-8b", 1, "ON"),
    ("l31s1off", "llama31-8b", 1, "OFF"),
    ("l31s2on", "llama31-8b", 2, "ON"),
    ("l31s2off", "llama31-8b", 2, "OFF"),
    ("mistrals1on", "mistral-7b", 1, "ON"),
    ("mistrals1off", "mistral-7b", 1, "OFF"),
    ("mistrals2on", "mistral-7b", 2, "ON"),
    ("mistrals2off", "mistral-7b", 2, "OFF"),
]


def md5(path):
    h = hashlib.md5()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    if len(sys.argv) != 3:
        raise SystemExit("usage: r266_finalize.py OUT RUN_RC")
    out = Path(sys.argv[1])
    run_rc = int(sys.argv[2])
    session_path = out / "session.log"
    session = session_path.read_text(errors="replace") if session_path.exists() else ""
    elapsed_match = re.search(r"R266-DONE .*active_card_elapsed_s=(\d+)", session)
    elapsed = elapsed_match.group(1) if elapsed_match else "missing"
    processes = {}
    for pid, face, session_id, setting in SPECS:
        json_path = out / f"{pid}.json"
        log_path = out / f"{pid}.log"
        data = json.loads(json_path.read_text()) if json_path.exists() else {}
        log = log_path.read_text(errors="replace") if log_path.exists() else ""
        started = json_path.exists() or bool(log)
        reps = data.get("reps", []) or []
        errors = [rep for rep in reps if rep.get("error")]
        complete = bool(data.get("complete")) and not errors
        not_run = not started
        valid = bool(data.get("valid"))
        death = started and not complete
        death_rep = (
            None
            if not death
            else (
                errors[0].get("rep")
                if errors
                else (
                    "load" if not reps else max(rep.get("rep", 0) for rep in reps) + 1
                )
            )
        )
        error_text = " | ".join(str(rep.get("error")) for rep in errors) or str(
            data.get("error", "")
        )
        combined_text = log + "\n" + error_text
        byte_counts = re.findall(
            r"unable to allocate (\d+) bytes", combined_text, flags=re.IGNORECASE
        )
        mallocs = re.findall(r"malloc_failures=(\d+)", combined_text)
        allocator_lines = [
            line
            for line in log.splitlines()
            if any(
                token in line
                for token in (
                    "malloc_async",
                    "unable to allocate",
                    "LLVM ERROR",
                    "Disk quota",
                )
            )
        ]
        rc_match = re.search(r"R266-PROCESS-DONE pid=" + pid + r" rc=(\d+)", session)
        processes[pid] = {
            "pid": pid,
            "data": data,
            "churn_state_label": bool(data.get("churn_state_label")),
            "face": face,
            "session": session_id,
            "setting": setting,
            "complete": complete,
            "not_run": not_run,
            "started": started,
            "valid": valid,
            "death": death,
            "death_rep": death_rep,
            "failing_byte_count": byte_counts[-1] if byte_counts else "not_reported",
            "malloc_failures": mallocs[-1] if mallocs else "not_reported",
            "allocator_error": " | ".join(allocator_lines) or error_text or "none",
            "rc": rc_match.group(1) if rc_match else "missing",
            "cache_peak": max(
                (
                    rep.get("cache_peak")
                    for rep in reps
                    if isinstance(rep.get("cache_peak"), int)
                ),
                default=None,
            ),
            "effective_cap": max(
                (
                    rep.get("effective_cap")
                    for rep in reps
                    if isinstance(rep.get("effective_cap"), int)
                ),
                default=None,
            ),
            "evictions": data.get("evictions", []),
            "hits_total": sum(
                rep.get("hits", 0)
                for rep in reps
                if isinstance(rep.get("hits", 0), int)
            ),
            "inserts_total": sum(
                rep.get("inserts", 0)
                for rep in reps
                if isinstance(rep.get("inserts", 0), int)
            ),
            "error": error_text,
        }
    arms = {}
    for face in ("llama31-8b", "mistral-7b"):
        for setting in ("ON", "OFF"):
            members = [
                processes[pid]
                for pid, f, _s, setting_name in SPECS
                if f == face and setting_name == setting
            ]
            arms[f"{face}-{setting}"] = {
                "face": face,
                "setting": setting,
                "processes_asked": len(members),
                "processes_complete": sum(item["complete"] for item in members),
                "processes_not_run": sum(item["not_run"] for item in members),
                "processes_invalid": sum(
                    item["started"] and not item["valid"] and not item["death"]
                    for item in members
                ),
                "deaths": sum(item["death"] for item in members),
                "death_repetitions": [
                    item["death_rep"] for item in members if item["death"]
                ],
                "failing_byte_counts": [
                    item["failing_byte_count"] for item in members if item["death"]
                ],
                "malloc_failures": [item["malloc_failures"] for item in members],
                "allocator_errors": [
                    item["allocator_error"] for item in members if item["death"]
                ],
            }
    face_status = {}
    for face in ("llama31-8b", "mistral-7b"):
        on = [
            processes[pid]
            for pid, f, _s, setting in SPECS
            if f == face and setting == "ON"
        ]
        off = [
            processes[pid]
            for pid, f, _s, setting in SPECS
            if f == face and setting == "OFF"
        ]
        if any(
            item["not_run"]
            or (item["started"] and not item["valid"] and not item["death"])
            for item in on + off
        ):
            face_status[face] = "INSTRUMENT_FINDING"
            continue
        on_deaths = any(item["death"] for item in on)
        off_deaths = any(item["death"] for item in off)
        if off_deaths:
            status = "DELETION_NOT_SAFE"
        elif all(item["death"] for item in on) and all(
            not item["death"] for item in off
        ):
            status = "SAFER_MEASURED"
        elif not on_deaths and not off_deaths:
            status = "UNPROVEN"
        else:
            status = "UNRESOLVED"
        face_status[face] = status
    if any(status == "INSTRUMENT_FINDING" for status in face_status.values()):
        deletion_status = "INSTRUMENT_FINDING"
    elif any(status == "DELETION_NOT_SAFE" for status in face_status.values()):
        deletion_status = "NOT_SAFE_CONDITIONAL_RETURNS"
    elif all(status == "SAFER_MEASURED" for status in face_status.values()):
        deletion_status = "SAFER_MEASURED"
    elif any(status == "UNPROVEN" for status in face_status.values()):
        deletion_status = "UNPROVEN"
    else:
        deletion_status = "UNRESOLVED"
    lines = [
        "# R266 survival-control terminal",
        "",
        "CONFIGURATION brief_md5="
        + md5(REPO / "evidence/p13-1218/briefs/r266.md")
        + "; wheel_so_md5=7f741814096164ab1883328c11882965; generate_py_md5=b6d0fc6763a7cabedff830e8ea7ab1e7; cache_py_md5=b42ec192015b9ec61f8645eed49922f7.",
        f"SESSION active_card_elapsed_s={elapsed} run_rc={run_rc}.",
        "HARNESS=R264 probe; WINDOW=ten repetitions with cold excluded; death rates are counts, no percentage computed.",
        "",
    ]
    for pid, face, session_id, setting in SPECS:
        item = processes[pid]
        lines.append(
            "PROCESS pid={} face={} session={} setting={} churn_state_label={} complete={} not_run={} valid={} death={} death_rep={} failing_byte_count={} malloc_failures={} cache_peak_bytes={} effective_cap_bytes={} evictions={} hits_total={} inserts_total={} rc={} allocator_error={}.".format(
                pid,
                face,
                session_id,
                setting,
                str(item["churn_state_label"]).lower(),
                str(item["complete"]).lower(),
                str(item["not_run"]).lower(),
                str(item["valid"]).lower(),
                str(item["death"]).lower(),
                item["death_rep"],
                item["failing_byte_count"],
                item["malloc_failures"],
                item["cache_peak"] if item["cache_peak"] is not None else "missing",
                (
                    item["effective_cap"]
                    if item["effective_cap"] is not None
                    else "missing"
                ),
                json.dumps(item["evictions"], separators=(",", ":")),
                item["hits_total"],
                item["inserts_total"],
                item["rc"],
                item["allocator_error"],
            )
        )
        for rep in item["data"].get("reps", []) or []:
            lines.append(
                "REP pid={} rep={} wall_ms={} evictions={} hits={} inserts={} cache_peak_bytes={} error={}.".format(
                    pid,
                    rep.get("rep", "missing"),
                    rep.get("wall_ms", "missing"),
                    rep.get("evictions", "missing"),
                    rep.get("hits", "missing"),
                    rep.get("inserts", "missing"),
                    rep.get("cache_peak", "missing"),
                    json.dumps(rep.get("error", ""), separators=(",", ":")),
                )
            )
    for arm in arms.values():
        lines.append(
            "ARM face=%s setting=%s processes_asked=%d processes_complete=%d processes_not_run=%d processes_invalid=%d deaths=%d death_repetitions=%s failing_byte_counts=%s malloc_failures=%s."  # noqa: UP031
            % (
                arm["face"],
                arm["setting"],
                arm["processes_asked"],
                arm["processes_complete"],
                arm["processes_not_run"],
                arm["processes_invalid"],
                arm["deaths"],
                json.dumps(arm["death_repetitions"]),
                json.dumps(arm["failing_byte_counts"]),
                json.dumps(arm["malloc_failures"]),
            )
        )
    for face, status in face_status.items():
        lines.append(f"FACE_STATUS face={face} status={status}.")
    lines.append(f"DELETION_STATUS {deletion_status}.")
    off_deaths = any(
        item["death"]
        for pid, _f, _s, setting in SPECS
        if setting == "OFF"
        for item in [processes[pid]]
    )
    all_present = all((out / f"{pid}.json").exists() for pid, _f, _s, _setting in SPECS)
    effective_rc = run_rc or (0 if all_present and not off_deaths else 2)
    lines.append(
        f"TERMINAL run_rc={effective_rc}; milliseconds_primary=true; percentages=not_computed."
    )
    (out / "terminal.md").write_text("\n".join(lines) + "\n")
    analysis = {
        "deletion_status": deletion_status,
        "face_status": face_status,
        "active_card_elapsed_s": elapsed,
        "processes": processes,
        "arms": arms,
    }
    (out / "analysis.json").write_text(
        json.dumps(analysis, indent=2, default=str) + "\n"
    )
    print(f"R266-FINALIZE deletion_status={deletion_status} run_rc={effective_rc}")
    return effective_rc


if __name__ == "__main__":
    sys.exit(main())

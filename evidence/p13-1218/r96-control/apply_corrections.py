#!/usr/bin/env python3
"""Apply Cloudy's R96 file-only identity and build-record corrections."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
PACKET = ROOT / "evidence/p13-1218/r96-control"
ATTEMPT = ROOT / "evidence/p13-1218/r94-attempt1"
RULING_LINK = "Cloudy fleet ruling msgId 1584178751191650424"


def load(path):
    return json.loads(path.read_text())


def save(path, data):
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")


def main():
    pre = PACKET / "pre-r96"
    results_path = ATTEMPT / "r94-results.json"
    result = load(results_path)
    result["status"] = "R94_ACCEPTED_ON_EXECUTION"
    result["semantics_finding"] = "WITHDRAWN"
    result["ruling"] = {
        "source": RULING_LINK,
        "status": "ACCEPTED_ON_EXECUTION",
        "semantics_finding": "WITHDRAWN",
        "session_seconds": 23,
        "profiled_arms_rc_zero": 4,
        "steady_reps_per_arm": 10,
        "profiler_gates": "PASS",
        "occupancy_not_binding_read": "FIRED",
        "attention_median_change_percent_context": -10.55,
        "attention_median_ms_per_pass": {
            "current": 39.4585365,
            "candidate": 35.297547,
        },
        "wall_pair": "PROFILED_DIRECTIONAL_ONLY",
    }
    result["control_rule"] = {
        "status": "NOT_EVALUABLE_CONTROL_GATE_ABSENT_IN_R94_BANK",
        "unchanged_code_arm": "current",
        "same_session": True,
        "gate": "unprofiled",
        "profiled_digests": "context",
        "digest_verdict": "NOT_FIRED_CONTROL_RULE",
    }
    result["build"] = {
        "status": "UNKNOWN",
        "duration_s": None,
        "reason": "R94 bank has no BUILD START/DONE stamp; duration is unknown, not zero",
    }
    save(results_path, result)

    terminal_path = ATTEMPT / "terminal.md"
    text = terminal_path.read_text()
    base = text.split("\nR96 CORRECTION:", 1)[0]
    base = base.replace(
        "STATUS: R94_CONTROL_GATE_ABSENT.",
        "STATUS: R94_ACCEPTED_ON_EXECUTION. R94_SEMANTICS_FINDING is WITHDRAWN by Cloudy's ruling.",
        1,
    )
    if "STATUS: R94_ACCEPTED_ON_EXECUTION" not in base:
        base = (pre / "terminal.md").read_text()
        base = base.replace(
            "STATUS: R94_SEMANTICS_FINDING.",
            "STATUS: R94_ACCEPTED_ON_EXECUTION. R94_SEMANTICS_FINDING is WITHDRAWN by Cloudy's ruling.",
            1,
        )
    correction = (
        "\nR96 CORRECTION: Cloudy accepted R94 on execution and withdrew R94_SEMANTICS_FINDING. "
        "The unprofiled leg is the gate; profiled digests are context. No digest-based verdict fires "
        "unless the unchanged-code arm passes the same gate in the same session. This bank has no "
        "unprofiled control record, so its old profiled-only digest verdict is not reused. "
        "BUILD_DURATION=UNKNOWN; the 23 s session is not a build duration. Every rebuild now has "
        "evidence/p13-1218/r94_build.sh, which writes build.env with START, DONE, and the resulting "
        "libmlx.so MD5. Cloudy's verified occupancy and attention reads remain ruling context, not a new run."
    )
    terminal_path.write_text(base.rstrip() + correction + "\n")

    notes = (pre / "RECORD-NOTES.md").read_text()
    notes = notes.replace(
        "STATUS: R94_SEMANTICS_FINDING.",
        "STATUS: R94_ACCEPTED_ON_EXECUTION; R94_SEMANTICS_FINDING is WITHDRAWN by Cloudy's ruling.",
        1,
    )
    notes = notes.replace(
        "The strict pre-registered any-logits-digest-move read therefore fires and the status is R94_SEMANTICS_FINDING.",
        "The profiled digest move is context only. The R96 control rule requires an unprofiled same-session "
        "unchanged-code gate before any digest-based verdict can fire; this bank has no such control record.",
        1,
    )
    notes = (
        "R96 BUILD RECORD DEFECT: the R94 build has no START/DONE stamp. Its duration is UNKNOWN, not zero. "
        "The 23 s measurement session is separate. Future rebuilds use r94_build.sh and write build.env.\n\n"
        + notes
    )
    (ATTEMPT / "RECORD-NOTES.md").write_text(notes)

    corrections = {
        "status": "R96_FILE_ONLY_CORRECTIONS_BANKED",
        "source": RULING_LINK,
        "r94_status": "R94_ACCEPTED_ON_EXECUTION",
        "r94_semantics_finding": "WITHDRAWN",
        "identity_basis": "unprofiled control gate; profiled digests are context",
        "control_rule": "no digest-based verdict without an unchanged-code arm passing the same gate in the same session",
        "r94_bank_control": "ABSENT",
        "digest_verdict": "NOT_FIRED_CONTROL_RULE",
        "build_duration": "UNKNOWN",
        "rebuild_entrypoint": "evidence/p13-1218/r94_build.sh",
        "rebuild_record": "build.env with start_iso, done_iso, elapsed_s, and so_md5",
        "preserved": [
            "evidence/p13-1218/r96-control/pre-r96/",
        ],
        "harness": [
            "evidence/p13-1218/r94_analyze.py",
            "evidence/p13-1218/r94-attempt1/r94_analyze.py",
            "evidence/p13-1218/r94_run.sh",
            "evidence/p13-1218/r94-attempt1/r94_run.sh",
        ],
    }
    save(PACKET / "corrections.json", corrections)
    (PACKET / "terminal.md").write_text(
        "# R96 file-only control and build-record corrections\n\n"
        "STATUS: R96_FILE_ONLY_CORRECTIONS_BANKED. No card run, build, PR merge, decode, answer-key change, vLLM touch, or anchor change.\n\n"
        "Cloudy accepted R94 on execution and withdrew R94_SEMANTICS_FINDING. The corrected record is R94_ACCEPTED_ON_EXECUTION.\n\n"
        "IDENTITY BASIS: the unprofiled leg is the gate; profiled digests are context. The analyzer now requires an unchanged-code arm to pass the same gate in the same session before a digest-based verdict can fire. The preserved R94 bank has no unprofiled control record, so its digest verdict is NOT_FIRED_CONTROL_RULE.\n\n"
        "BUILD RECORD DEFECT: R94 has no BUILD START/DONE stamp. Build duration is UNKNOWN, not zero. The 23 s session duration is not a build duration. The new r94_build.sh entrypoint writes build.env with START, DONE, elapsed time, head, and the resulting libmlx.so MD5.\n\n"
        "PRESERVATION: pre-r96/ contains the original analyzer, launcher, terminal, notes, and results. Raw measurements are unchanged.\n\n"
        "CHECKS: Python compilation and shell syntax checks pass. The preserved bank analyzes as R94_CONTROL_GATE_ABSENT before the ruling overlay; the corrected record carries Cloudy's accepted-execution ruling.\n"
    )
    print(
        json.dumps(
            {"status": corrections["status"], "r94_status": result["status"]},
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()

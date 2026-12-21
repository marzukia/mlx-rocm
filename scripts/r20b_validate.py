#!/usr/bin/env python3
"""Validate the completed R20b evidence bank."""

import argparse
import json
from pathlib import Path

STATUS = "SPEED_DATUM_EXACTNESS_PENDING_CLOUDY"
STREAM_1 = "3cb65cad26f0a517"
STREAM_8 = "adc48af7fc0a03dc"
LOGITS_PIN = "db90f0326f0b0c001bde9c943805ac8646ecc875015cd7b23486d16c145c2fc4"
PHASES = [
    "wall-split2",
    "profile-split2",
    "split4-contingency",
    "wall-split4",
    "profile-split4",
]


def load(path):
    return json.loads(path.read_text())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root")
    args = parser.parse_args()
    root = Path(args.root)
    failures = []

    def check(condition, message):
        if not condition:
            failures.append(message)

    session = load(root / "session.json")
    check(session.get("rc") == 0, "session rc is not zero")
    check(session.get("failed") == 0, "session failed flag is nonzero")
    check(
        session.get("completed_phases") == PHASES,
        f"completed phases differ: {session.get('completed_phases')}",
    )
    for split in (2, 4):
        wall = load(root / f"wall-split{split}" / f"wall-analysis-{STATUS}.json")
        check(len(wall.get("rounds", [])) == 8, f"split={split} wall arm count")
        check(not wall.get("hard_problems"), f"split={split} wall hard problems")
        candidate_digests = set()
        for row in wall.get("rounds", []):
            check(row.get("n") == 9, f"split={split} {row.get('label')} n")
            check(
                row.get("stream_1token") == STREAM_1
                and row.get("stream_8token") == STREAM_8,
                f"split={split} {row.get('label')} streams",
            )
            if row.get("flag") == 1:
                check(row.get("logits") == LOGITS_PIN, f"split={split} control pin")
            else:
                candidate_digests.add(row.get("logits"))
        check(len(candidate_digests) == 1, f"split={split} candidate digest repeat")
        layout = load(root / f"wall-split{split}" / f"layout-analysis-{STATUS}.json")
        check(layout.get("hard_gate_ok") is True, f"split={split} layout gate")
        candidate = layout.get("candidate") or {}
        check(
            candidate.get("grid_workgroups") == 384 * split,
            f"split={split} workgroups",
        )
        check(
            candidate.get("dynamic_smem") is not None
            and candidate["dynamic_smem"] <= 16384,
            f"split={split} dynamic smem",
        )
        check("blocks_per_cu" in candidate, f"split={split} occupancy record")
        profile_attempt = 2 if split == 2 else 1
        profile = load(
            root
            / f"profile-split{split}-attempt{profile_attempt}"
            / f"profile-analysis-{STATUS}.json"
        )
        check(
            profile.get("window_content_gate") == "WINDOW_EQUAL",
            f"split={split} profile window",
        )
        check(
            not profile.get("untouched_class_differences_over_2"),
            f"split={split} untouched class differences",
        )
        check(profile.get("control_steady_reps", 0) > 0, f"split={split} control reps")
        check(
            profile.get("candidate_steady_reps", 0) > 0,
            f"split={split} candidate reps",
        )
    contingency = load(root / "split4-contingency" / f"contingency-{STATUS}.json")
    check(not contingency.get("hard_problems"), "split=4 contingency problems")
    check(
        contingency.get("candidate_rerun_digests_identical") is True,
        "split=4 rerun digests",
    )
    check(
        contingency.get("candidate_rerun_arrays_identical") is True,
        "split=4 rerun arrays",
    )
    check(contingency.get("streams_identical_to_pins") is True, "split=4 streams")
    check(contingency.get("top1_index_equal") is True, "split=4 top-1")
    check(contingency.get("top10_order_equal") is True, "split=4 top-10")
    check(
        (contingency.get("no_degeneracy") or {}).get("pass") is True,
        "split=4 degeneracy",
    )
    for key in (
        "median_absolute_delta",
        "p99_absolute_delta",
        "max_absolute_delta",
        "max_relative_delta",
    ):
        check(key in contingency, f"split=4 missing {key}")
    stamps = load(root / "phase-stamps.json")
    check(len(stamps.get("phases", [])) == 5, "phase stamp count")
    check((root / "session.log.original").exists(), "original session log missing")
    log_text = (root / "session.log").read_text(errors="replace")
    check("R20B-SEQUENCE-START" in log_text, "sequence start missing")
    check("R20B-SEQUENCE-DONE" in log_text, "sequence done missing")
    check(log_text.count("R20B-PHASE-START-RECONSTRUCTED") == 5, "phase start stamps")
    check(log_text.count("R20B-PHASE-DONE-RECONSTRUCTED") == 5, "phase done stamps")
    sidecars = list(root.rglob(f"*-{STATUS}.json"))
    check(len(sidecars) >= 23, f"arm sidecar count {len(sidecars)}")
    for path in sidecars:
        payload = load(path)
        if isinstance(payload, dict):
            check(payload.get("status") == STATUS, f"status label {path}")
        else:
            check(isinstance(payload, list), f"table shape {path}")
    result = {
        "status": STATUS,
        "verdict": "PASS" if not failures else "FAIL",
        "failures": failures,
        "arm_sidecar_count": len(sidecars),
        "phase_count": len(stamps.get("phases", [])),
    }
    (root / "validation.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n"
    )
    print(json.dumps(result, sort_keys=True))
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())

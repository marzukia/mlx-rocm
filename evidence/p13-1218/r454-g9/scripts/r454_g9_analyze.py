#!/usr/bin/env python3
"""Summarize Gate 9 reference-side starts without changing the anchor table."""

import json
import sys
from pathlib import Path


def load(out, index):
    path = out / f"start{index}.json"
    return json.loads(path.read_text()) if path.exists() else None


def main():
    out = Path(sys.argv[1])
    starts = {str(index): load(out, index) for index in (1, 2, 3)}
    first = starts["1"]
    second = starts["2"]
    third = starts["3"]
    if first is None:
        raise SystemExit("start1 result missing")
    if first.get("verdict") != "MATCH":
        status = "PROBE_NOT_MATCHED"
        candidate = "NO_COMPARABILITY_CONCLUSION"
    elif second is None:
        status = "START_2_NOT_RUN"
        candidate = "NO_COMPARABILITY_CONCLUSION"
    else:
        prompt_match = abs(second["prompt_tok_s"] / 9609.1 - 1.0) <= 0.02
        eval_match = abs(second["eval_tok_s"] / 111.7 - 1.0) <= 0.02
        status = "COMPLETE"
        if prompt_match and eval_match:
            candidate = "REFERENCE_TIMING_INCLUDES_SAMPLING"
        elif not eval_match:
            candidate = "REFERENCE_TIMING_EXCLUDES_SAMPLING"
        else:
            candidate = "COMPARABILITY_UNRESOLVED"
    sampling_split = third.get("status") if third else "NOT_RUN"
    result = {
        "gate": "R454 Gate 9 reference-side sampling probe",
        "status": status,
        "candidate_interpretation": candidate,
        "anchor_changed": False,
        "board_edited": False,
        "kill_condition": {
            "expected_tok_s": 111.7,
            "tolerance": 0.02,
            "start1_met": first.get("kill_condition_met"),
        },
        "starts": starts,
        "sampling_split_status": sampling_split,
        "source_review_required": sampling_split == "NO_SAMPLING_SPLIT_AVAILABLE",
        "comparability_note": "Candidate interpretation is evidence for gatekeeper review, not an anchor change or operator ruling.",
    }
    (out / "analysis.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n"
    )
    print(
        json.dumps(
            {
                "status": status,
                "candidate_interpretation": candidate,
                "sampling_split_status": sampling_split,
            },
            sort_keys=True,
        )
    )
    return 0 if third is not None else 1


if __name__ == "__main__":
    raise SystemExit(main())

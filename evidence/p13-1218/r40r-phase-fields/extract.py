#!/usr/bin/env python3
"""Extract phase fields already present in the five banked result sets."""

import json
import statistics
from pathlib import Path

ROOT = Path("/tmp/r116-record-consolidation")
OUT = ROOT / "evidence/p13-1218/r40r-phase-fields"
FIELDS = ("prompt_build_ms", "first_decode_enqueue_ms", "first_token_sync_ms")
PHI4_FILES = [
    "evidence/p13-1218/r40m-invocation/raw/round1-A/results/phi4-mini.json",
    "evidence/p13-1218/r40m-invocation/raw/round2-A/results/phi4-mini.json",
    "evidence/p13-1218/r40m-invocation/raw/round3-A/results/phi4-mini.json",
    "evidence/p13-1218/r40n-control/raw/p2r1-n1-a/results/phi4-mini.json",
    "evidence/p13-1218/r40n-control/raw/p2r2-n1-a/results/phi4-mini.json",
    "evidence/p13-1218/r40o-clears/raw/o1r1/results/phi4-mini.json",
    "evidence/p13-1218/r40o-clears/raw/o1r2/results/phi4-mini.json",
    "evidence/p13-1218/r40o-clears/raw/o2r1/results/phi4-mini.json",
    "evidence/p13-1218/r40o-clears/raw/o2r2/results/phi4-mini.json",
    "evidence/p13-1218/r40o-clears/raw/o3r1/results/phi4-mini.json",
    "evidence/p13-1218/r40o-clears/raw/o3r2/results/phi4-mini.json",
    "evidence/p13-1218/r40r-denominator-board-attempt3/raw/restored-A-phi4-mini-r1/results/phi4-mini.json",
    "evidence/p13-1218/r40r-denominator-board-attempt3/raw/restored-A-phi4-mini-r2/results/phi4-mini.json",
    "evidence/p13-1218/r40r-denominator-board/raw/attempt2/raw/pr-A-phi4-mini-r1/results/phi4-mini.json",
    "evidence/p13-1218/r40r-denominator-board/raw/attempt2/raw/pr-A-phi4-mini-r2/results/phi4-mini.json",
]
BANK_ROOTS = [
    "evidence/p13-1218/r40m-invocation",
    "evidence/p13-1218/r40n-control",
    "evidence/p13-1218/r40o-clears",
    "evidence/p13-1218/r40r-denominator-board-attempt3",
    "evidence/p13-1218/r40r-denominator-board",
]


def number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def load(path):
    return json.loads((ROOT / path).read_text())


def phase_value(rep, field):
    phase = rep.get("phase_ms") or {}
    value = phase.get(field)
    return value if number(value) else None


def median(values):
    return statistics.median(values) if values else None


def main():
    phi4_rows = []
    other_reps = []
    for relative in PHI4_FILES:
        payload = load(relative)
        assert payload.get("face") == "phi4-mini", relative
        for rep in payload.get("reps") or []:
            values = {field: phase_value(rep, field) for field in FIELDS}
            wall = rep.get("wall_ms") if number(rep.get("wall_ms")) else None
            complete = (
                all(value is not None for value in values.values()) and wall is not None
            )
            phase_sum = sum(values.values()) if complete else None
            row = {
                "basis": "AS-A-BANKED",
                "file": relative,
                "face": payload["face"],
                "rep": rep.get("rep"),
                "wall_ms": wall,
                **values,
                "phase_sum_ms": phase_sum,
                "share_of_wall": phase_sum / wall if complete and wall else None,
            }
            phi4_rows.append(row)

    for bank_root in BANK_ROOTS:
        for path in sorted((ROOT / bank_root).glob("**/results/*.json")):
            if path.name == "gates.json":
                continue
            try:
                payload = json.loads(path.read_text())
            except Exception:  # noqa: BLE001, S112
                continue
            if (
                not isinstance(payload, dict)
                or not payload.get("face")
                or not isinstance(payload.get("reps"), list)
            ):
                continue
            if payload.get("face") == "phi4-mini":
                continue
            relative = str(path.relative_to(ROOT))
            for rep in payload["reps"]:
                values = {field: phase_value(rep, field) for field in FIELDS}
                wall = rep.get("wall_ms") if number(rep.get("wall_ms")) else None
                complete = (
                    all(value is not None for value in values.values())
                    and wall is not None
                )
                phase_sum = sum(values.values()) if complete else None
                other_reps.append(
                    {
                        "basis": "AS-A-BANKED",
                        "file": relative,
                        "face": payload["face"],
                        "rep": rep.get("rep"),
                        "wall_ms": wall,
                        **values,
                        "phase_sum_ms": phase_sum,
                        "share_of_wall": (
                            phase_sum / wall if complete and wall else None
                        ),
                    }
                )

    summary_rows = phi4_rows + other_reps
    summaries = {}
    for face in sorted({row["face"] for row in summary_rows}):
        rows = [row for row in summary_rows if row["face"] == face]
        summary = {
            "basis": "AS-A-BANKED",
            "face": face,
            "rep_count": len(rows),
            "summary_scope": (
                "PHI4_15_FILES"
                if face == "phi4-mini"
                else "FIVE_BANK_RESULTS_EXCLUDING_PHI4"
            ),
            "faces_without_phase_fields": all(
                row[field] is None for row in rows for field in FIELDS
            ),
        }
        for field in FIELDS:
            present = [row[field] for row in rows if row[field] is not None]
            summary[field + "_present"] = len(present)
            summary[field + "_absent"] = len(rows) - len(present)
            summary[field + "_median_ms"] = median(present)
        complete = [
            row
            for row in rows
            if row["phase_sum_ms"] is not None and row["share_of_wall"] is not None
        ]
        summary["complete_phase_reps"] = len(complete)
        summary["incomplete_phase_reps"] = len(rows) - len(complete)
        summary["phase_sum_median_ms"] = median(
            [row["phase_sum_ms"] for row in complete]
        )
        summary["wall_median_ms"] = median([row["wall_ms"] for row in complete])
        summary["share_of_wall_median"] = median(
            [row["share_of_wall"] for row in complete]
        )
        summaries[face] = summary

    result = {
        "basis": "AS-A-BANKED",
        "interpretation": "NONE",
        "phi4_file_count": len(PHI4_FILES),
        "phi4_rep_count": len(phi4_rows),
        "phi4_files": PHI4_FILES,
        "phi4_rows": phi4_rows,
        "face_summaries": summaries,
        "faces_without_phase_fields": sorted(
            face
            for face, summary in summaries.items()
            if summary["faces_without_phase_fields"]
        ),
        "faces_without_all_three_fields": sorted(
            face
            for face, summary in summaries.items()
            if summary["complete_phase_reps"] == 0
        ),
        "faces_with_partial_phase_fields": sorted(
            face
            for face, summary in summaries.items()
            if any(
                summary[field + "_present"] > 0 and summary[field + "_absent"] > 0
                for field in FIELDS
            )
        ),
        "summary_scope": "PHI4_15_FILES plus FIVE_BANK_RESULTS_EXCLUDING_PHI4",
        "percentage_in_terminal": False,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "phase-fields.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n"
    )

    lines = [
        "BASIS=AS-A-BANKED INTERPRETATION=NONE NO_PERCENTAGE_IN_TERMINAL",
        f"PHI4_FILE_COUNT={len(PHI4_FILES)} PHI4_REP_COUNT={len(phi4_rows)}",
        "",
        "PER-REP PHI4 ROWS; SHARE_IS_A_RATIO_NOT_A_PERCENTAGE",
        "",
    ]
    for row in phi4_rows:
        lines.append(
            f"AS-A-BANKED FILE={row['file']} REP={row['rep']} "
            f"PROMPT_BUILD_MS={row['prompt_build_ms']} FIRST_DECODE_ENQUEUE_MS={row['first_decode_enqueue_ms']} "
            f"FIRST_TOKEN_SYNC_MS={row['first_token_sync_ms']} PHASE_SUM_MS={row['phase_sum_ms']} "
            f"WALL_MS={row['wall_ms']} SHARE_OF_WALL={row['share_of_wall']}"
        )
    lines.extend(["", "PER-FACE MEDIANS AND PRESENCE COUNTS", ""])
    for face, summary in summaries.items():
        lines.append(
            f"AS-A-BANKED FACE={face} REPS={summary['rep_count']} "
            + " ".join(
                f"{field.upper()}_PRESENT={summary[field + '_present']} {field.upper()}_ABSENT={summary[field + '_absent']} {field.upper()}_MEDIAN_MS={summary[field + '_median_ms']}"
                for field in FIELDS
            )
            + f" PHASE_SUM_MEDIAN_MS={summary['phase_sum_median_ms']} WALL_MEDIAN_MS={summary['wall_median_ms']} SHARE_OF_WALL_MEDIAN={summary['share_of_wall_median']} COMPLETE_PHASE_REPS={summary['complete_phase_reps']} INCOMPLETE_PHASE_REPS={summary['incomplete_phase_reps']}"
        )
    lines.extend(["", "FACES WITHOUT PHASE FIELDS", ""])
    lines.append(
        "AS-A-BANKED FACES_WITHOUT_PHASE_FIELDS="
        + json.dumps(result["faces_without_phase_fields"])
    )
    lines.append(
        "AS-A-BANKED FACES_WITHOUT_ALL_THREE_FIELDS="
        + json.dumps(result["faces_without_all_three_fields"])
    )
    lines.append(
        "AS-A-BANKED FACES_WITH_PARTIAL_PHASE_FIELDS="
        + json.dumps(result["faces_with_partial_phase_fields"])
    )
    (OUT / "phase-fields.md").write_text("\n".join(lines) + "\n")
    print(
        json.dumps(
            {
                "phi4_files": len(PHI4_FILES),
                "phi4_reps": len(phi4_rows),
                "faces": len(summaries),
                "faces_without_phase_fields": result["faces_without_phase_fields"],
                "output": str(OUT),
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()

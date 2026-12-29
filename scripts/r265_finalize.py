#!/usr/bin/env python3
"""Finalize the R265 alternating-pair size control without percentages."""

import hashlib
import json
import math
import re
import statistics
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PIDS = [f"p{i}" for i in range(1, 13)]
EXPECTED_RELEASE = {
    "p1": "1",
    "p2": "0",
    "p3": "0",
    "p4": "1",
    "p5": "1",
    "p6": "0",
    "p7": "0",
    "p8": "1",
    "p9": "1",
    "p10": "0",
    "p11": "0",
    "p12": "1",
}
PAIRS = [
    ("p1", "p2"),
    ("p4", "p3"),
    ("p5", "p6"),
    ("p8", "p7"),
    ("p9", "p10"),
    ("p12", "p11"),
]
ON_PIDS = [on for on, _off in PAIRS]
OFF_PIDS = [off for _on, off in PAIRS]


def md5(path):
    digest = hashlib.md5()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sem(values):
    return (
        statistics.stdev(values) / math.sqrt(len(values)) if len(values) > 1 else None
    )


def fmt(value):
    return f"{value:.6f}" if isinstance(value, (int, float)) else "missing"


def fisher_exact(a, b, c, d):
    total = a + b + c + d
    if total == 0:
        return None
    row = a + b
    column = a + c
    denominator = math.comb(total, row)

    def probability(x):
        return math.comb(column, x) * math.comb(total - column, row - x) / denominator

    observed = probability(a)
    low = max(0, row + column - total)
    high = min(row, column)
    return sum(
        probability(x)
        for x in range(low, high + 1)
        if probability(x) <= observed * (1 + 1e-12)
    )


def main():
    if len(sys.argv) != 3:
        raise SystemExit("usage: r265_finalize.py OUT RUN_RC")
    out = Path(sys.argv[1])
    run_rc = int(sys.argv[2])
    session_path = out / "session.log"
    session = session_path.read_text(errors="replace") if session_path.exists() else ""
    rows = {}
    for pid in PIDS:
        path = out / f"{pid}.json"
        data = json.loads(path.read_text()) if path.exists() else {}
        steady = data.get("steady", {}) or {}
        reps = data.get("reps", []) or []
        rc_match = re.search(r"R264-PROCESS-DONE pid=" + pid + r" rc=(\d+)", session)
        rc = rc_match.group(1) if rc_match else "missing"
        complete = (
            len(reps) == 10
            and not any("error" in rep for rep in reps)
            and rc == "0"
            and bool(data.get("valid"))
        )
        rows[pid] = {
            "pid": pid,
            "data": data,
            "reps": reps,
            "walls": steady.get("walls_ms", []) or [],
            "median": steady.get("median_ms"),
            "spread": steady.get("spread_ms"),
            "release": data.get("release_knob", "missing"),
            "wheel": data.get("wheel_so_md5", "missing"),
            "prompt_tokens": data.get("prompt_tokens", "missing"),
            "churn_state_label": bool(data.get("churn_state_label")),
            "rc": rc,
            "complete": complete,
        }
    complete = all(
        rows[pid]["complete"] and rows[pid]["release"] == EXPECTED_RELEASE[pid]
        for pid in PIDS
    )
    on_medians = [
        rows[pid]["median"]
        for pid in ON_PIDS
        if isinstance(rows[pid]["median"], (int, float))
    ]
    off_medians = [
        rows[pid]["median"]
        for pid in OFF_PIDS
        if isinstance(rows[pid]["median"], (int, float))
    ]
    on_mean = statistics.mean(on_medians) if on_medians else None
    off_mean = statistics.mean(off_medians) if off_medians else None
    contrast = (
        on_mean - off_mean if on_mean is not None and off_mean is not None else None
    )
    off_sem = sem(off_medians)
    threshold = 3 * off_sem if off_sem is not None else None
    pair_contrasts = [
        rows[on]["median"] - rows[off]["median"]
        for on, off in PAIRS
        if isinstance(rows[on]["median"], (int, float))
        and isinstance(rows[off]["median"], (int, float))
    ]
    sign_agrees = bool(pair_contrasts) and (
        all(value > 0 for value in pair_contrasts)
        or all(value < 0 for value in pair_contrasts)
    )
    positive_pairs = sum(value > 0 for value in pair_contrasts)
    five_of_six = len(pair_contrasts) == 6 and (
        positive_pairs == 5 or positive_pairs == 1
    )
    level_claimed = (
        complete
        and contrast is not None
        and threshold is not None
        and abs(contrast) > threshold
        and sign_agrees
    )
    if not complete:
        level_status = "INSTRUMENT_FINDING"
    elif level_claimed:
        level_status = "CLAIMED"
    elif (
        contrast is not None
        and threshold is not None
        and abs(contrast) > threshold
        and five_of_six
    ):
        level_status = "SUPPORTED-FIVE-OF-SIX"
    else:
        level_status = "UNRESOLVED"

    def position_term(arm_pids):
        early = [
            rows[pid]["median"]
            for pid in arm_pids[:3]
            if isinstance(rows[pid]["median"], (int, float))
        ]
        late = [
            rows[pid]["median"]
            for pid in arm_pids[3:]
            if isinstance(rows[pid]["median"], (int, float))
        ]
        return (
            statistics.mean(late) - statistics.mean(early)
            if len(early) == 3 and len(late) == 3
            else None
        )

    on_position = position_term(ON_PIDS)
    off_position = position_term(OFF_PIDS)
    position_terms = [
        value for value in (on_position, off_position) if value is not None
    ]
    position = statistics.mean(position_terms) if len(position_terms) == 2 else None
    position_sem = sem(position_terms) if len(position_terms) == 2 else None
    position_contributed = (
        position is not None and threshold is not None and abs(position) > threshold / 2
    )
    if position_contributed and level_status == "CLAIMED":
        level_status = "POSITION-CONTRIBUTED"

    def tail_count(arm_pids):
        return sum(
            1
            for pid in arm_pids
            for rep in rows[pid]["reps"]
            if not rep.get("cold")
            and isinstance(rep.get("wall_ms"), (int, float))
            and rep["wall_ms"] >= 250
        )

    def steady_count(arm_pids):
        return sum(
            1
            for pid in arm_pids
            for rep in rows[pid]["reps"]
            if not rep.get("cold") and isinstance(rep.get("wall_ms"), (int, float))
        )

    on_tail = tail_count(ON_PIDS)
    off_tail = tail_count(OFF_PIDS)
    on_steady = steady_count(ON_PIDS)
    off_steady = steady_count(OFF_PIDS)
    fisher_p = fisher_exact(
        on_tail, on_steady - on_tail, off_tail, off_steady - off_tail
    )
    elapsed_match = re.search(r"R264-DONE .*active_card_elapsed_s=(\d+)", session)
    elapsed = elapsed_match.group(1) if elapsed_match else "missing"
    status = level_status if complete else "INSTRUMENT_FINDING"
    lines = [
        "# R265 alternating-pair size terminal",
        "",
        "CONFIGURATION brief_md5="
        + md5(REPO / "evidence/p13-1218/briefs/r265.md")
        + "; wheel_so_md5=7f741814096164ab1883328c11882965; releases=1,0,0,1,1,0,0,1,1,0,0,1; cold_excluded=1.",
        f"SESSION active_card_elapsed_s={elapsed} run_rc={run_rc}.",
        "HARNESS=R264 reading-board probe; WINDOW=nine steady repetitions with cold excluded; percentages=not_computed.",
        "",
    ]
    for pid in PIDS:
        row = rows[pid]
        pair = next(
            (index + 1 for index, pair in enumerate(PAIRS) if pid in pair), "missing"
        )
        arm = "ON" if pid in ON_PIDS else "OFF"
        lines.append(
            "PROCESS pid={} pair={} arm={} release={} wheel_so_md5={} prompt_tokens={} churn_state_label={} median_ms={} spread_ms={} complete_process={} valid={} rc={}.".format(
                pid,
                pair,
                arm,
                row["release"],
                row["wheel"],
                row["prompt_tokens"],
                str(row["churn_state_label"]).lower(),
                fmt(row["median"]),
                fmt(row["spread"]),
                str(row["complete"]).lower(),
                str(bool(row["data"].get("valid"))).lower(),
                row["rc"],
            )
        )
    lines.append(
        "R265-LEVEL on_mean_ms={} off_mean_ms={} contrast_ms={} off_between_process_sem_ms={} acceptance_threshold_ms={} pair_contrasts_ms={} sign_agrees={} five_of_six={} status={}.".format(
            fmt(on_mean),
            fmt(off_mean),
            fmt(contrast),
            fmt(off_sem),
            fmt(threshold),
            json.dumps(pair_contrasts, separators=(",", ":")),
            str(sign_agrees).lower(),
            str(five_of_six).lower(),
            level_status,
        )
    )
    lines.append(
        f"R265-POSITION on_position_ms={fmt(on_position)} off_position_ms={fmt(off_position)} P_ms={fmt(position)} P_sem_ms={fmt(position_sem)} half_acceptance_threshold_ms={fmt(threshold / 2 if threshold is not None else None)} position_contributed={str(position_contributed).lower()}."
    )
    lines.append(
        "R265-TAIL on_tail=%d off_tail=%d on_steady=%d off_steady=%d fisher_exact_p=%s."  # noqa: UP031
        % (on_tail, off_tail, on_steady, off_steady, fmt(fisher_p))
    )
    lines.append(
        f"R265-STATE on_group_mean_ms={fmt(on_mean)} base_reference_ms=144.331400 pr_reference_ms=128.909000 wheel_so_md5=7f741814096164ab1883328c11882965 cross_build_subtraction=not_computed."
    )
    lines.append("IDENTITY status=not_applicable gen_tokens=0.")
    effective_rc = run_rc or (0 if status != "INSTRUMENT_FINDING" else 2)
    lines.append(
        f"TERMINAL run_rc={effective_rc}; milliseconds_primary=true; percentages=not_computed; build_comparison=not_computed."
    )
    (out / "terminal.md").write_text("\n".join(lines) + "\n")
    analysis = {
        "status": status,
        "level_status": level_status,
        "active_card_elapsed_s": elapsed,
        "complete": complete,
        "on_mean_ms": on_mean,
        "off_mean_ms": off_mean,
        "contrast_ms": contrast,
        "off_between_process_sem_ms": off_sem,
        "acceptance_threshold_ms": threshold,
        "pair_contrasts_ms": pair_contrasts,
        "sign_agrees": sign_agrees,
        "five_of_six": five_of_six,
        "on_position_ms": on_position,
        "off_position_ms": off_position,
        "position_ms": position,
        "position_sem_ms": position_sem,
        "position_contributed": position_contributed,
        "on_tail": on_tail,
        "off_tail": off_tail,
        "fisher_exact_p": fisher_p,
        "processes": rows,
    }
    (out / "analysis.json").write_text(
        json.dumps(analysis, indent=2, default=str) + "\n"
    )
    print(f"R265-FINALIZE status={status} run_rc={effective_rc}")
    return effective_rc


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

ACCEPTED_SET = [152.378, 154.119, 154.631, 155.810, 156.367, 157.832]
REFERENCE_MEDIAN = 155.2205
SCATTER = 5.454
SHIPPING = 151.137750
COUNTER_KEYS = (
    "hits",
    "inserts",
    "evictions",
    "cache_peak",
    "cap",
    "effective_cap",
    "resident_entries",
    "resident_bytes",
)


def main():
    if len(sys.argv) != 5:
        raise SystemExit(
            "usage: r145_wall_analyze.py RESULTS_DIR LOGS_DIR OUT_DIR WHEEL_MD5"
        )
    results_dir, logs_dir, out_dir = map(Path, sys.argv[1:4])
    wheel_md5 = sys.argv[4]
    out_dir.mkdir(parents=True, exist_ok=True)
    start_iso = datetime.now(UTC).isoformat().replace("+00:00", "Z")
    start_epoch = int(time.time())
    failed = 0
    rc = 0
    try:
        sessions = []
        for session in ("s1", "s2"):
            arms = {}
            for arm in ("control", "candidate"):
                path = results_dir / f"{session}-{arm}-unprofiled.json"
                payload = json.loads(path.read_text())
                if payload["wheel_so_md5"] != wheel_md5:
                    raise RuntimeError(f"wheel mismatch for {path}")
                if not payload.get("valid") or not payload.get("complete"):
                    raise RuntimeError(f"invalid arm for {path}")
                steady = payload["steady"]
                route_counters = [
                    {key: record.get(key) for key in COUNTER_KEYS}
                    for record in payload.get("reps", [])
                    if not record.get("cold") and not record.get("error")
                ]
                log_path = logs_dir / f"{session}-{arm}-unprofiled.log"
                occupancy_line = ""
                if log_path.exists():
                    occupancy_line = next(
                        (
                            line
                            for line in log_path.read_text(
                                errors="replace"
                            ).splitlines()
                            if "blocks_per_CU" in line
                        ),
                        "",
                    )
                baseline = None
                if arm == "control":
                    median = steady["median_ms"]
                    baseline = {
                        "control_median_ms": median,
                        "accepted_set_min_ms": min(ACCEPTED_SET),
                        "accepted_set_max_ms": max(ACCEPTED_SET),
                        "within_accepted_set": min(ACCEPTED_SET)
                        <= median
                        <= max(ACCEPTED_SET),
                        "reference_median_ms": REFERENCE_MEDIAN,
                        "delta_from_reference_ms": median - REFERENCE_MEDIAN,
                        "scatter_limit_ms": SCATTER,
                        "within_scatter": abs(median - REFERENCE_MEDIAN) <= SCATTER,
                        "shipping_median_ms": SHIPPING,
                        "delta_from_shipping_ms": median - SHIPPING,
                    }
                    baseline["baseline_gate_basis"] = "accepted_set_range"
                    baseline["baseline_gate_pass"] = baseline["within_accepted_set"]
                    baseline["reference_scatter_context"] = baseline["within_scatter"]
                arms[arm] = {
                    "median_ms": steady["median_ms"],
                    "n_steady": steady["n"],
                    "spread_ms": steady["spread_ms"],
                    "valid": payload["valid"],
                    "complete": payload["complete"],
                    "stream_bank_match": payload["stream_bank_match"],
                    "wheel_md5": payload["wheel_so_md5"],
                    "route_counters": route_counters,
                    "occupancy_line": occupancy_line,
                    "baseline": baseline,
                }
            delta = arms["control"]["median_ms"] - arms["candidate"]["median_ms"]
            baseline_pass = arms["control"]["baseline"]["baseline_gate_pass"]
            item = {
                "session": session,
                "arms": arms,
                "delta_ms": delta,
                "bar_min_delta_ms": 6,
                "bar_met": delta >= 6,
                "candidate_faster": delta > 0,
                "baseline_gate_pass": baseline_pass,
                "session_gate_pass": delta >= 6 and baseline_pass,
                "closure_context": True,
                "graded_gain": False,
            }
            (out_dir / f"{session}.json").write_text(
                json.dumps(item, indent=2, sort_keys=True) + "\n"
            )
            sessions.append(item)
            print("R145-WALL-SESSION " + json.dumps(item, sort_keys=True), flush=True)
        bar_met_both = all(item["bar_met"] for item in sessions)
        baseline_pass_both = all(item["baseline_gate_pass"] for item in sessions)
        summary = {
            "wheel_md5": wheel_md5,
            "sessions": sessions,
            "bar_met_both": bar_met_both,
            "baseline_gate_pass_both": baseline_pass_both,
            "wall_gate_pass": bar_met_both and baseline_pass_both,
            "closure_context": True,
            "graded_gain": False,
            "percentage_published": False,
            "accepted_set_ms": ACCEPTED_SET,
            "reference_median_ms": REFERENCE_MEDIAN,
            "scatter_ms": SCATTER,
            "shipping_median_ms": SHIPPING,
        }
        (out_dir / "summary.json").write_text(
            json.dumps(summary, indent=2, sort_keys=True) + "\n"
        )
        print(
            "R145-WALL-SUMMARY "
            + json.dumps(
                {
                    key: summary[key]
                    for key in (
                        "wheel_md5",
                        "bar_met_both",
                        "baseline_gate_pass_both",
                        "wall_gate_pass",
                        "closure_context",
                        "graded_gain",
                    )
                },
                sort_keys=True,
            ),
            flush=True,
        )
        rc = 0 if summary["wall_gate_pass"] else 1
        failed = int(not summary["wall_gate_pass"])
    except Exception as error:
        failed = 1
        rc = 1
        print(
            f"R145-WALL-ANALYSIS-ABORT {type(error).__name__}: {error}",
            file=sys.stderr,
            flush=True,
        )
        raise
    finally:
        done_iso = datetime.now(UTC).isoformat().replace("+00:00", "Z")
        done_epoch = int(time.time())
        (out_dir / "analysis-session.env").write_text(
            f"start_iso={start_iso}\nstart_epoch={start_epoch}\ndone_iso={done_iso}\ndone_epoch={done_epoch}\n"
            f"elapsed_s={done_epoch - start_epoch}\nfailed={failed}\nrc={rc}\ngpu_used=false\nbuild=false\nwheel_md5={wheel_md5}\n"
        )
    print(f"R145-WALL-ANALYSIS-DONE failed={failed} rc={rc}", flush=True)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())

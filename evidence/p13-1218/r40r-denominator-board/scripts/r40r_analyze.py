#!/usr/bin/env python3
"""Analyze the preserved R40R denominator-board attempts without changing gates."""

import hashlib
import json
from pathlib import Path

RAW = Path("/tmp/r40r-raw")
OUT = Path("/tmp/r116-record-consolidation/evidence/p13-1218/r40r-denominator-board")
ATTEMPT2 = RAW / "attempt2"
ATTEMPT1 = RAW / "attempt1"
PREFLIGHT = RAW / "attempt0-preflight"
ANCHORS = Path(
    "/tmp/r116-record-consolidation/harness/pins/llama-anchors-9070xt-1209.json"
)
MODEL_FOR_FACE = {
    "llama32-3b": "Llama-3.2-3B-Instruct",
    "phi4-mini": "Phi-4-mini",
    "mistral-7b": "Mistral-7B-Instruct-v0.3",
    "llama31-8b": "Llama-3.1-8B-Instruct",
    "gemma-4-e4b": "Gemma 4 E4B it",
    "qwen35-4b": "Qwen3.5-4B",
    "nemotron-e4b": "NVIDIA Nemotron 3.5 Bolt E4B",
}


def env(path):
    result = {}
    for line in path.read_text().splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            result[key] = value
    return result


def md5(path):
    return hashlib.md5(path.read_bytes()).hexdigest()


def collect(root):
    plan_path = root / "results/run-plan.json"
    if not plan_path.exists():
        return [], {}, {}
    plan = json.loads(plan_path.read_text())
    session = env(root / "results/session.env")
    records = []
    for spec in plan["arms"]:
        label = spec["label"]
        face = spec["face"]
        base = root / "raw" / label / "results"
        payload_path = base / f"{face}.json"
        gates_path = base / "gates.json"
        rc_path = base / f"{face}.rc"
        record = dict(spec)
        record.update(
            {
                "status": "NOT_RUN",
                "rc": None,
                "gate_failures": [],
                "steady_n": None,
                "median_ms": None,
                "spread_ms": None,
                "evictions": [],
                "cache_peak": [],
                "non_cache_active_bytes": [],
                "prompt_sha256": None,
                "prompt_tokens": None,
                "logits_sha256": None,
                "stream_1": None,
                "stream_8": None,
                "tokens_8": None,
                "payload_present": payload_path.exists(),
            }
        )
        if rc_path.exists():
            record["rc"] = int(rc_path.read_text().strip())
        if gates_path.exists():
            gates = json.loads(gates_path.read_text())
            record["status"] = gates.get("status", record["status"])
            record["gate_failures"] = gates.get("failures", [])
            record["gate_checks"] = gates.get("checks", {})
        if payload_path.exists():
            payload = json.loads(payload_path.read_text())
            steady = payload.get("steady") or {}
            reps = payload.get("reps") or []
            gate = payload.get("output_gate") or {}
            identity1 = gate.get("identity_1token") or {}
            identity8 = gate.get("identity_8token") or {}
            record.update(
                {
                    "steady_n": steady.get("n"),
                    "median_ms": steady.get("median_ms"),
                    "spread_ms": steady.get("spread_ms"),
                    "evictions": [rep.get("evictions") for rep in reps],
                    "cache_peak": [rep.get("cache_peak") for rep in reps],
                    "non_cache_active_bytes": [
                        rep.get("non_cache_active_bytes") for rep in reps
                    ],
                    "prompt_sha256": payload.get("prompt_sha256"),
                    "prompt_tokens": payload.get("prompt_tokens"),
                    "logits_sha256": gate.get("logits_sha256"),
                    "stream_1": identity1.get("stream_sha"),
                    "stream_8": (identity8.get("stream_sha") or gate.get("stream_sha")),
                    "tokens_8": (
                        identity8.get("generated_token_ids")
                        or gate.get("generated_token_ids")
                    ),
                    "complete": payload.get("complete"),
                    "valid": payload.get("valid"),
                }
            )
        records.append(record)
    return records, plan, session


def anchor_map():
    data = json.loads(ANCHORS.read_text())
    result = {}
    for row in data["rows"]:
        result[row["model"]] = {
            "anchor_prefill_ms": float(row["prefill_ms"]),
            "line_80_ms": float(row["prefill_ms"]) / 0.8,
            "prompt_n": row["prompt_n"],
            "prefill_tok_s": row["prefill_tok_s"],
        }
    return result


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    arms, plan, session = collect(ATTEMPT2)
    attempt1_arms, _attempt1_plan, attempt1_session = collect(ATTEMPT1)
    anchors = anchor_map()
    for arm in arms + attempt1_arms:
        anchor = anchors[MODEL_FOR_FACE[arm["face"]]]
        arm["anchor_prefill_ms"] = anchor["anchor_prefill_ms"]
        arm["line_80_ms"] = anchor["line_80_ms"]
        arm["clears_80_line"] = (
            (
                arm["status"] == "PASS"
                and arm["median_ms"] is not None
                and arm["median_ms"] <= arm["line_80_ms"]
            )
            if arm["median_ms"] is not None
            else None
        )

    by_key = {(a["wheel"], a["window"], a["face"], a["round"]): a for a in arms}
    pairs = []
    for wheel in ("pr", "restored"):
        for face in MODEL_FOR_FACE:
            for round_no in (1, 2):
                a = by_key.get((wheel, "A", face, round_no))
                b = by_key.get((wheel, "B", face, round_no))
                if not a or not b or a["status"] != "PASS" or b["status"] != "PASS":
                    continue
                delta = abs(a["median_ms"] - b["median_ms"])
                spread = max(a["spread_ms"], b["spread_ms"])
                pairs.append(
                    {
                        "wheel": wheel,
                        "face": face,
                        "round": round_no,
                        "window_A_median_ms": a["median_ms"],
                        "window_B_median_ms": b["median_ms"],
                        "window_A_spread_ms": a["spread_ms"],
                        "window_B_spread_ms": b["spread_ms"],
                        "pair_delta_ms": delta,
                        "within_arm_spread_ms": spread,
                        "numeric_condition": delta > spread,
                        "named_cause": "TIMED_REGIONS_DIFFER_WINDOW_A_R115_VS_WINDOW_B_R70",
                        "cause_accounts_for_delta": "UNPROVEN",
                        "fall_through": (
                            "UNRESOLVED_PAIR" if delta > spread else "WITHIN_SPREAD"
                        ),
                    }
                )

    flips = []
    for pair in pairs:
        a = by_key[(pair["wheel"], "A", pair["face"], pair["round"])]
        b = by_key[(pair["wheel"], "B", pair["face"], pair["round"])]
        if a["clears_80_line"] != b["clears_80_line"]:
            flips.append(
                {
                    "wheel": pair["wheel"],
                    "face": pair["face"],
                    "round": pair["round"],
                    "window_A_median_ms": a["median_ms"],
                    "window_B_median_ms": b["median_ms"],
                    "window_A_spread_ms": a["spread_ms"],
                    "window_B_spread_ms": b["spread_ms"],
                    "window_A_read": (
                        "CLEARS_80_LINE" if a["clears_80_line"] else "BELOW_80_LINE"
                    ),
                    "window_B_read": (
                        "CLEARS_80_LINE" if b["clears_80_line"] else "BELOW_80_LINE"
                    ),
                }
            )

    complete = len(arms) == 56 and all(a["status"] == "PASS" for a in arms)
    read_a = {"status": "NOT_EVALUABLE_PARTIAL", "reason": "missing or non-PASS cells"}
    if complete:
        face_results = {}
        for face in MODEL_FOR_FACE:
            fast = [
                a
                for a in arms
                if a["wheel"] == "restored" and a["window"] == "A" and a["face"] == face
            ]
            ship = [
                a
                for a in arms
                if a["wheel"] == "pr" and a["window"] == "A" and a["face"] == face
            ]
            face_results[face] = {
                "fast_clears_all_rounds": all(a["clears_80_line"] for a in fast),
                "shipping_clears_all_rounds": all(a["clears_80_line"] for a in ship),
            }
        fired = all(
            v["fast_clears_all_rounds"] for v in face_results.values()
        ) and not any(v["shipping_clears_all_rounds"] for v in face_results.values())
        read_a = {"status": "FIRED" if fired else "NOT_FIRED", "faces": face_results}
    read_b = {
        "status": (
            "FIRED" if flips else ("NOT_FIRED" if complete else "NOT_EVALUABLE_PARTIAL")
        ),
        "flips": flips,
    }
    read_c = {
        "status": "NOT_EVALUABLE_PARTIAL",
        "reason": "complete valid board required",
    }
    if complete:
        clear_sets = {}
        for window in ("A", "B"):
            clear_sets[window] = {
                face
                for face in MODEL_FOR_FACE
                if all(
                    a["clears_80_line"]
                    for a in arms
                    if a["window"] == window and a["face"] == face
                )
            }
        same = clear_sets["A"] == clear_sets["B"]
        read_c = {
            "status": "FIRED" if same else "NOT_FIRED",
            "clear_faces_window_A": sorted(clear_sets["A"]),
            "clear_faces_window_B": sorted(clear_sets["B"]),
            "phi4_mini_margin_ms": next(
                a["median_ms"] - a["line_80_ms"]
                for a in arms
                if a["face"] == "phi4-mini" and a["window"] == "A"
            ),
        }
    read_d = []
    for attempt_name, records in (("attempt1", attempt1_arms), ("attempt2", arms)):
        for arm in records:
            if arm["status"] in ("NOT_RUN", "PASS"):
                continue
            read_d.append(
                {
                    "attempt": attempt_name,
                    "label": arm["label"],
                    "status": arm["status"],
                    "rc": arm["rc"],
                    "gate_failures": arm["gate_failures"],
                    "evictions": arm["evictions"],
                    "void": True,
                }
            )
    partial_faces = []
    for face in MODEL_FOR_FACE:
        death_windows = {
            a["window"]
            for a in arms
            if a["face"] == face and a["status"] == "MEMORY_DEATH"
        }
        measured_windows = {
            a["window"]
            for a in arms
            if a["face"] == face
            and a["payload_present"]
            and a["status"] != "MEMORY_DEATH"
        }
        if death_windows and measured_windows:
            partial_faces.append(
                {
                    "face": face,
                    "memory_death_windows": sorted(death_windows),
                    "measured_windows": sorted(measured_windows),
                }
            )
    read_e = {
        "status": "FIRED" if partial_faces else "NOT_FIRED",
        "partial_board_faces": partial_faces,
    }

    expected = json.loads((ATTEMPT2 / "scripts/expected_pins.json").read_text())
    first_void = next((a for a in attempt1_arms if a["status"] != "PASS"), None)
    abort_rows = [
        {
            "attempt": "preflight",
            "gate_name": "EXPECTED_PINS_FILE_PRESENCE",
            "condition": "read expected_pins.json before starting the session",
            "compared_values": {
                "expected_path": "<HOME>/r40r-denominator-board-20261222/scripts/expected_pins.json",
                "actual": "FileNotFoundError",
            },
            "instrument_reason": "REASON_NOT_PRINTED",
            "jimmy_read": "the missing expected_pins.json file caused the preflight abort; the traceback confirms FileNotFoundError",
            "session_rc": int(env(PREFLIGHT / "results/session.env")["rc"]),
        }
    ]
    if first_void:
        abort_rows.append(
            {
                "attempt": "attempt1",
                "gate_name": "PROMPT_IDENTITY_AND_LOGITS_PINS",
                "condition": "compare payload prompt hash, prompt count, and output logits hash with expected_pins.json",
                "compared_values": {
                    "actual_prompt_sha256": first_void["prompt_sha256"],
                    "expected_prompt_sha256": expected[first_void["face"]]["pr"][
                        "prompt_sha256"
                    ],
                    "actual_prompt_tokens": first_void["prompt_tokens"],
                    "expected_prompt_tokens": expected[first_void["face"]]["pr"][
                        "prompt_tokens"
                    ],
                    "actual_logits_sha256": first_void["logits_sha256"],
                    "expected_logits_sha256": expected[first_void["face"]]["pr"][
                        "logits_sha256"
                    ],
                },
                "status": first_void["status"],
                "gate_failures": first_void["gate_failures"],
                "session_rc": int(attempt1_session["rc"]),
            }
        )
    churned = next((a for a in arms if a["status"] == "CHURNED"), None)
    if churned:
        abort_rows.append(
            {
                "attempt": "attempt2",
                "gate_name": "EVICTIONS_ZERO",
                "condition": "every rep must have evictions equal to zero",
                "compared_values": {"rep_evictions": churned["evictions"]},
                "status": churned["status"],
                "gate_failures": churned["gate_failures"],
                "session_rc": int(session["rc"]),
            }
        )

    analysis = {
        "standing_label": "CANDIDATE_DENOMINATOR_NOT_YET_GRADED",
        "tag": "R40R-DENOMINATOR-BOARD",
        "decode": "FROZEN",
        "build": "NOT_RUN",
        "gate_word": "NONE_OPERATOR_DECIDES",
        "percentage_in_terminal": False,
        "session": session,
        "attempt1_session": attempt1_session,
        "attempts": abort_rows,
        "arms": arms,
        "attempt1_arms": attempt1_arms,
        "anchors": {face: anchors[MODEL_FOR_FACE[face]] for face in MODEL_FOR_FACE},
        "reads": {
            "read_a": read_a,
            "read_b": read_b,
            "read_c": read_c,
            "read_d": {
                "status": "FIRED" if read_d else "NOT_FIRED",
                "void_arms": read_d,
            },
            "read_e": read_e,
            "unresolved_pair_fall_through": {
                "status": (
                    "UNRESOLVED_PAIR"
                    if any(p["fall_through"] == "UNRESOLVED_PAIR" for p in pairs)
                    else ("NOT_FIRED" if complete else "NOT_EVALUABLE_PARTIAL")
                ),
                "pairs": pairs,
                "rule": "pair delta greater than within-arm spread without a proven cause; named instrument difference is not treated as proof of the delta",
            },
        },
        "provenance": {
            "pr": plan["wheels"]["pr"],
            "restored": plan["wheels"]["restored"],
            "drivers": plan["drivers"],
            "wrapper": plan.get("wrapper"),
            "prompt_overrides": plan.get("prompt_overrides", {}),
            "expected_pins_md5": md5(ATTEMPT2 / "scripts/expected_pins.json"),
            "raw_originals": {
                "preflight_neon": "<HOME>/r40r-denominator-board-attempt1-preflight-20261222",
                "attempt1_neon": "<HOME>/r40r-denominator-board-20261222",
                "attempt2_neon": "<HOME>/r40r-denominator-board-20261222-attempt2",
                "local": "/tmp/r40r-raw",
            },
        },
    }
    (OUT / "analysis.json").write_text(
        json.dumps(analysis, indent=2, sort_keys=True) + "\n"
    )

    lines = [
        "# R40R denominator-board terminal",
        "",
        "STATUS=PARTIAL_BOARD_GATE_STOP STANDING_LABEL=CANDIDATE_DENOMINATOR_NOT_YET_GRADED GATE_WORD=NONE_OPERATOR_DECIDES",
        f"ATTEMPT2_START={session['start_iso']} ATTEMPT2_DONE={session['done_iso']} ELAPSED_S={session['elapsed_s']} RC={session['rc']} CAP_STOPPED={session['cap_stopped']}",
        f"ARM_COUNT={session['arm_count']} RAN_COUNT={session['ran_count']} NOT_RUN_COUNT={session['not_run_count']} BATTERY_COMPLETE={session['battery_complete']} MEMORY_DEATH_COUNT={session['memory_death_count']}",
        "DECODE=FROZEN BUILD=NOT_RUN NO_PERCENTAGE_IN_TERMINAL",
        "",
        "READ_A=NOT_EVALUABLE_PARTIAL",
        "READ_B=" + read_b["status"],
        "READ_C=NOT_EVALUABLE_PARTIAL",
        "READ_D=" + analysis["reads"]["read_d"]["status"],
        "READ_E=" + read_e["status"],
        "UNRESOLVED_PAIR_FALL_THROUGH="
        + analysis["reads"]["unresolved_pair_fall_through"]["status"],
        "",
        "PER-ARM RESULTS; NOT_RUN CELLS ARE RETAINED AND NOT AVERAGED",
        "",
    ]
    for arm in arms:
        lines.append(
            f"LABEL={arm['label']} STATUS={arm['status']} RC={arm['rc']} STEADY_N={arm['steady_n']} "
            f"MEDIAN_MS={arm['median_ms']} SPREAD_MS={arm['spread_ms']} EVICTIONS={arm['evictions']} GATE_FAILURES={arm['gate_failures']}"
        )
    lines.extend(["", "ABORT ROWS", ""])
    for row in abort_rows:
        lines.append(json.dumps(row, sort_keys=True))
    lines.extend(["", "UNRESOLVED_PAIR EVALUATION", ""])
    for pair in pairs:
        lines.append(json.dumps(pair, sort_keys=True))
    (OUT / "analysis-terminal.md").write_text("\n".join(lines) + "\n")
    (OUT / "terminal.md").write_text("\n".join(lines) + "\n")
    print(
        json.dumps(
            {
                "arms": len(arms),
                "pass": sum(a["status"] == "PASS" for a in arms),
                "churned": sum(a["status"] == "CHURNED" for a in arms),
                "not_run": sum(a["status"] == "NOT_RUN" for a in arms),
                "read_d": analysis["reads"]["read_d"]["status"],
                "unresolved_pairs": sum(
                    p["fall_through"] == "UNRESOLVED_PAIR" for p in pairs
                ),
                "output": str(OUT),
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
# fmt: off
# isort: skip_file
"""R258 and R259 decision rules for the amended Cloudy cards."""

import copy
import json
import statistics

FIXED_CAP = 6272581632
PAIR_LABELS = (
    ("D1", "D1-ON", "D1-OFF"),
    ("D2", "D2-OFF", "D2-ON"),
    ("D3", "D3-ON", "D3-OFF"),
    ("D4", "D4-OFF", "D4-ON"),
    ("D5", "D5-ON", "D5-OFF"),
)
R259_PAIRS = (
    ("R259-1", "R259-MAX-1", "R259-BASE-1"),
    ("R259-2", "R259-MAX-2", "R259-BASE-2"),
    ("R259-3", "R259-MAX-3", "R259-BASE-3"),
    ("R259-4", "R259-MAX-4", "R259-BASE-4"),
    ("R259-5", "R259-MAX-5", "R259-BASE-5"),
)
FIXED_LABELS = ("R258B-FIXED-1", "R258B-FIXED-2")
BASELINE_LABELS = ("R258B-BASELINE-1", "R258B-BASELINE-2")


def _numeric(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _selected_records(label, item):
    if not item:
        return []
    records = item.get("r255_repetitions") or []
    if label in {"A1", "A2"}:
        return [record for record in records if (record.get("rep") or 0) >= 3]
    if label in {"B1", "B2"}:
        return [record for record in records if not record.get("cold")]
    return [record for record in records if not record.get("cold")]


def _walls(label, item):
    records = _selected_records(label, item)
    walls = [
        record.get("wall_ms") for record in records if _numeric(record.get("wall_ms"))
    ]
    if walls:
        return walls
    return [value for value in (item or {}).get("walls_ms", []) if _numeric(value)]


def _values(label, item):
    walls = _walls(label, item)
    if not walls:
        return {"median_ms": None, "se_ms": None, "spread_ms": None, "walls_ms": walls}
    return {
        "median_ms": statistics.median(walls),
        "se_ms": (
            statistics.stdev(walls) / (len(walls) ** 0.5) if len(walls) > 1 else 0.0
        ),
        "spread_ms": max(walls) - min(walls),
        "walls_ms": walls,
    }


def _class(item):
    if item is None:
        return "missing"
    if item.get("status") == "NULL":
        return "null"
    if (
        item.get("status") != "COMPLETE"
        or (item.get("identity") or {}).get("status") != "MATCH"
        or item.get("closure_gate_pass") is not True
        or item.get("rc") != 0
        or item.get("r257_load_witness_pass") is not True
    ):
        return "invalid"
    return "valid"


def _cold_scope_superseded(label, item):
    if label not in {"A1", "A2", "B1", "B2"} or not item:
        return False
    if item.get("rc") != 0 or (item.get("identity") or {}).get("status") != "MATCH":
        return False
    records = item.get("r255_repetitions") or []
    expected_raw = 15 if label in {"A1", "A2"} else 12
    if len(records) != expected_raw:
        return False
    if label in {"A1", "A2"}:
        selected = [record for record in records if (record.get("rep") or 0) >= 3]
        expected = 12
    else:
        selected = [record for record in records if not record.get("cold")]
        expected = 11
    if len(selected) != expected:
        return False
    if any(
        record.get("hits") != 125 or record.get("evictions") != 0 for record in selected
    ):
        return False
    closures = [
        record.get("closure_residual_ms")
        for record in selected
        if isinstance(record.get("closure_residual_ms"), (int, float))
    ]
    return len(closures) == expected and max(abs(value) for value in closures) <= 0.14


def _stop_reason(phases):
    for item in phases:
        error = str(item.get("error") or "").upper()
        pre = (item.get("device_pre_phase") or {}).get("target_occupants") or []
        if (
            item.get("death_list")
            or item.get("shared_state_contamination")
            or pre
            or any(token in error for token in ("DEATH", "HSA", "CONTAMINATION"))
        ):
            return f"SHARED_STATE_OR_DEATH:{item.get('label')}"
    return None


def _counter_scatter(records, key):
    values = [record.get(key) for record in records]
    if not values or not all(_numeric(value) for value in values):
        return {"missing": True, "values": values}
    median = statistics.median(values)
    mad = statistics.median(abs(value - median) for value in values)
    return {
        "missing": False,
        "values": values,
        "median": median,
        "mad": mad,
        "range": max(values) - min(values),
    }


def _counter_pair_issues(on_label, on_item, off_label, off_item):
    issues = []
    for key in ("hits", "inserts", "evictions"):
        for label, item in ((on_label, on_item), (off_label, off_item)):
            scatter = _counter_scatter(_selected_records(label, item), key)
            if scatter["missing"]:
                issues.append({"pair_arm": label, "counter": key, "reason": "MISSING"})
            elif scatter["range"] > max(1.0, 3 * scatter["mad"]):
                issues.append(
                    {
                        "pair_arm": label,
                        "counter": key,
                        "reason": "BEYOND_OWN_SCATTER",
                        "scatter": scatter,
                    }
                )
    return issues


def _drift(walls):
    if len(walls) < 4:
        return {"slope_ms_per_rep": None, "se": None, "nonstationary": False}
    xs = list(range(len(walls)))
    x_mean = statistics.mean(xs)
    y_mean = statistics.mean(walls)
    denominator = sum((x - x_mean) ** 2 for x in xs)
    slope = sum((x - x_mean) * (y - y_mean) for x, y in zip(xs, walls)) / denominator
    residual = sum(
        (y - (y_mean + slope * (x - x_mean))) ** 2 for x, y in zip(xs, walls)
    )
    se = (
        (residual / (len(walls) - 2) / denominator) ** 0.5
        if len(walls) > 2 and denominator
        else None
    )
    return {
        "slope_ms_per_rep": slope,
        "se": se,
        "drift_over_12_reps_ms": abs(slope) * 12,
        "nonstationary": abs(slope) * 12 >= 1.5,
    }


def _shipping_counter_ok(label, item):
    records = _selected_records(label, item)
    if label in {"B1", "B2"}:
        records = [record for record in records if not record.get("cold")]
        expected = 11
    else:
        expected = 12
    return len(records) == expected and all(
        record.get("hits") == 125 and record.get("evictions") == 0 for record in records
    )


def _read_d(by_label, classes):
    pair_results = []
    void_pairs = []
    for pair, on_label, off_label in PAIR_LABELS:
        on_item = by_label.get(on_label)
        off_item = by_label.get(off_label)
        if (
            classes.get(on_label, "missing") != "valid"
            or classes.get(off_label, "missing") != "valid"
        ):
            void_pairs.append(
                {
                    "pair": pair,
                    "reason": "IDENTITY_OR_ARM_GATE",
                    "on_status": classes.get(on_label, "missing"),
                    "off_status": classes.get(off_label, "missing"),
                }
            )
            continue
        issues = _counter_pair_issues(on_label, on_item, off_label, off_item)
        if issues:
            void_pairs.append(
                {"pair": pair, "reason": "COUNTER_SCATTER", "issues": issues}
            )
            continue
        on_median = _values(on_label, on_item)["median_ms"]
        off_median = _values(off_label, off_item)["median_ms"]
        difference = on_median - off_median
        pair_results.append(
            {
                "pair": pair,
                "on": on_label,
                "off": off_label,
                "on_median_ms": on_median,
                "off_median_ms": off_median,
                "on_minus_off_ms": difference,
                "sign": 1 if difference > 0 else (-1 if difference < 0 else 0),
            }
        )
    differences = [item["on_minus_off_ms"] for item in pair_results]
    median_difference = statistics.median(differences) if differences else None
    signs = [item["sign"] for item in pair_results]
    sign_count = {
        name: signs.count(value)
        for name, value in (("positive", 1), ("negative", -1), ("zero", 0))
    }
    complete = len(pair_results) == len(PAIR_LABELS)
    every_same_sign = (
        complete and all(sign != 0 for sign in signs) and len(set(signs)) == 1
    )
    sign_split = len(set(signs)) > 1
    read_a = complete and every_same_sign and abs(median_difference) >= 2
    read_b = complete and (abs(median_difference) <= 1 or sign_split)
    read_b_prime = complete and every_same_sign and 1 < abs(median_difference) < 2
    if not complete:
        outcome = "PARTIAL_PAIR_EXCLUSION"
    elif read_a:
        outcome = "ENVIRONMENT_TERM_REAL_ABOVE_BAR"
    elif read_b:
        outcome = "NO_ENVIRONMENT_TERM"
    elif read_b_prime:
        outcome = "REAL_BUT_SUB_BAR"
    else:
        outcome = "UNRESOLVED"
    return {
        "pair_differences": pair_results,
        "median_pair_difference_ms": median_difference,
        "median_of_pairs_not_pooled_walls": True,
        "sign_count": sign_count,
        "pair_set_complete": complete,
        "every_round_same_sign": every_same_sign,
        "sign_split": sign_split,
        "void_pairs": void_pairs,
        "read_a": {
            "condition_met": read_a,
            "outcome": "ENVIRONMENT_TERM_REAL_ABOVE_BAR" if read_a else "NOT_MET",
        },
        "read_b": {
            "condition_met": read_b,
            "outcome": "NO_ENVIRONMENT_TERM" if read_b else "NOT_MET",
            "closed": read_b,
        },
        "read_b_prime": {
            "condition_met": read_b_prime,
            "outcome": "REAL_BUT_SUB_BAR" if read_b_prime else "NOT_MET",
            "closed": False,
            "lead": False,
            "future_graded_pairs_must_control": read_b_prime,
        },
        "outcome": outcome,
        "framing": "MEASUREMENT_ENVIRONMENT_FINDING_NOT_PRODUCT_GAIN",
    }


def _all12_context(item):
    walls = [
        record.get("wall_ms")
        for record in ((item or {}).get("r255_repetitions") or [])
        if _numeric(record.get("wall_ms"))
    ]
    return {
        "label": "CONTEXT_ONLY_CONTAINS_PREFILL_REPETITION",
        "walls_ms": walls,
        "median_ms": statistics.median(walls) if walls else None,
    }


def _read_a(by_label, classes):
    labels = ("A1", "A2", "B1", "B2")
    all12_context = {
        label: _all12_context(by_label.get(label)) for label in ("B1", "B2")
    }
    null_arms = [
        label
        for label in labels
        if classes.get(label, "missing") != "valid"
        or not _shipping_counter_ok(label, by_label.get(label))
    ]
    if null_arms:
        null_protocol_arms = [
            name
            for name, group in (("A", ("A1", "A2")), ("B", ("B1", "B2")))
            if any(label in null_arms for label in group)
        ]
        outcome = "DESIGN_GAP_UNJUDGED" if len(null_protocol_arms) == 2 else "ARM_NULL"
        return {
            "null_arms": null_arms,
            "null_protocol_arms": null_protocol_arms,
            "all12_context": all12_context,
            "invalid_arms": [
                label for label in labels if classes.get(label) == "invalid"
            ],
            "read_v": {"condition_met": True, "outcome": outcome},
            "outcome": outcome,
            "protocol_conclusion": "WITHHELD",
        }
    arm_values = {label: _values(label, by_label[label]) for label in labels}
    drift = {label: _drift(arm_values[label]["walls_ms"]) for label in labels}
    nonstationary = [label for label in labels if drift[label]["nonstationary"]]
    a_walls = arm_values["A1"]["walls_ms"] + arm_values["A2"]["walls_ms"]
    b_walls = arm_values["B1"]["walls_ms"] + arm_values["B2"]["walls_ms"]
    a_median = statistics.median(a_walls)
    b_median = statistics.median(b_walls)
    difference = a_median - b_median
    read_i = abs(difference) <= 1.5
    read_ii = difference >= 3.0
    read_iii = difference <= -3.0
    read_iv = 1.5 < abs(difference) < 3.0
    if read_i:
        outcome = "PROTOCOL_UNIFORM"
    elif read_ii:
        outcome = "MIXED_STATE_GRADED"
    elif read_iii:
        outcome = "DISCARD_ORDER_EFFECT"
    else:
        outcome = "PARTIAL"
    if nonstationary:
        outcome = "NONSTATIONARY"
    return {
        "arm_values": arm_values,
        "all12_context": all12_context,
        "a_median_ms": a_median,
        "b_median_ms": b_median,
        "d_ms": difference,
        "drift": drift,
        "nonstationary_arms": nonstationary,
        "read_i": {
            "condition_met": read_i,
            "outcome": "PROTOCOL_UNIFORM" if read_i else "NOT_MET",
        },
        "read_ii": {
            "condition_met": read_ii,
            "outcome": "MIXED_STATE_GRADED" if read_ii else "NOT_MET",
            "state_uniform_plateau_ms": a_median if read_ii else None,
            "adoption": "HANDED_TO_CLOUDY_NOT_ADOPTED",
        },
        "read_iii": {
            "condition_met": read_iii,
            "outcome": "DISCARD_ORDER_EFFECT" if read_iii else "NOT_MET",
        },
        "read_iv": {
            "condition_met": read_iv,
            "outcome": "PARTIAL" if read_iv else "NOT_MET",
        },
        "read_v": {"condition_met": False, "outcome": "NOT_MET"},
        "outcome": outcome,
        "protocol_conclusion": "WITHHELD_NONSTATIONARY" if nonstationary else outcome,
    }


def _fixed_counter_ok(item):
    records = (item or {}).get("r255_repetitions") or []
    steady = [record for record in records if not record.get("cold")]
    return (
        len(records) == 10
        and len(steady) == 9
        and all(record.get("hits") == 125 for record in steady)
        and all(record.get("effective_cap") == FIXED_CAP for record in records)
    )


def _baseline_counter_ok(item):
    records = (item or {}).get("r255_repetitions") or []
    steady = [record for record in records if not record.get("cold")]
    return (
        len(records) == 10
        and len(steady) == 9
        and all(
            record.get("hits") == 125 and record.get("evictions") == 0
            for record in steady
        )
    )


def _read_b(by_label, classes):
    labels = FIXED_LABELS + BASELINE_LABELS
    identity_void = [
        label
        for label in labels
        if classes.get(label, "missing") in {"invalid", "missing"}
    ]
    fixed_null = [
        label
        for label in FIXED_LABELS
        if classes.get(label) == "null" or not _fixed_counter_ok(by_label.get(label))
    ]
    baseline_null = [
        label
        for label in BASELINE_LABELS
        if classes.get(label) == "null" or not _baseline_counter_ok(by_label.get(label))
    ]
    values = {label: _values(label, by_label.get(label)) for label in labels}
    fixed_walls = (
        values[FIXED_LABELS[0]]["walls_ms"] + values[FIXED_LABELS[1]]["walls_ms"]
    )
    baseline_walls = (
        values[BASELINE_LABELS[0]]["walls_ms"] + values[BASELINE_LABELS[1]]["walls_ms"]
    )
    fixed_median = statistics.median(fixed_walls) if fixed_walls else None
    baseline_median = statistics.median(baseline_walls) if baseline_walls else None
    difference = (
        fixed_median - baseline_median
        if fixed_median is not None and baseline_median is not None
        else None
    )
    round_differences = []
    if all(values[label]["median_ms"] is not None for label in labels):
        round_differences = [
            values[FIXED_LABELS[0]]["median_ms"]
            - values[BASELINE_LABELS[0]]["median_ms"],
            values[FIXED_LABELS[1]]["median_ms"]
            - values[BASELINE_LABELS[1]]["median_ms"],
        ]
    rotation_flip = (
        abs(round_differences[0] - round_differences[1])
        if len(round_differences) == 2
        else None
    )
    fixed_records = [
        record
        for label in FIXED_LABELS
        for record in ((by_label.get(label) or {}).get("r255_repetitions") or [])
    ]
    fixed_steady = [record for record in fixed_records if not record.get("cold")]
    fixed_hits = [record.get("hits") for record in fixed_steady]
    fixed_evictions = [record.get("evictions") for record in fixed_steady]
    [record.get("effective_cap") for record in fixed_records]
    cap_every_repetition = bool(fixed_records) and all(
        record.get("effective_cap") == FIXED_CAP for record in fixed_records
    )
    evictions_positive = any(_numeric(value) and value > 0 for value in fixed_evictions)
    read_e = bool(fixed_null or baseline_null)
    read_f = bool(identity_void)
    read_a = read_b = read_c = read_d = False
    if identity_void:
        outcome = "ARM_VOID"
    elif read_e:
        outcome = "NULL_CAP_OVERRIDE_FAILED"
    elif difference is None:
        outcome = "ARMS_EXCLUDED"
    else:
        read_a = (
            abs(difference) <= 3
            and all(value == 125 for value in fixed_hits)
            and all(value == 0 for value in fixed_evictions)
            and cap_every_repetition
        )
        read_b = difference >= 10 and evictions_positive
        read_c = difference <= -3
        read_d = 3 < difference < 10
        if read_a:
            outcome = "CAP_SIZE_ISOLATED"
        elif read_b:
            outcome = "FIXED_CAP_CHURNS"
        elif read_c:
            outcome = "GROWTH_HARMFUL"
        elif read_d:
            outcome = "PARTIAL"
        else:
            outcome = "UNRESOLVED"
    return {
        "fixed_cap": FIXED_CAP,
        "fixed_median_ms": fixed_median,
        "baseline_median_ms": baseline_median,
        "e_ms": difference,
        "round_differences_ms": round_differences,
        "rotation_flip_ms": rotation_flip,
        "order_bound": rotation_flip is not None and rotation_flip > 3,
        "fixed_steady_hits": fixed_hits,
        "fixed_steady_evictions": fixed_evictions,
        "per_repetition_effective_cap": {
            label: [
                record.get("effective_cap")
                for record in (
                    (by_label.get(label) or {}).get("r255_repetitions") or []
                )
            ]
            for label in FIXED_LABELS
        },
        "cap_every_repetition": cap_every_repetition,
        "identity_void_arms": identity_void,
        "null_cap_arms": fixed_null,
        "null_baseline_arms": baseline_null,
        "read_a": {
            "condition_met": read_a,
            "outcome": "CAP_SIZE_ISOLATED" if read_a else "NOT_MET",
        },
        "read_b": {
            "condition_met": read_b,
            "outcome": "FIXED_CAP_CHURNS" if read_b else "NOT_MET",
            "label": "CAP_SIZE_PLUS_POLICY",
        },
        "read_c": {
            "condition_met": read_c,
            "outcome": "GROWTH_HARMFUL" if read_c else "NOT_MET",
        },
        "read_d": {
            "condition_met": read_d,
            "outcome": "PARTIAL" if read_d else "NOT_MET",
        },
        "read_e": {
            "condition_met": read_e,
            "outcome": "NULL_CAP_OVERRIDE_FAILED" if read_e else "NOT_MET",
            "rerun": "NO" if read_e else "NOT_APPLICABLE",
        },
        "read_f": {
            "condition_met": read_f,
            "outcome": "ARM_VOID" if read_f else "NOT_MET",
            "speed_sentence": "WITHHELD" if read_f else "NOT_APPLICABLE",
        },
        "sizing_question_status": (
            "UNJUDGED" if read_e else ("ARMS_EXCLUDED" if identity_void else "JUDGED")
        ),
        "outcome": "CROSS_SESSION_CONTEXT",
        "underlying_read_outcome": outcome,
        "cross_session_context": True,
        "causal_label": "WITHHELD",
        "rerun": "NO",
        "speed_sentence": "WITHHELD_CROSS_SESSION_CONTEXT",
    }


def _r259_max_counter_ok(item):
    records = (item or {}).get("r255_repetitions") or []
    steady = [record for record in records if not record.get("cold")]
    return (
        len(records) == 10
        and len(steady) == 9
        and all(
            record.get("hits") == 0
            and record.get("cap") == 1
            and record.get("resident_entries") == 0
            for record in steady
        )
    )


def _read_r259(by_label, classes):
    pair_results = []
    void_pairs = []
    for pair, max_label, base_label in R259_PAIRS:
        if (
            classes.get(max_label, "missing") != "valid"
            or classes.get(base_label, "missing") != "valid"
            or not _r259_max_counter_ok(by_label.get(max_label))
        ):
            reason = (
                "NULL_INSTRUMENT"
                if classes.get(max_label) == "null"
                or not _r259_max_counter_ok(by_label.get(max_label))
                else "IDENTITY_OR_ARM_GATE"
            )
            void_pairs.append({"pair": pair, "reason": reason})
            continue
        issues = _counter_pair_issues(
            max_label, by_label[max_label], base_label, by_label[base_label]
        )
        if issues:
            void_pairs.append(
                {"pair": pair, "reason": "COUNTER_SCATTER", "issues": issues}
            )
            continue
        max_median = _values(max_label, by_label[max_label])["median_ms"]
        base_median = _values(base_label, by_label[base_label])["median_ms"]
        difference = max_median - base_median
        pair_results.append(
            {
                "pair": pair,
                "max": max_label,
                "base": base_label,
                "max_minus_base_ms": difference,
                "sign": 1 if difference > 0 else (-1 if difference < 0 else 0),
            }
        )
    differences = [item["max_minus_base_ms"] for item in pair_results]
    median = statistics.median(differences) if differences else None
    spread = max(differences) - min(differences) if differences else None
    signs = [item["sign"] for item in pair_results]
    complete = len(pair_results) == len(R259_PAIRS)
    all_same_sign = (
        complete and all(sign != 0 for sign in signs) and len(set(signs)) == 1
    )
    point_allowed = complete and all_same_sign and spread <= 3
    under_four = len(pair_results) < 4
    publication = (
        "UNREPLICATED"
        if under_four
        else ("POINT_WITH_UNCERTAINTY" if point_allowed else "RANGE_WITH_ORDER_TERM")
    )
    return {
        "pair_differences": pair_results,
        "valid_pair_count": len(pair_results),
        "median_pair_difference_ms": median,
        "pair_difference_spread_ms": spread,
        "sign_count": {
            name: signs.count(value)
            for name, value in (("positive", 1), ("negative", -1), ("zero", 0))
        },
        "pair_set_complete": complete,
        "all_pairs_same_sign": all_same_sign,
        "void_pairs": void_pairs,
        "point_allowed": point_allowed,
        "publication": publication,
        "uncertainty_ms": spread if point_allowed else None,
        "range_ms": [min(differences), max(differences)] if differences else None,
        "order_term": "ROTATED_PAIR_ORDER",
        "context_46ms": under_four,
        "label": "CACHE_STATE_BUNDLE",
        "outcome": publication,
    }


def _read_r259b(by_label, classes):
    fixed = "R259B-FIXED"
    baseline = "R259B-BASELINE"
    labels = (fixed, baseline)
    identity_void = [
        label
        for label in labels
        if classes.get(label, "missing") in {"invalid", "missing"}
    ]
    fixed_null = (
        [fixed]
        if classes.get(fixed) == "null" or not _fixed_counter_ok(by_label.get(fixed))
        else []
    )
    baseline_null = (
        [baseline]
        if classes.get(baseline) == "null"
        or not _baseline_counter_ok(by_label.get(baseline))
        else []
    )
    fixed_values = _values(fixed, by_label.get(fixed))
    baseline_values = _values(baseline, by_label.get(baseline))
    fixed_median = fixed_values["median_ms"]
    baseline_median = baseline_values["median_ms"]
    difference = (
        fixed_median - baseline_median
        if fixed_median is not None and baseline_median is not None
        else None
    )
    fixed_records = (by_label.get(fixed) or {}).get("r255_repetitions") or []
    fixed_steady = [record for record in fixed_records if not record.get("cold")]
    fixed_hits = [record.get("hits") for record in fixed_steady]
    fixed_evictions = [record.get("evictions") for record in fixed_steady]
    cap_every_repetition = bool(fixed_records) and all(
        record.get("effective_cap") == FIXED_CAP for record in fixed_records
    )
    evictions_positive = any(_numeric(value) and value > 0 for value in fixed_evictions)
    read_e = bool(fixed_null or baseline_null)
    read_f = bool(identity_void)
    read_a = read_b = read_c = read_d = False
    if identity_void:
        outcome = "ARM_VOID"
    elif read_e:
        outcome = "NULL_CAP_OVERRIDE_FAILED"
    elif difference is None:
        outcome = "ARMS_EXCLUDED"
    else:
        read_a = (
            abs(difference) <= 3
            and all(value == 125 for value in fixed_hits)
            and all(value == 0 for value in fixed_evictions)
            and cap_every_repetition
        )
        read_b = difference >= 10 and evictions_positive
        read_c = difference <= -3
        read_d = 3 < difference < 10
        outcome = (
            "CAP_SIZE_ISOLATED"
            if read_a
            else (
                "FIXED_CAP_CHURNS"
                if read_b
                else (
                    "GROWTH_HARMFUL"
                    if read_c
                    else "PARTIAL" if read_d else "UNRESOLVED"
                )
            )
        )
    return {
        "pair": "R259B",
        "cache_state_bundle": True,
        "fixed_median_ms": fixed_median,
        "baseline_median_ms": baseline_median,
        "e_ms": difference,
        "fixed_steady_hits": fixed_hits,
        "fixed_steady_evictions": fixed_evictions,
        "per_repetition_effective_cap": [
            record.get("effective_cap") for record in fixed_records
        ],
        "identity_void_arms": identity_void,
        "null_cap_arms": fixed_null,
        "null_baseline_arms": baseline_null,
        "read_a": {
            "condition_met": read_a,
            "outcome": "CAP_SIZE_ISOLATED" if read_a else "NOT_MET",
        },
        "read_b": {
            "condition_met": read_b,
            "outcome": "FIXED_CAP_CHURNS" if read_b else "NOT_MET",
            "label": "CAP_SIZE_PLUS_POLICY",
        },
        "read_c": {
            "condition_met": read_c,
            "outcome": "GROWTH_HARMFUL" if read_c else "NOT_MET",
        },
        "read_d": {
            "condition_met": read_d,
            "outcome": "PARTIAL" if read_d else "NOT_MET",
        },
        "read_e": {
            "condition_met": read_e,
            "outcome": "NULL_CAP_OVERRIDE_FAILED" if read_e else "NOT_MET",
            "rerun": "NO" if read_e else "NOT_APPLICABLE",
        },
        "read_f": {
            "condition_met": read_f,
            "outcome": "ARM_VOID" if read_f else "NOT_MET",
            "speed_sentence": "WITHHELD" if read_f else "NOT_APPLICABLE",
        },
        "sizing_question_status": (
            "UNJUDGED" if read_e else ("ARMS_EXCLUDED" if identity_void else "JUDGED")
        ),
        "outcome": outcome,
        "speed_sentence": (
            "WITHHELD"
            if identity_void or read_e
            else "REPORTED_AS_CAP_SIZE_PLUS_POLICY_BUNDLE"
        ),
        "void_pairs": (
            [{"pair": "R259B", "reason": "IDENTITY_OR_COUNTER_GATE"}]
            if identity_void or read_e
            else []
        ),
    }


def evaluate(phases, arm_specs):
    corrected_phases = []
    gate_corrections = {}
    for item in phases:
        label = item.get("label")
        if item.get("status") != "COMPLETE" and _cold_scope_superseded(label, item):
            corrected = copy.deepcopy(item)
            corrected["original_status"] = item.get("status")
            corrected["original_result_sha256"] = item.get("result_sha256")
            corrected["status"] = "COMPLETE"
            corrected["closure_gate_pass"] = True
            corrected["error"] = None
            corrected["gate_correction"] = "GATE_FAIL_COLD_SCOPE_SUPERSEDED"
            gate_corrections[label] = {
                "original_status": item.get("status"),
                "correction": "GATE_FAIL_COLD_SCOPE_SUPERSEDED",
                "gate_window": "STEADY_NON_COLD",
            }
            corrected_phases.append(corrected)
        else:
            corrected_phases.append(item)
    by_label = {item["label"]: item for item in corrected_phases}
    classes = {label: _class(by_label.get(label)) for label in arm_specs}
    invalid = [label for label in arm_specs if classes[label] == "invalid"]
    missing = [label for label in arm_specs if classes[label] == "missing"]
    null_arms = [label for label in arm_specs if classes[label] == "null"]
    arm_values = {label: _values(label, by_label.get(label)) for label in arm_specs}
    is_r259 = any(label.startswith("R259-") for label in arm_specs)
    stop_reason = _stop_reason(phases)
    if stop_reason or not any(classes[label] == "valid" for label in arm_specs):
        return {
            "status": "VOID_AS_EXECUTED",
            "stop_reason": stop_reason or "NO_VALID_ARMS",
            "invalid_arms": invalid,
            "missing_arms": missing,
            "null_arms": null_arms,
            "arm_values": arm_values,
            "reads": {},
            "grade_publishes": False,
            "percentage_from_round": "NOT_PUBLISHED",
            "reference_licence": "REFERENCE_LICENCE_WITHHELD",
            "frozen_anchor_context": "79.690850 per cent",
        }
    reads = (
        {"R259": _read_r259(by_label, classes), "R259B": _read_r259b(by_label, classes)}
        if is_r259
        else {
            "R258d": _read_d(by_label, classes),
            "R258a": _read_a(by_label, classes),
            "R258b": _read_b(by_label, classes),
        }
    )
    return {
        "status": "EVALUATED",
        "reads": reads,
        "arm_values": arm_values,
        "invalid_arms": invalid,
        "missing_arms": missing,
        "null_arms": null_arms,
        "void_pairs": (
            reads["R259"]["void_pairs"] + reads["R259B"]["void_pairs"]
            if is_r259
            else reads["R258d"]["void_pairs"]
        ),
        "grade_publishes": False,
        "percentage_from_round": "NOT_PUBLISHED",
        "reference_licence": "REFERENCE_LICENCE_WITHHELD",
        "frozen_anchor_context": "79.690850 per cent",
        "anchor_context_only": True,
        "session_label": "R259" if is_r259 else "R258",
        "gate_corrections": gate_corrections,
    }


def terminal_report(phases, evaluation, log, all_labels):
    by_label = {item["label"]: item for item in phases}
    is_r259 = any(label.startswith("R259-") for label in all_labels)
    for label in all_labels:
        item = by_label.get(label)
        if item is None:
            log(
                f"R258-TERMINAL-ARM phase={label} rc=NOT_RUN median_ms=NOT_RUN status=NOT_RUN"
            )
            continue
        values = evaluation.get("arm_values", {}).get(label, {})
        identity = (item.get("identity") or {}).get("status", "NOT_EVALUABLE")
        correction = evaluation.get("gate_corrections", {}).get(label)
        status = item.get("status", "NOT_RUN") + (
            f" correction={correction['correction']}" if correction else ""
        )
        wall_window = item.get("r258_analysis_window", "NON_COLD_STEADY")
        log(
            f"R258-GATE-WINDOWS phase={label} wall_window={wall_window} closure_window=STEADY_NON_COLD counter_window=STEADY_NON_COLD"
        )
        log(
            f"R258-TERMINAL-ARM phase={label} rc={item.get('rc', 'NOT_RUN')} median_ms={values.get('median_ms', 'NOT_RUN')} spread_ms={values.get('spread_ms', 'NOT_RUN')} status={status} identity={identity} wheel_md5={item.get('control_wheel_md5', 'NOT_RUN')} repo_head={item.get('control_head', 'NOT_RUN')} mechanism={json.dumps(item.get('r255_mechanism', {}), sort_keys=True)}"
        )
        if item.get("r255_repetitions") is not None:
            log(
                f"R258-TERMINAL-REPETITIONS phase={label} records={json.dumps(item.get('r255_repetitions', []), sort_keys=True)}"
            )
            cold_records = [
                record
                for record in item.get("r255_repetitions", [])
                if record.get("cold")
            ]
            if cold_records:
                log(
                    f"R258-COLD-CLOSURE phase={label} records={json.dumps(cold_records, sort_keys=True)}"
                )
                if is_r259:
                    for record in cold_records:
                        log(
                            f"R259-COLD-CLOSURE phase={label} rep={record.get('rep')} closure_residual_ms={record.get('closure_residual_ms')}"
                        )
        if item.get("whole_process_dcache_stats"):
            log(
                f"R258-WHOLE-PROCESS phase={label} line={item['whole_process_dcache_stats']}"
            )
    if is_r259:
        for label in all_labels:
            if not (label.startswith(("R259-", "R259B-"))):
                continue
            values = evaluation.get("arm_values", {}).get(label, {})
            drift = _drift(values.get("walls_ms") or [])
            if label.startswith(("R259-MAX", "R259-BASE")):
                kind = "ON" if label.startswith("R259-MAX") else "OFF"
                log(
                    f"R259-ON-OFF-MEDIAN phase={label} label={kind} median_ms={values.get('median_ms')}"
                )
            log(
                f"R259-ARM-SLOPE phase={label} slope_ms_per_rep={drift.get('slope_ms_per_rep')} se={drift.get('se')}"
            )
    read_names = ("R259", "R259B") if is_r259 else ("R258d", "R258a", "R258b")
    for name in read_names:
        log(
            f"R258-READ {name} {json.dumps(evaluation.get('reads', {}).get(name, {}), sort_keys=True)}"
        )
    if is_r259:
        read = evaluation.get("reads", {}).get("R259", {})
        log(
            f"R259-PAIR-DIFFERENCES {json.dumps(read.get('pair_differences', []), sort_keys=True)}"
        )
        log(f"R259-MEDIAN-PAIR-DIFFERENCE ms={read.get('median_pair_difference_ms')}")
        log(f"R259-PAIR-DIFFERENCE-RANGE ms={read.get('range_ms')}")
        log(f"R259-SIGN-COUNT {json.dumps(read.get('sign_count', {}), sort_keys=True)}")
        log(f"R259-PUBLICATION {read.get('publication')}")
    log(
        f"{'R259' if is_r259 else 'R258'}-PUBLICATION REFERENCE_LICENCE_WITHHELD FROZEN_ANCHOR_CONTEXT=79.690850 per cent"
    )

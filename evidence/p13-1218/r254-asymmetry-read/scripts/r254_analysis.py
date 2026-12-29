#!/usr/bin/env python3
"""R254 zero-card analysis of tracked R253 repetition records."""

import json
import math
import statistics
from pathlib import Path

BANK = Path(__file__).resolve().parents[1]
R253 = BANK.parent / "r253-drift-structure" / "attempt1"
OUT = BANK

TIMING_FIELDS = (
    "wall_ms",
    "prompt_build_ms",
    "first_decode_enqueue_ms",
    "first_token_sync_ms",
)
COUNTER_FIELDS = (
    "active_after_bytes",
    "active_before_bytes",
    "allocator_cache_after_bytes",
    "allocator_cache_snapshot_ms",
    "cache_peak",
    "cap",
    "card_total_bytes",
    "effective_cap",
    "evictions",
    "hits",
    "inserts",
    "non_cache_active_bytes",
    "packed_model_file_bytes",
    "peak_after_bytes",
    "residency_headroom_bytes",
    "residency_headroom_target",
    "resident_bytes",
    "resident_entries",
    "scratch_bytes_peak",
    "scratch_pool_bytes",
    "scratch_uses",
)
FIELDS = TIMING_FIELDS + COUNTER_FIELDS + ("closure_residual_ms",)


def load_records(label):
    path = R253 / label / "phi4-mini-unprofiled.json"
    payload = json.loads(path.read_text())
    records = payload.get("reps") or []
    if not records:
        raise RuntimeError(f"NO_REPETITIONS:{label}")
    result = []
    for record in records:
        if record.get("cold"):
            continue
        phase = record.get("phase_ms") or {}
        item = {key: record.get(key) for key in COUNTER_FIELDS}
        item.update({key: phase.get(key) for key in TIMING_FIELDS[1:]})
        item["wall_ms"] = record.get("wall_ms")
        item["rep"] = record.get("rep")
        item["process"] = label
        if all(isinstance(item.get(key), (int, float)) for key in TIMING_FIELDS[1:]):
            item["closure_residual_ms"] = item["wall_ms"] - sum(
                item[key] for key in TIMING_FIELDS[1:]
            )
        else:
            item["closure_residual_ms"] = None
        result.append(item)
    return result


def ranks(values):
    order = sorted(range(len(values)), key=lambda index: values[index])
    result = [0.0] * len(values)
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and values[order[end]] == values[order[start]]:
            end += 1
        rank = (start + 1 + end) / 2.0
        for index in order[start:end]:
            result[index] = rank
        start = end
    return result


def pearson(xs, ys):
    if len(xs) < 2:
        return None
    x_mean = statistics.mean(xs)
    y_mean = statistics.mean(ys)
    denominator = math.sqrt(
        sum((x - x_mean) ** 2 for x in xs) * sum((y - y_mean) ** 2 for y in ys)
    )
    if denominator == 0:
        return None
    return sum((x - x_mean) * (y - y_mean) for x, y in zip(xs, ys)) / denominator


def stats(xs, ys):
    n = len(xs)
    if n < 3:
        return {"n": n, "slope": None, "se": None, "t": None, "rank_correlation": None}
    x_mean = statistics.mean(xs)
    y_mean = statistics.mean(ys)
    denominator = sum((x - x_mean) ** 2 for x in xs)
    if denominator == 0:
        return {
            "n": n,
            "slope": None,
            "se": None,
            "t": None,
            "rank_correlation": pearson(ranks(xs), ranks(ys)),
        }
    slope = sum((x - x_mean) * (y - y_mean) for x, y in zip(xs, ys)) / denominator
    residual = sum((y - (y_mean + slope * (x - x_mean))) ** 2 for x, y in zip(xs, ys))
    se = math.sqrt(residual / (n - 2) / denominator) if n > 2 else None
    t_value = slope / se if se else None
    return {
        "n": n,
        "slope": slope,
        "se": se,
        "t": t_value,
        "rank_correlation": pearson(ranks(xs), ranks(ys)),
    }


def field_value(record, field):
    value = record.get(field)
    return (
        value
        if isinstance(value, (int, float)) and not isinstance(value, bool)
        else None
    )


def arm_stats(records, field):
    pairs = [(record.get("rep"), field_value(record, field)) for record in records]
    pairs = [(x, y) for x, y in pairs if isinstance(x, (int, float)) and y is not None]
    return stats([x for x, _ in pairs], [y for _, y in pairs])


def position_stats(records, field):
    by_position = {}
    for record in records:
        value = field_value(record, field)
        if isinstance(record.get("rep"), (int, float)) and value is not None:
            by_position.setdefault(record["rep"], []).append(value)
    xs = sorted(by_position)
    ys = [statistics.mean(by_position[x]) for x in xs]
    result = stats(xs, ys)
    result["position_means"] = {str(x): y for x, y in zip(xs, ys)}
    return result


def main():
    labels = ["L1A", "L1B"] + [f"L2-{index}" for index in range(1, 9)]
    records = {label: load_records(label) for label in labels}
    expected = {"L1A": 27, "L1B": 27}
    expected.update({f"L2-{index}": 9 for index in range(1, 9)})
    counts = {label: len(records[label]) for label in labels}
    if counts != expected:
        raise RuntimeError(
            f"STEADY_COUNT_MISMATCH:{json.dumps(counts, sort_keys=True)}"
        )
    table = []
    for label in ("L1A", "L1B"):
        for field in FIELDS:
            row = {"field": field, "arm": label, **arm_stats(records[label], field)}
            row["closure_abs_max_ms"] = (
                max(
                    (
                        abs(field_value(record, "closure_residual_ms"))
                        for record in records[label]
                        if field_value(record, "closure_residual_ms") is not None
                    ),
                    default=None,
                )
                if field == "closure_residual_ms"
                else None
            )
            table.append(row)
    leg1_records = [record for label in ("L1A", "L1B") for record in records[label]]
    for field in FIELDS:
        table.append(
            {"field": field, "arm": "LEG1-POOLED", **arm_stats(leg1_records, field)}
        )
    leg2_records = [record for label in labels[2:] for record in records[label]]
    for field in FIELDS:
        table.append(
            {"field": field, "arm": "L2-POOLED", **arm_stats(leg2_records, field)}
        )
        table.append(
            {
                "field": field,
                "arm": "L2-POSITION-MEANS",
                **position_stats(leg2_records, field),
            }
        )
    closure = {}
    for label in labels:
        values = [
            field_value(record, "closure_residual_ms") for record in records[label]
        ]
        values = [value for value in values if value is not None]
        closure[label] = {
            "n": len(values),
            "max_abs_ms": max((abs(value) for value in values), default=None),
            "mean_ms": statistics.mean(values) if values else None,
        }
    prompt_fraction = {}
    for label in labels:
        ratios = [
            field_value(record, "prompt_build_ms") / field_value(record, "wall_ms")
            for record in records[label]
            if field_value(record, "wall_ms")
        ]
        prompt_fraction[label] = {
            "median": statistics.median(ratios),
            "min": min(ratios),
            "max": max(ratios),
        }
    result = {
        "step": 1,
        "status": "COMPLETE",
        "source": "evidence/p13-1218/r253-drift-structure/attempt1",
        "steady_counts": counts,
        "fields": list(FIELDS),
        "table": table,
        "closure_by_arm": closure,
        "prompt_build_fraction_of_wall": prompt_fraction,
        "per_repetition": records,
    }
    (OUT / "step1.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(
        json.dumps(
            {
                "status": result["status"],
                "rows": len(table),
                "steady_counts": counts,
                "closure": closure,
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()

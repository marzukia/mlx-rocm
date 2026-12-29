import json
import statistics
import sys
from pathlib import Path

from r152_analyze import analyze_arm, class_for, md5, read_env


def within_arm_contamination(arm):
    reps = arm.get("per_rep", [])
    if len(reps) < 2:
        return []
    split = len(reps) // 2
    left_reps, right_reps = reps[:split], reps[split:]

    def rows_by_key(rep):
        return {
            (row["kernel_name"], row["grid_shape"]): row for row in rep["kernel_rows"]
        }

    left_rows = [rows_by_key(rep) for rep in left_reps]
    right_rows = [rows_by_key(rep) for rep in right_reps]
    keys = sorted({key for rows in left_rows + right_rows for key in rows})
    output = []
    for key in keys:
        left_values = [rows[key]["gpu_ms"] for rows in left_rows if key in rows]
        right_values = [rows[key]["gpu_ms"] for rows in right_rows if key in rows]
        left_ms = statistics.median(left_values) if left_values else None
        right_ms = statistics.median(right_values) if right_values else None
        ratio = right_ms / left_ms if left_ms else None
        movement = abs(ratio - 1.0) if ratio is not None else None
        name, grid = key
        cls = class_for(name)
        output.append(
            {
                "kernel_name": name,
                "grid_shape": grid,
                "class": cls,
                "untouched_class": cls == "other",
                "control_ms_per_pass": left_ms,
                "candidate_ms_per_pass": right_ms,
                "duration_ratio": ratio,
                "movement_ratio": movement,
                "contaminated": movement is not None and movement > 0.03,
            }
        )
    return output


def main():
    if len(sys.argv) != 3:
        raise SystemExit("usage: r152_analyze.py PROFILED_ROOT ANCHOR_FORM_RESULT")
    root = Path(sys.argv[1]).resolve()
    anchor_path = Path(sys.argv[2]).resolve()
    arm = analyze_arm(root, "profiled-a")
    errors = [f"profiled-a:{error}" for error in arm["errors"]]
    anchor = json.loads(anchor_path.read_text())
    if anchor.get("status") != "PASS":
        errors.append("ANCHOR_FORM_CROSSCHECK_FAIL")
    for row in arm.get("class_rollup", []):
        launches = row.get("launches_per_pass") or 0
        row["ms_per_launch"] = (
            row["kernel_ms_per_pass"] / launches if launches else None
        )
        row["launch_rate_per_s"] = (
            1000.0 / row["ms_per_launch"] if row["ms_per_launch"] else None
        )
    contamination_rows = within_arm_contamination(arm)
    contaminated = any(
        row["contaminated"] and row["untouched_class"] for row in contamination_rows
    )
    classes = {row["class"]: row for row in arm.get("class_rollup", [])}
    attention_ms = classes.get("attention", {}).get("kernel_ms_per_pass")
    total_ms = classes.get("total", {}).get("kernel_ms_per_pass")
    attention_share = (
        attention_ms / total_ms if attention_ms is not None and total_ms else None
    )
    phi4_classes = {"matrix": 62.094784, "attention": 9.444851, "other": 15.0526345}
    phi4_share = phi4_classes["attention"] / sum(phi4_classes.values())
    reads = {
        "evaluation_arm": "profiled-a",
        "attention_share": attention_share,
        "phi4_reference_attention_share": phi4_share,
        "read_a": {
            "threshold_absolute_difference": 0.03,
            "met": attention_share is not None
            and abs(attention_share - phi4_share) <= 0.03,
            "difference": (
                abs(attention_share - phi4_share)
                if attention_share is not None
                else None
            ),
            "interpretation": "reference_uniformly_efficient_our_tax_shape_independent",
        },
        "read_b": {
            "threshold": 0.18,
            "met": attention_share is not None and attention_share >= 0.18,
            "interpretation": "llama32_reference_weak_on_shape_phi4_strongest_case",
        },
        "read_c": {
            "coverage_gate": arm.get("coverage_gate", {}).get("status"),
            "anchor_form_status": anchor.get("status"),
            "instrument_finding": bool(errors),
            "replacement": "sampled in-model timer build",
        },
    }
    provenance = read_env(root / "provenance.env")
    for key, path in {
        "command_txt_md5": root / "command.txt",
        "profiled_a_raw_json_md5": root / "raw" / "reference-profiled-a.json",
    }.items():
        if path.exists():
            provenance[key] = md5(path)
    result = {
        "status": "PARTITION" if not errors else "INSTRUMENT_FINDING",
        "partition_published": not errors,
        "errors": errors,
        "arms": {"profiled-a": arm},
        "anchor_form": anchor,
        "contamination": {
            "method": "WITHIN_ARM_STEADY_REP_SPLIT",
            "label": (
                "CONTAMINATED_FOR_CLASS_PRICING"
                if contaminated
                else "CLEAN_FOR_CLASS_PRICING"
            ),
            "threshold_movement_ratio": 0.03,
            "rows": contamination_rows,
            "untouched_rows": [
                row for row in contamination_rows if row["untouched_class"]
            ],
        },
        "pre_registered_reads": reads,
        "provenance": provenance,
        "frozen_anchor": {
            "expected_tok_s": 8448.6,
            "repoint": False,
            "denominator_changed": False,
        },
        "scope": {
            "build": False,
            "product_change": "NONE",
            "vllm": "UNTOUCHED",
            "pr": "NONE",
            "merge": "NONE",
        },
    }
    (root / "analysis.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n"
    )
    results_dir = root / "results"
    results_dir.mkdir(exist_ok=True)
    (results_dir / "profiled-a.json").write_text(
        json.dumps(arm, indent=2, sort_keys=True) + "\n"
    )
    lines = ["# R152 llama32 reference partition terminal", ""]
    lines.append(
        f"STATUS: {result['status']}; PARTITION_PUBLISHED={str(result['partition_published']).lower()}; BUILD=false; PRODUCT_CHANGE=NONE."
    )
    lines.append("PROVENANCE " + json.dumps(provenance, sort_keys=True))
    lines.append("ANCHOR_FORM " + json.dumps(anchor, sort_keys=True))
    lines.append(
        "FROZEN_ANCHOR expected_tok_s=8448.6 repoint=false denominator_changed=false"
    )
    for row in arm.get("class_rollup", []):
        lines.append(
            f"CLASS arm=profiled-a class={row['class']} kernel_ms_per_pass={row['kernel_ms_per_pass']} launches_per_pass={row['launches_per_pass']} ms_per_launch={row.get('ms_per_launch')} launch_rate_per_s={row.get('launch_rate_per_s')} wall_ms_per_pass={row['wall_ms_per_pass']}"
        )
    lines.append(
        f"COVERAGE arm=profiled-a ratio={arm.get('coverage_ratio')} per_rep_min={min(arm.get('per_rep_coverage', [None]))} per_rep_max={max(arm.get('per_rep_coverage', [None]))} band=0.85-1.0 status={arm.get('coverage_gate', {}).get('status')}"
    )
    contamination_result = result["contamination"]
    lines.append(
        f"CONTAMINATION method={contamination_result['method']} label={contamination_result['label']} threshold_movement_ratio=0.03"
    )
    for row in contamination_result["rows"]:
        if row.get("contaminated") and row.get("untouched_class"):
            lines.append(
                f"UNTOUCHED kernel={row['kernel_name']} class={row['class']} grid={row['grid_shape']} control_ms_per_pass={row['control_ms_per_pass']} candidate_ms_per_pass={row['candidate_ms_per_pass']} duration_ratio={row['duration_ratio']} movement_ratio={row['movement_ratio']} contaminated=true"
            )
    lines.append(
        f"UNTOUCHED_KERNEL_ROWS={len(contamination_result['untouched_rows'])} CONTAMINATED_ROWS={sum(bool(row['contaminated']) for row in contamination_result['rows'])}"
    )
    lines.append("PRE_REGISTERED_READS " + json.dumps(reads, sort_keys=True))
    lines.append(
        "SCOPE build=false product_change=NONE vllm=UNTOUCHED pr=NONE merge=NONE."
    )
    (root / "terminal.md").write_text("\n".join(lines) + "\n")
    for line in lines:
        if line and not line.startswith("#"):
            print(line, flush=True)
    return 0 if result["partition_published"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
import json
import sys
from pathlib import Path

EXPECTED_HEAD = "3bb833cbf45aa097a0c6d6849f821dfe6e28f4d2"
EXPECTED_WHEEL = "30e465268d539206082cfb8a48d07702"
SPECS = [
    ("phi4-mini", "B1", 1),
    ("llama31-8b", "B", 1),
    ("gemma-4-e4b", "B", 1),
    ("nemotron-e4b", "B", 1),
    ("llama32-3b", "B", 1),
    ("mistral-7b", "B", 1),
    ("qwen35-4b", "B", 1),
    ("phi4-mini", "A", 0),
    ("phi4-mini", "B2", 1),
]
MODEL_BY_FACE = {
    "phi4-mini": "Phi-4-mini",
    "llama31-8b": "Llama-3.1-8B-Instruct",
    "gemma-4-e4b": "Gemma 4 E4B it",
    "nemotron-e4b": "NVIDIA Nemotron 3.5 Bolt E4B",
    "llama32-3b": "Llama-3.2-3B-Instruct",
    "mistral-7b": "Mistral-7B-Instruct-v0.3",
    "qwen35-4b": "Qwen3.5-4B",
}
EXPECTED_PROMPT_TOKENS = {
    "phi4-mini": 978,
    "llama31-8b": 1022,
    "gemma-4-e4b": 982,
    "nemotron-e4b": 982,
    "llama32-3b": 1022,
    "mistral-7b": 1079,
    "qwen35-4b": 1005,
}


def main():
    out = Path(sys.argv[1])
    repo = Path(sys.argv[2])
    run_rc = int(sys.argv[3])
    elapsed = int(sys.argv[4])
    pins = json.loads(
        (repo / "harness/pins/llama-anchors-9070xt-1209.json").read_text()
    )
    anchors = {row["model"]: row["prefill_tok_s"] for row in pins["rows"]}
    rows = []
    errors = []
    for face, label, gen in SPECS:
        path = out / face / label / f"{face}-unprofiled.json"
        try:
            data = json.loads(path.read_text())
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{face}/{label}: {exc}")
            continue
        if data.get("repo_head") != EXPECTED_HEAD:
            errors.append(f"{face}/{label}: repo_head")
        if data.get("wheel_so_md5") != EXPECTED_WHEEL:
            errors.append(f"{face}/{label}: wheel_so_md5")
        if data.get("prompt_tokens") != EXPECTED_PROMPT_TOKENS[face]:
            errors.append(f"{face}/{label}: prompt_tokens")
        if not data.get("prompt_sha256"):
            errors.append(f"{face}/{label}: prompt_sha256")
        if data.get("job_form") != f"identity_run_gen_tokens_{gen}":
            errors.append(f"{face}/{label}: job_form")
        if not data.get("valid") or not data.get("complete"):
            errors.append(f"{face}/{label}: valid_or_complete")
        if data.get("steady", {}).get("n") != 10:
            errors.append(f"{face}/{label}: steady_n")
        if data.get("output_gate", {}).get("count") != 8:
            errors.append(f"{face}/{label}: output_gate")
        median = data.get("steady", {}).get("median_ms")
        if median is None:
            errors.append(f"{face}/{label}: median_missing")
            continue
        wall80 = None
        gate = "NOT_APPLICABLE"
        if face in MODEL_BY_FACE:
            rate = anchors[MODEL_BY_FACE[face]]
            wall80 = data["prompt_tokens"] / (0.8 * rate) * 1000
            gate = "PASS" if median <= wall80 else "FAIL"
        rows.append(
            {
                "face": face,
                "label": label,
                "gen": gen,
                "median": median,
                "wall80": wall80,
                "gate": gate,
                "data": data,
            }
        )
        shortfall = max(0.0, median - wall80) if wall80 is not None else 0.0
        print(
            f"R431_ARM face={face} arm={label} gen_tokens={gen} median_ms={median:.9f} steady_n={data['steady']['n']} prompt_tokens={data['prompt_tokens']} prompt_sha256={data['prompt_sha256']} wheel_md5={data['wheel_so_md5']} gate80={gate} shortfall_ms={shortfall:.9f}"
        )
    phi4 = {(row["label"]): row for row in rows if row["face"] == "phi4-mini"}
    if all(label in phi4 for label in ("A", "B1", "B2")):
        a = phi4["A"]["median"]
        b1 = phi4["B1"]["median"]
        b2 = phi4["B2"]["median"]
        print(
            f"R431_REGION face=phi4-mini window_A_ms={a:.9f} window_B_ms={b1:.9f} window_A_minus_B_ms={a - b1:.9f} window_B_minus_A_ms={b1 - a:.9f} control_repeat_B1_minus_B2_ms={b1 - b2:.9f}"
        )
        if phi4["A"]["gate"] == "PASS" and phi4["B1"]["gate"] == "FAIL":
            print(
                f"R431_REGION_TRANSITION face=phi4-mini shortfall_ms={phi4['B1']['median'] - phi4['B1']['wall80']:.9f}"
            )
    graded = [row for row in rows if row["gen"] == 1 and row["label"] in {"B1", "B"}]
    all_graded_pass = len(graded) == 7 and all(row["gate"] == "PASS" for row in graded)
    status = "PASS" if run_rc == 0 and not errors and all_graded_pass else "FAIL"
    print(
        "R431_COUNT pairs=1 arms=9 processes=9 repetitions_per_arm=11 cold_excluded=1 steady_reps=10 unpaired_arms=7 total_repetitions=99"
    )
    print(
        f"R431_STATUS={status} completed_arms={len(rows)} expected_arms=9 processes=9 errors={len(errors)} elapsed_s={elapsed} source_head={EXPECTED_HEAD} wheel_md5={EXPECTED_WHEEL}"
    )
    for error in errors:
        print(f"R431_ERROR {error}")
    return 0 if status == "PASS" and run_rc == 0 else 1


if __name__ == "__main__":
    sys.exit(main())

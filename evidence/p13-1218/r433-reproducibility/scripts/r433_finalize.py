#!/usr/bin/env python3
import json
import sys
from pathlib import Path

EXPECTED_HEAD = "3bb833cbf45aa097a0c6d6849f821dfe6e28f4d2"
EXPECTED_WHEEL = "30e465268d539206082cfb8a48d07702"
FACES = [
    "phi4-mini",
    "llama31-8b",
    "gemma-4-e4b",
    "nemotron-e4b",
    "llama32-3b",
    "mistral-7b",
    "qwen35-4b",
]
EXPECTED_PROMPT_TOKENS = {
    "phi4-mini": 978,
    "llama31-8b": 1022,
    "gemma-4-e4b": 982,
    "nemotron-e4b": 982,
    "llama32-3b": 1022,
    "mistral-7b": 1079,
    "qwen35-4b": 1005,
}
MODEL_BY_FACE = {
    "phi4-mini": "Phi-4-mini",
    "llama31-8b": "Llama-3.1-8B-Instruct",
    "gemma-4-e4b": "Gemma 4 E4B it",
    "nemotron-e4b": "NVIDIA Nemotron 3.5 Bolt E4B",
    "llama32-3b": "Llama-3.2-3B-Instruct",
    "mistral-7b": "Mistral-7B-Instruct-v0.3",
    "qwen35-4b": "Qwen3.5-4B",
}


def load(path):
    return json.loads(path.read_text())


def main():
    out = Path(sys.argv[1])
    repo = Path(sys.argv[2])
    run_rc = int(sys.argv[3])
    elapsed = int(sys.argv[4])
    reference = (
        Path(sys.argv[5])
        if len(sys.argv) > 5
        else Path("/var/tmp/r431-output-attempt3")
    )
    pins = load(repo / "harness/pins/llama-anchors-9070xt-1209.json")
    anchors = {row["model"]: row["prefill_tok_s"] for row in pins["rows"]}
    errors = []
    current_rows = {}
    for face in FACES:
        path = out / face / "B" / f"{face}-unprofiled.json"
        reference_path = (
            reference
            / face
            / ("B1" if face == "phi4-mini" else "B")
            / f"{face}-unprofiled.json"
        )
        try:
            data = load(path)
            ref = load(reference_path)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{face}: {exc}")
            continue
        for label, item in (("current", data), ("reference", ref)):
            if item.get("repo_head") != EXPECTED_HEAD:
                errors.append(f"{face}/{label}:repo_head")
            if item.get("wheel_so_md5") != EXPECTED_WHEEL:
                errors.append(f"{face}/{label}:wheel_so_md5")
            if item.get("prompt_tokens") != EXPECTED_PROMPT_TOKENS[face]:
                errors.append(f"{face}/{label}:prompt_tokens")
            if not item.get("prompt_sha256"):
                errors.append(f"{face}/{label}:prompt_sha256")
            if item.get("job_form") != "identity_run_gen_tokens_1":
                errors.append(f"{face}/{label}:job_form")
            if not item.get("valid") or not item.get("complete"):
                errors.append(f"{face}/{label}:valid_or_complete")
            if item.get("steady", {}).get("n") != 10:
                errors.append(f"{face}/{label}:steady_n")
            if item.get("output_gate", {}).get("count") != 8:
                errors.append(f"{face}/{label}:output_gate")
        median = data.get("steady", {}).get("median_ms")
        ref_median = ref.get("steady", {}).get("median_ms")
        if median is None or ref_median is None:
            errors.append(f"{face}:median_missing")
            continue
        wall80 = data["prompt_tokens"] / (0.8 * anchors[MODEL_BY_FACE[face]]) * 1000
        gate = "PASS" if median <= wall80 else "FAIL"
        delta = median - ref_median
        current_rows[face] = {
            "median": median,
            "reference": ref_median,
            "delta": delta,
            "gate": gate,
            "wall80": wall80,
            "data": data,
        }
        print(
            f"R433_ARM face={face} median_ms={median:.9f} reference_median_ms={ref_median:.9f} delta_ms={delta:.9f} prompt_tokens={data['prompt_tokens']} prompt_sha256={data['prompt_sha256']} wheel_md5={data['wheel_so_md5']} gate80={gate} session_state=SECOND_FULL_GRADED_BOARD"
        )
    reproducibility = "UNRESOLVED"
    if "phi4-mini" in current_rows:
        phi = current_rows["phi4-mini"]
        within = abs(phi["delta"]) <= 4.50
        reproducibility = "PASS" if within else "UNRESOLVED"
        print(
            f"R433_REPRODUCIBILITY face=phi4-mini status={reproducibility} delta_ms={phi['delta']:.9f} ruler_ms=4.500000000 reference_ms={phi['reference']:.9f} current_ms={phi['median']:.9f}"
        )
        if not within:
            print(
                f"R433_UNRESOLVED face=phi4-mini reference_ms={phi['reference']:.9f} current_ms={phi['median']:.9f} delta_ms={phi['delta']:.9f}"
            )
    if (
        run_rc == 0
        and not errors
        and len(current_rows) == 7
        and reproducibility == "PASS"
    ):
        status = (
            "FAIL_REPRODUCIBLE"
            if current_rows["phi4-mini"]["gate"] == "FAIL"
            else "PASS_REPRODUCIBLE"
        )
    else:
        status = "UNRESOLVED"
    print(
        "R433_COUNT pairs=0 arms=7 processes=7 repetitions_per_arm=11 cold_excluded=1 steady_reps=10 unpaired_arms=7 total_repetitions=77 cross_session_reference_pairs=7 reference=R431_attempt2_clean"
    )
    print(
        f"R433_STATUS={status} completed_arms={len(current_rows)} expected_arms=7 processes=7 errors={len(errors)} reproducibility={reproducibility} elapsed_s={elapsed} source_head={EXPECTED_HEAD} wheel_md5={EXPECTED_WHEEL}"
    )
    for error in errors:
        print(f"R433_ERROR {error}")
    return (
        0 if status in {"FAIL_REPRODUCIBLE", "PASS_REPRODUCIBLE"} and run_rc == 0 else 1
    )


if __name__ == "__main__":
    sys.exit(main())

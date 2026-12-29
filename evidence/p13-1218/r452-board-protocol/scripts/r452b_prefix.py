import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
pin_root = Path(sys.argv[2])
out = Path(sys.argv[3])
result = {"status": "ZERO_CARD_COMPLETE", "faces": {}}
for face in ("phi4-mini", "mistral-7b"):
    pin = json.loads((pin_root / f"{face}.idfull.json").read_text())["tokens"]
    sequences = []
    output_sequences = []
    for path in sorted((root / face).rglob("*-unprofiled.json")):
        data = json.loads(path.read_text())
        if data["instrument_provenance"]["env_knobs"]["MLX_ROCM_F32_LOGITS"] != "0":
            continue
        for rep in data["reps"]:
            sequences.append(
                (
                    path.relative_to(root).as_posix(),
                    rep["rep"],
                    rep["generated_token_ids"],
                )
            )
        output_sequences.append(
            (
                path.relative_to(root).as_posix(),
                data["output_gate"]["generated_token_ids"],
            )
        )
    token_matches = 0
    positions = 0
    full_matches = 0
    first_mismatch = None
    for path, rep, sequence in sequences:
        n = min(len(sequence), len(pin))
        positions += n
        token_matches += sum(a == b for a, b in zip(sequence[:n], pin[:n]))
        full_matches += sequence == pin[: len(sequence)]
        if first_mismatch is None:
            for index, (actual, expected) in enumerate(zip(sequence, pin)):
                if actual != expected:
                    first_mismatch = {
                        "path": path,
                        "rep": rep,
                        "index": index,
                        "actual": actual,
                        "expected": expected,
                    }
                    break
    output_matches = sum(
        sequence == pin[: len(sequence)] for _, sequence in output_sequences
    )
    result["faces"][face] = {
        "pin_source": f"harness/pins/{face}.idfull.json",
        "pin_token_count": len(pin),
        "sequences_compared": len(sequences),
        "full_prefix_match_sequences": full_matches,
        "token_positions_compared": positions,
        "matching_token_positions": token_matches,
        "output_gate_8token_sequences": len(output_sequences),
        "output_gate_8token_match_sequences": output_matches,
        "first_mismatch": first_mismatch,
    }
out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
print(json.dumps(result, sort_keys=True))

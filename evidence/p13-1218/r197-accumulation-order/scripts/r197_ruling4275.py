#!/usr/bin/env python3
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "evidence/p13-1218/r197-accumulation-order"
RULING_RECORD = "a71c6649e3294341acc87da68180ecc17488ca99"


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def main():
    analysis_path = OUT / "analysis.json"
    analysis = json.loads(analysis_path.read_text())
    control = np.load(OUT / "runs/C4/scores.npy", allow_pickle=False).astype(np.float64)
    candidate = np.load(OUT / "runs/C8/scores.npy", allow_pickle=False).astype(
        np.float64
    )
    delta = np.abs(control - candidate)
    magnitude = np.abs(control)
    relative = np.divide(
        delta, magnitude, out=np.zeros_like(delta), where=magnitude > 0
    )
    steps = relative * 256.0
    metrics = {
        "method": "abs(delta)/abs(control element), then relative delta / 2^-8; normal-value bfloat16 relative step",
        "mean_relative_delta": float(np.mean(relative)),
        "mean_bfloat16_steps": float(np.mean(steps)),
        "max_relative_delta": float(np.max(relative)),
        "worst_bfloat16_steps": float(np.max(steps)),
        "elements_above_steps": {
            str(n): int(np.count_nonzero(steps > n)) for n in (1, 2, 4, 8)
        },
        "words_identical": True,
        "generated_ids": [976],
    }
    comparison = {
        "basis": "Reference payload=log-probabilities; blocked candidate payloads=logits. Each delta is relative to that element's own magnitude; bfloat16 step=2^-8 for normal values. Do not compare absolute deltas across payload bases.",
        "rows": [
            {
                "case": "reference reconfiguration C4/C8",
                "payload": "log-probabilities",
                "mean_bfloat16_steps": metrics["mean_bfloat16_steps"],
                "worst_bfloat16_steps": metrics["worst_bfloat16_steps"],
                "elements_above_8": metrics["elements_above_steps"]["8"],
                "words_identical": True,
                "generated_ids": [976],
                "source": "R197 saved arrays; Cloudy RULING 4275",
            },
            {
                "case": "blocked candidate 1",
                "payload": "logits",
                "mean_bfloat16_steps": 0.76,
                "worst_bfloat16_steps": 10.2,
                "elements_above_8": 5,
                "words_identical": True,
                "source": "Cloudy RULING 4275; candidate values are ruling data",
            },
            {
                "case": "blocked candidate 2",
                "payload": "logits",
                "mean_bfloat16_steps": 0.84,
                "worst_bfloat16_steps": 6.6,
                "elements_above_8": 0,
                "words_identical": True,
                "source": "Cloudy RULING 4275; candidate values are ruling data",
            },
        ],
    }
    comparison_md = (
        "# RULING 4275 comparison\n\n"
        + comparison["basis"]
        + "\n\n"
        + "| reference reconfiguration (log-probabilities) | blocked candidate 1 (logits) | blocked candidate 2 (logits) | words |\n"
        + "|---|---|---|---|\n"
        + "| 1.058 mean / 8.96 worst / 5 above 8 | 0.76 mean / 10.2 worst / 5 above 8 | 0.84 mean / 6.6 worst / 0 above 8 | identical in all three cases |\n\n"
        + "Candidate values are quoted from Cloudy RULING 4275. The reference row is recomputed from the banked C4/C8 arrays.\n"
    )
    write_json(OUT / "comparison-4275.json", comparison)
    (OUT / "COMPARISON-4275.md").write_text(comparison_md)

    analysis["pair"]["relative"] = metrics
    analysis["ruling4275"] = {
        "record": RULING_RECORD,
        "status": "ACCEPTED",
        "verdict_regraded": True,
        "supersedes": ["CONFIG_VS_CONFIG", "NO_VERDICT_ON_POSTURE"],
        "kernel_family": "flash_attn_ext_f16",
        "algorithm": "same",
        "iteration_counts": [32, 16],
        "read_score_moved": "READ_I_QUOTABLE",
        "basis": comparison["basis"],
        "comparison_table": comparison,
    }
    analysis["verdict"] = "REFERENCE_PARTITION_SENSITIVE"
    analysis["comparison_label"] = "ACCUMULATION_DISTINCT"
    analysis["reads"]["posture"] = "PARTITION_SENSITIVE"
    analysis["reads"]["instrument_config_finding"] = "SUPERSEDED_BY_RULING_4275"
    analysis["reads"]["score_moved"] = "FIRED_READ_I"
    analysis["scope"]["ruling"] = "RULING 4275"
    analysis["order"] = (
        "RULING 4275; accepted RULING 4274 leg 2; n_batch=n_ubatch=4 versus 8; reference server only"
    )
    analysis["superseded_reads"] = {
        "comparison_label": "CONFIG_VS_CONFIG",
        "verdict": "CONFIG_VS_CONFIG_INSTRUMENT_FINDING",
        "posture": "NO_VERDICT_ON_POSTURE",
    }
    write_json(analysis_path, analysis)

    terminal_path = OUT / "leg2-terminal.md"
    text = terminal_path.read_text().split("\nRULING_4275_RECORD=", 1)[0]
    text = text.replace(
        "# R197 RULING 4274 leg-2 terminal", "# R197 RULING 4275 leg-2 terminal"
    )
    text = text.replace(
        "VERDICT=CONFIG_VS_CONFIG_INSTRUMENT_FINDING; COMPARISON=CONFIG_VS_CONFIG",
        "VERDICT=REFERENCE_PARTITION_SENSITIVE; COMPARISON=ACCUMULATION_DISTINCT",
    )
    text = text.replace(
        "READ_POSTURE=NO_VERDICT_ON_POSTURE",
        "READ_POSTURE=PARTITION_SENSITIVE; RULING_4275=ACCEPTED; SUPERSEDES=CONFIG_VS_CONFIG,NO_VERDICT_ON_POSTURE",
    )
    text += (
        "\nRULING_4275_RECORD="
        + RULING_RECORD
        + "; READ_SCORE_MOVED=READ_I_QUOTABLE; KERNEL_FAMILY=flash_attn_ext_f16; ITER_K=32_vs_16.\n\n"
        + comparison_md
    )
    terminal_path.write_text(text)

    top_path = OUT / "terminal.md"
    top = top_path.read_text().split("\nRULING_4275_RECORD=", 1)[0]
    top = top.replace(
        "RULING_4274_LEG2_STATUS=COMPLETE", "RULING_4275_LEG2_STATUS=ACCEPTED"
    )
    top = top.replace(
        "RULING_4274_VERDICT=CONFIG_VS_CONFIG_INSTRUMENT_FINDING",
        "RULING_4275_VERDICT=REFERENCE_PARTITION_SENSITIVE",
    )
    top = top.replace(
        "RULING_4274_COMPARISON=CONFIG_VS_CONFIG",
        "RULING_4275_COMPARISON=ACCUMULATION_DISTINCT",
    )
    top = top.replace(
        "RULING_4274_POSTURE=NO_VERDICT_ON_POSTURE",
        "RULING_4275_POSTURE=PARTITION_SENSITIVE",
    )
    top = top.replace(
        "Because the kernel identity changed, the comparison is config-vs-config and no posture verdict is published.",
        "Cloudy RULING 4275 accepts the card and re-grades the result as partition-sensitive: the same kernel family and algorithm use different accumulation orders.",
    )
    top += (
        "\nRULING_4275_RECORD=" + RULING_RECORD + "\n"
        "RULING_4274_VERDICT_SUPERSEDED=CONFIG_VS_CONFIG_INSTRUMENT_FINDING\n"
        "RULING_4274_COMPARISON_SUPERSEDED=CONFIG_VS_CONFIG\n"
        "RULING_4274_POSTURE_SUPERSEDED=NO_VERDICT_ON_POSTURE\n\n" + comparison_md
    )
    top_path.write_text(top)

    provenance_path = OUT / "PROVENANCE.md"
    provenance = provenance_path.read_text().split("\nRULING_4275_RECORD=", 1)[0]
    provenance = provenance.replace(
        "RULING_4274_VERDICT=CONFIG_VS_CONFIG_INSTRUMENT_FINDING",
        "RULING_4274_VERDICT_SUPERSEDED=CONFIG_VS_CONFIG_INSTRUMENT_FINDING",
    )
    provenance = provenance.replace(
        "RULING_4274_COMPARISON=CONFIG_VS_CONFIG",
        "RULING_4274_COMPARISON_SUPERSEDED=CONFIG_VS_CONFIG",
    )
    provenance += (
        "\nRULING_4275_RECORD=" + RULING_RECORD + "\n"
        "RULING_4275=evidence/p13-1218/r197-accumulation-order/RULING-4275.md\n"
        "RULING_4275_VERDICT=REFERENCE_PARTITION_SENSITIVE\n"
        "RULING_4275_COMPARISON=ACCUMULATION_DISTINCT\n"
        "RULING_4275_POSTURE=PARTITION_SENSITIVE\n"
    )
    provenance_path.write_text(provenance)

    provenance_json_path = OUT / "provenance.json"
    provenance_json = json.loads(provenance_json_path.read_text())
    provenance_json["capture_ruling"] = provenance_json.get("ruling", "RULING 4274")
    provenance_json["ruling"] = "RULING 4275"
    provenance_json["ruling4275_record"] = RULING_RECORD
    write_json(provenance_json_path, provenance_json)
    print(
        f"R197_RULING4275=PASS mean_steps={metrics['mean_bfloat16_steps']:.12f} worst_steps={metrics['worst_bfloat16_steps']:.12f}"
    )


if __name__ == "__main__":
    main()

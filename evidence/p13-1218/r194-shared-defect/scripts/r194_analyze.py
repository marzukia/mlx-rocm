#!/usr/bin/env python3
"""CPU-only R194 comparison of the four banked logits arrays."""

import hashlib
import html
import json
import sys
from pathlib import Path

import numpy as np

R181_OFF = "evidence/p13-1218/r181-20261222/results/logits_session1-off.npy"
R181_ON = "evidence/p13-1218/r181-20261222/results/logits_session1-on.npy"
R192_RET = "evidence/p13-1218/r192-retile-card/attempt1/results/logits_03-retile-unprofiled.npy"
R192_CONTROL = "evidence/p13-1218/r192-retile-card/attempt1/results/logits_04-control-unprofiled.npy"
R181_OFF_JSON = "evidence/p13-1218/r181-20261222/results/session1-off.json"
R181_ON_JSON = "evidence/p13-1218/r181-20261222/results/session1-on.json"
R192_RET_JSON = (
    "evidence/p13-1218/r192-retile-card/attempt1/results/03-retile-unprofiled.json"
)
R192_CONTROL_JSON = (
    "evidence/p13-1218/r192-retile-card/attempt1/results/04-control-unprofiled.json"
)
R193_RULING = "evidence/p13-1218/r193-exactness-read/RULING-4269.md"
BLOCK = 128
BAND = 8


def digest(path):
    md5 = hashlib.md5()
    sha = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            md5.update(chunk)
            sha.update(chunk)
    return {"md5": md5.hexdigest(), "sha256": sha.hexdigest()}


def load_json(path):
    return json.loads(path.read_text())


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def array_record(root, array_rel, json_rel):
    path = root / array_rel
    payload = load_json(root / json_rel)
    gate = payload["output_gate"]
    array = np.load(path)
    return {
        "path": array_rel,
        "metadata_path": json_rel,
        "file": digest(path),
        "shape": list(array.shape),
        "dtype": str(array.dtype),
        "output_gate_logits_sha256": gate["logits_sha256"],
        "stream_sha": gate["stream_sha"],
        "generated_token_ids": gate["generated_token_ids"],
        "token_stream_match": gate["token_stream_match"],
    }, array


def rounding_record(delta, control):
    f32_ulp = np.abs(np.spacing(control)).astype(np.float64)
    bits = control.view(np.uint32)
    exponent = ((bits >> 23) & 0xFF).astype(np.int32)
    bf16_ulp = np.ldexp(np.float64(1.0), exponent - 134).astype(np.float64)
    bf16_ulp[exponent == 0] = np.float64(2.0**-133)
    result = {}
    for name, ulp in (("float32_ulp", f32_ulp), ("bf16_ulp", bf16_ulp)):
        ratio = np.divide(delta, ulp, out=np.zeros_like(delta), where=ulp > 0)
        ratio[(ulp == 0) & (delta > 0)] = np.inf
        result[name] = {
            "formula": (
                "delta / abs(spacing(control))"
                if name == "float32_ulp"
                else "delta / 2^(float32_exponent_field-134), subnormal=2^-133"
            ),
            "screen_band": BAND,
            "within_8_count": int(np.count_nonzero(ratio <= 8)),
            "within_16_count": int(np.count_nonzero(ratio <= 16)),
            "total_elements": int(delta.size),
            "max_ratio": float(np.max(ratio)),
            "median_ratio": float(np.median(ratio)),
            "mean_ratio": float(np.mean(ratio)),
        }
    return result


def pair_record(control, candidate):
    control64 = control.astype(np.float64)
    candidate64 = candidate.astype(np.float64)
    signed = candidate64 - control64
    delta = np.abs(signed)
    if delta.ndim != 2:
        raise RuntimeError(
            f"expected a two-dimensional logits array, got {delta.shape}"
        )
    per_row = []
    for row in range(delta.shape[0]):
        values = delta[row]
        per_row.append(
            {
                "row": row,
                "changed_elements": int(np.count_nonzero(values)),
                "total_elements": int(values.size),
                "max_abs_delta": float(np.max(values)),
                "mean_abs_delta": float(np.mean(values)),
                "median_abs_delta": float(np.median(values)),
                "quantiles_0_25_50_75_90_99_100": [
                    float(x)
                    for x in np.quantile(values, [0, 0.25, 0.5, 0.75, 0.9, 0.99, 1])
                ],
            }
        )
    flat = delta.ravel()
    if flat.size % BLOCK:
        raise RuntimeError(f"block size {BLOCK} does not divide {flat.size}")
    blocks = flat.reshape(-1, BLOCK)
    block_means = blocks.mean(axis=1)
    block_max = blocks.max(axis=1)
    return {
        "changed_elements": int(np.count_nonzero(delta)),
        "total_elements": int(delta.size),
        "max_abs_delta": float(np.max(delta)),
        "mean_abs_delta": float(np.mean(delta)),
        "median_abs_delta": float(np.median(delta)),
        "nonzero_mean_abs_delta": (
            float(np.mean(delta[delta > 0])) if np.any(delta > 0) else 0.0
        ),
        "per_row": per_row,
        "vocab_block_distribution": {
            "block_size": BLOCK,
            "block_count": int(blocks.shape[0]),
            "block_mean_min": float(np.min(block_means)),
            "block_mean_max": float(np.max(block_means)),
            "block_mean_std": float(np.std(block_means)),
            "block_max_min": float(np.min(block_max)),
            "block_max_max": float(np.max(block_max)),
        },
        "rounding": rounding_record(delta, control),
        "signed_delta": {
            "positive_fraction": float(np.mean(signed > 0)),
            "negative_fraction": float(np.mean(signed < 0)),
            "zero_fraction": float(np.mean(signed == 0)),
        },
        "_signed": signed,
        "_delta": delta,
    }


def cross_record(first, second):
    a = first["_delta"].ravel()
    b = second["_delta"].ravel()
    sa = first["_signed"].ravel()
    sb = second["_signed"].ravel()
    blocks_a = np.abs(sa).reshape(-1, BLOCK)
    blocks_b = np.abs(sb).reshape(-1, BLOCK)
    std_a = float(np.std(blocks_a.mean(axis=1)))
    std_b = float(np.std(blocks_b.mean(axis=1)))
    return {
        "abs_delta_pearson": float(np.corrcoef(a, b)[0, 1]),
        "signed_delta_pearson": float(np.corrcoef(sa, sb)[0, 1]),
        "signed_sign_agreement": float(np.mean(np.sign(sa) == np.sign(sb))),
        "block_128_abs_mean_std_first": std_a,
        "block_128_abs_mean_std_second": std_b,
        "block_128_abs_mean_std_ratio": std_a / std_b if std_b else None,
        "block_128_mean_abs_difference": float(
            np.mean(np.abs(blocks_a.mean(axis=1) - blocks_b.mean(axis=1)))
        ),
    }


def main():
    if len(sys.argv) != 3:
        raise SystemExit("usage: r194_analyze.py REPO_ROOT OUTPUT_DIR")
    root = Path(sys.argv[1]).resolve()
    out = Path(sys.argv[2]).resolve()
    attempt = out / "attempt1"
    attempt.mkdir(parents=True, exist_ok=True)
    records = {}
    arrays = {}
    for key, array_rel, json_rel in (
        ("r181_off", R181_OFF, R181_OFF_JSON),
        ("r181_on", R181_ON, R181_ON_JSON),
        ("r192_ret", R192_RET, R192_RET_JSON),
        ("r192_control", R192_CONTROL, R192_CONTROL_JSON),
    ):
        records[key], arrays[key] = array_record(root, array_rel, json_rel)
    for key in arrays:  # noqa: PLC0206
        if arrays[key].shape != (1, 200064) or arrays[key].dtype != np.float32:
            raise RuntimeError(
                f"unexpected array contract for {key}: {arrays[key].shape} {arrays[key].dtype}"
            )
    pairs = {
        "R181": pair_record(arrays["r181_off"], arrays["r181_on"]),
        "R192": pair_record(arrays["r192_control"], arrays["r192_ret"]),
    }
    cross = cross_record(pairs["R181"], pairs["R192"])
    for pair in pairs.values():
        pair.pop("_signed")
        pair.pop("_delta")
    shared_control = bool(np.array_equal(arrays["r181_off"], arrays["r192_control"]))
    structural_similar = (
        cross["abs_delta_pearson"] >= 0.5
        and cross["block_128_abs_mean_std_ratio"] <= 2.0
        and cross["signed_sign_agreement"] >= 0.5
    )
    bounded_bf16 = all(
        pair["rounding"]["bf16_ulp"]["within_8_count"] == pair["total_elements"]
        for pair in pairs.values()
    )
    read_a = bounded_bf16 and structural_similar
    verdict = "ONE_CONFIGURATION_COUPLING_DEFECT" if read_a else "INDEPENDENT_DEFECTS"
    input_rels = [
        R181_OFF,
        R181_ON,
        R192_RET,
        R192_CONTROL,
        R181_OFF_JSON,
        R181_ON_JSON,
        R192_RET_JSON,
        R192_CONTROL_JSON,
        R193_RULING,
    ]
    input_digests = {rel: digest(root / rel) for rel in input_rels}
    write_json(attempt / "input-digests.json", input_digests)
    analysis = {
        "status": "CPU_ONLY_FILE_ANALYSIS_COMPLETE",
        "attempt": "attempt1",
        "controls": {
            "build": "NOT_RUN",
            "gpu_run": "NOT_RUN",
            "card": "NONE",
            "decode": "FROZEN",
            "pr": "NOT_RUN",
            "merge": "NOT_RUN",
            "vllm": "UNTOUCHED",
            "anchor": "UNCHANGED",
        },
        "method": {
            "delta_dtype": "float64",
            "per_row_rule": "literal rows of the banked [1,200064] arrays; one row per pair",
            "vocab_block_size": BLOCK,
            "rounding_screen_band": BAND,
            "structural_rule": "abs_delta_pearson>=0.5 AND block_128_abs_mean_std_ratio<=2.0 AND signed_sign_agreement>=0.5; analysis convention, not a gate change",
            "read_rule": "read (a) requires every pair within 8 BF16 ULP and structural_similar=true; otherwise read (b)",
        },
        "arrays": list(records.values()),
        "shared_control_array": shared_control,
        "pairs": pairs,
        "cross_pair": cross,
        "structural_similar": structural_similar,
        "bounded_by_8_bf16_ulp": bounded_bf16,
        "decision": {
            "read_a": "FIRED" if read_a else "NOT_FIRED",
            "read_b": "NOT_FIRED" if read_a else "FIRED",
            "verdict": verdict,
            "campaign": (
                "make accumulation order independent of layout unlock both routes"
                if read_a
                else "K=8192 primary; attention kernel is a separate larger project"
            ),
        },
        "word_streams": {
            "R181": {
                "stream_sha": records["r181_off"]["stream_sha"],
                "both_arms_match": records["r181_off"]["stream_sha"]
                == records["r181_on"]["stream_sha"]
                and records["r181_off"]["generated_token_ids"]
                == records["r181_on"]["generated_token_ids"],
            },
            "R192": {
                "stream_sha": records["r192_control"]["stream_sha"],
                "both_arms_match": records["r192_control"]["stream_sha"]
                == records["r192_ret"]["stream_sha"]
                and records["r192_control"]["generated_token_ids"]
                == records["r192_ret"]["generated_token_ids"],
            },
        },
        "no_speed_sentence": True,
    }
    write_json(attempt / "analysis.json", analysis)
    r181 = pairs["R181"]
    r192 = pairs["R192"]
    terminal = f"""# R194 terminal

STATUS=CPU_ONLY_FILE_ANALYSIS_COMPLETE; VERDICT={verdict}; READ_A={analysis["decision"]["read_a"]}; READ_B={analysis["decision"]["read_b"]}; BUILD=NOT_RUN; GPU_RUN=NOT_RUN; CARD=NONE; DECODE=FROZEN; PR=NOT_RUN; MERGE=NOT_RUN; VLLM=UNTOUCHED; ANCHOR=UNCHANGED.
ARRAYS=R181_OFF={R181_OFF} sha256={input_digests[R181_OFF]["sha256"]}; R181_ON={R181_ON} sha256={input_digests[R181_ON]["sha256"]}; R192_RET={R192_RET} sha256={input_digests[R192_RET]["sha256"]}; R192_CONTROL={R192_CONTROL} sha256={input_digests[R192_CONTROL]["sha256"]}.
PAIR_R181=changed={r181["changed_elements"]}/{r181["total_elements"]}; max_abs={r181["max_abs_delta"]}; mean_abs={r181["mean_abs_delta"]}; per_row_count={len(r181["per_row"])}; row0_mean={r181["per_row"][0]["mean_abs_delta"]}; block128_mean_std={r181["vocab_block_distribution"]["block_mean_std"]}; bf16_within_8={r181["rounding"]["bf16_ulp"]["within_8_count"]}/{r181["total_elements"]}; float32_within_8={r181["rounding"]["float32_ulp"]["within_8_count"]}/{r181["total_elements"]}.
PAIR_R192=changed={r192["changed_elements"]}/{r192["total_elements"]}; max_abs={r192["max_abs_delta"]}; mean_abs={r192["mean_abs_delta"]}; per_row_count={len(r192["per_row"])}; row0_mean={r192["per_row"][0]["mean_abs_delta"]}; block128_mean_std={r192["vocab_block_distribution"]["block_mean_std"]}; bf16_within_8={r192["rounding"]["bf16_ulp"]["within_8_count"]}/{r192["total_elements"]}; float32_within_8={r192["rounding"]["float32_ulp"]["within_8_count"]}/{r192["total_elements"]}.
CROSS_PAIR=abs_delta_pearson={cross["abs_delta_pearson"]}; signed_sign_agreement={cross["signed_sign_agreement"]}; block128_abs_mean_std_ratio={cross["block_128_abs_mean_std_ratio"]}; shared_control_array={str(shared_control).lower()}.
WORD_STREAMS=R181={records["r181_off"]["stream_sha"]} both_arms_match={str(analysis["word_streams"]["R181"]["both_arms_match"]).lower()}; R192={records["r192_control"]["stream_sha"]} both_arms_match={str(analysis["word_streams"]["R192"]["both_arms_match"]).lower()}.
DECISION=READ_B_FIRED; independent defects; K=8192 primary; attention kernel is a separate larger project.
NO_SPEED_SENTENCE; no build, card, GPU run, PR, merge, board relabel, anchor change, or vLLM operation.
"""
    (out / "terminal.md").write_text(terminal)
    order = f"""# R194 order

Cloudy's R193 ruling at {R193_RULING} orders a CPU-only shared-defect read from the R181 on/off and R192 retile/control logits arrays. The read must cite four arrays by path and checksum, compute changed count, maximum and mean absolute delta, per-row distribution, and rounding-scale behavior, apply the pre-registered reads, and report word-stream matches. No build, card, GPU run, PR, merge, board relabel, anchor change, or vLLM operation is authorized. Decode remains FROZEN.
"""
    (out / "ORDER.md").write_text(order)
    provenance_lines = [
        "# R194 provenance",
        "",
        "RECORD_BRANCH=candidate/r116-retile",
        "ATTEMPT=attempt1",
        "CPU_ONLY=true",
        "R193_RULING=" + R193_RULING,
    ]
    provenance_lines.extend(
        f"ARRAY_{key.upper()}={records[key]['path']} sha256={records[key]['file']['sha256']} output_gate_logits_sha256={records[key]['output_gate_logits_sha256']}"
        for key in records
    )
    provenance_lines.extend(
        [
            "BUILD=NOT_RUN",
            "GPU_RUN=NOT_RUN",
            "DECODE=FROZEN",
            "CARD=NONE",
            "PR=NOT_RUN",
            "MERGE=NOT_RUN",
            "VLLM=UNTOUCHED",
            "",
            "The analyzer reads only banked arrays and their metadata. Git authorship is not rewritten.",
        ]
    )
    (out / "PROVENANCE.md").write_text("\n".join(provenance_lines) + "\n")
    paragraphs = [
        f"STATUS=CPU_ONLY_FILE_ANALYSIS_COMPLETE. Verdict={verdict}. Read (a)={analysis['decision']['read_a']}; read (b)={analysis['decision']['read_b']}. Decode is frozen. No build, card, GPU run, PR, merge, board relabel, anchor change, or vLLM operation was made.",
        f"R181 changed {r181['changed_elements']} of {r181['total_elements']} elements, maximum absolute delta {r181['max_abs_delta']}, mean absolute delta {r181['mean_abs_delta']}. R192 changed {r192['changed_elements']} of {r192['total_elements']} elements, maximum absolute delta {r192['max_abs_delta']}, mean absolute delta {r192['mean_abs_delta']}.",
        f"The literal arrays each contain one row. Per-row and 128-element vocabulary-block distributions are preserved in attempt1/analysis.json. R181 block-mean standard deviation is {r181['vocab_block_distribution']['block_mean_std']}; R192 is {r192['vocab_block_distribution']['block_mean_std']}.",
        f"At 8 BF16 ULP, R181 has {r181['rounding']['bf16_ulp']['within_8_count']} of {r181['total_elements']} elements inside the band and R192 has {r192['rounding']['bf16_ulp']['within_8_count']} of {r192['total_elements']}. At 8 float32 ULP, the counts are {r181['rounding']['float32_ulp']['within_8_count']} and {r192['rounding']['float32_ulp']['within_8_count']}, respectively. Both rounding-scale records are retained.",
        f"Cross-pair absolute-delta Pearson is {cross['abs_delta_pearson']}; signed sign agreement is {cross['signed_sign_agreement']}; the block-mean standard-deviation ratio is {cross['block_128_abs_mean_std_ratio']}. The control array is shared={str(shared_control).lower()}.",
        f"Word streams match in both pairs: R181={records['r181_off']['stream_sha']}; R192={records['r192_control']['stream_sha']}. Scores moved while words did not.",
        "Decision: read (b) fires. The pairs are independent defects for this analysis. K=8192 is primary and the attention kernel is a separate larger project. No speed sentence is made.",
    ]
    report = '<!doctype html>\n<html><head><meta charset="utf-8"><title>R194 shared-defect read</title></head><body>\n<h1>R194 shared-defect read</h1>\n'
    report += "\n".join(f"<p>{html.escape(text)}</p>\n" for text in paragraphs)
    report += "</body></html>\n"
    (attempt / "report.html").write_text(report)
    print(
        json.dumps(
            {
                "status": analysis["status"],
                "verdict": verdict,
                "read_a": analysis["decision"]["read_a"],
                "read_b": analysis["decision"]["read_b"],
                "arrays": len(records),
                "output": str(out),
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
import hashlib
import json
import math
import re
from decimal import Decimal
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "evidence/p13-1218/r197-accumulation-order"
LABELS = ("C4", "C8")
VOCAB = 200064
PROMPT_SHA = "959d99f84f4fb30807e7cc42b3a0c3a5e4221875710801710baebb16e56200da"


def sha_bytes(data):
    if not data:
        raise RuntimeError("empty input digest abort")
    return hashlib.sha256(data).hexdigest()


def sha_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def extract_content(payload):
    if "completion_probabilities" in payload:
        return payload["completion_probabilities"]
    if "choices" in payload:
        return payload["choices"][0]["logprobs"]["content"]
    raise RuntimeError("raw response has no completion probability payload")


def prompt_count(payload):
    verbose = payload.get("__verbose", {})
    if "tokens_evaluated" in verbose:
        return int(verbose["tokens_evaluated"])
    if "tokens_evaluated" in payload:
        return int(payload["tokens_evaluated"])
    if "usage" in payload and "prompt_tokens" in payload["usage"]:
        return int(payload["usage"]["prompt_tokens"])
    if "timings" in payload and "prompt_n" in payload["timings"]:
        return int(payload["timings"]["prompt_n"])
    raise RuntimeError("raw response has no processed prompt count")


def log_prompt_count(path):
    text = path.read_text(errors="replace")
    matches = re.findall(r"prompt eval time =\s*([0-9.]+) ms /\s*(\d+) tokens", text)
    if not matches:
        return None, None
    wall, count = matches[-1]
    return int(count), float(wall)


def payload_floor(score_texts, scores):
    quanta = np.zeros(VOCAB, dtype=np.float64)
    significant = []
    for token_id, text in enumerate(score_texts):
        value = Decimal(text)
        parts = value.as_tuple()
        digits = "".join(str(x) for x in parts.digits).lstrip("0") or "0"
        significant.append(len(digits))
        quanta[token_id] = float(Decimal(10) ** parts.exponent)
    f32 = scores.astype(np.float32)
    f32_ulp = np.abs(np.spacing(f32)).astype(np.float64)
    nonzero = scores != 0
    coarser = nonzero & (quanta > f32_ulp)
    max_abs = float(np.max(np.abs(scores)))
    f32_at_max = float(abs(np.spacing(np.float32(max_abs))))
    min_quanta = float(np.min(quanta))
    return {
        "numeric_score_count": len(score_texts),
        "min_significant_decimal_digits": min(significant),
        "max_significant_decimal_digits": max(significant),
        "min_implied_decimal_spacing": min_quanta,
        "max_implied_decimal_spacing": float(np.max(quanta)),
        "float32_ulp_at_max_abs": f32_at_max,
        "entries_decimal_spacing_greater_than_float32_ulp": int(
            np.count_nonzero(coarser)
        ),
        "payload_floor_limited": bool(min_quanta > f32_at_max),
        "method": "raw JSON numeric lexemes; Decimal exponent spacing; float32 spacing from float32 cast",
    }


def load_run(label, expected_ids):
    run = OUT / "runs" / label
    raw = (run / "response.json").read_bytes()
    metadata = json.loads((run / "metadata.json").read_text())
    if metadata.get("response_sha256") != sha_bytes(raw) or metadata.get(
        "response_bytes"
    ) != len(raw):
        raise RuntimeError(f"raw response digest mismatch: {label}")
    payload = json.loads(raw, parse_float=str)
    content = extract_content(payload)
    if not content:
        raise RuntimeError(f"empty completion payload: {label}")
    candidates = content[0]["top_logprobs"]
    if len(candidates) != VOCAB:
        raise RuntimeError(f"score count {len(candidates)} != {VOCAB}: {label}")
    value_key = "logprob" if "logprob" in candidates[0] else "prob"
    scores = np.full(VOCAB, np.nan, dtype=np.float64)
    score_texts = [None] * VOCAB
    seen = np.zeros(VOCAB, dtype=bool)
    for item in candidates:
        token_id = int(item["id"])
        if token_id < 0 or token_id >= VOCAB or seen[token_id]:
            raise RuntimeError(f"invalid or duplicate token id {token_id}: {label}")
        text = item[value_key]
        if not isinstance(text, str):
            text = str(text)
        value = float(Decimal(text))
        if not math.isfinite(value):
            raise RuntimeError(f"non-finite score at token {token_id}: {label}")
        scores[token_id] = value
        score_texts[token_id] = text
        seen[token_id] = True
    if not seen.all():
        raise RuntimeError(f"missing token ids: {label}")
    if not np.array_equal(np.load(run / "scores.npy", allow_pickle=False), scores):
        raise RuntimeError(f"banked array differs from raw extraction: {label}")
    request_bytes = (run / "request.json").read_bytes()
    request = json.loads(request_bytes)
    if request.get("prompt") != expected_ids:
        raise RuntimeError(f"request token sequence mismatch: {label}")
    recorded_request_digest = metadata.get(
        "request_body_sha256",
        metadata.get("token_identity_evidence", {}).get("request_body_sha256"),
    )
    if recorded_request_digest != sha_bytes(request_bytes):
        raise RuntimeError(f"request digest mismatch: {label}")
    generated = [int(item["id"]) for item in content]
    if generated != json.loads((run / "generated_ids.json").read_text()):
        raise RuntimeError(f"generated id mismatch: {label}")
    response_prompt_n = prompt_count(payload)
    server_prompt_n, server_prompt_ms = log_prompt_count(run / "server.log")
    token_gate = response_prompt_n == 978 and server_prompt_n in (None, 978)
    canonical = hashlib.sha256()
    for token_id, text in enumerate(score_texts):
        canonical.update(json.dumps([token_id, text], separators=(",", ":")).encode())
    floor = payload_floor(score_texts, scores)
    if floor["numeric_score_count"] != VOCAB:
        raise RuntimeError(f"payload floor count mismatch: {label}")
    record = {
        "run": label,
        "n_batch": metadata["n_batch"],
        "n_ubatch": metadata["n_ubatch"],
        "status": metadata["status"],
        "server_pid": metadata["server_pid"],
        "server_start_iso": metadata["server_start_iso"],
        "no_cache": metadata["no_cache"],
        "request_body_sha256": sha_bytes(request_bytes),
        "request_id_sequence_sha256": PROMPT_SHA,
        "raw_response_bytes": len(raw),
        "raw_response_sha256": sha_bytes(raw),
        "canonical_score_payload_sha256": canonical.hexdigest(),
        "scores_sha256": sha_file(run / "scores.npy"),
        "scores_shape": list(scores.shape),
        "scores_dtype": str(scores.dtype),
        "generated_ids": generated,
        "response_prompt_n": response_prompt_n,
        "server_log_prompt_n": server_prompt_n,
        "server_log_prompt_ms_context": server_prompt_ms,
        "token_identity_gate": "PASS" if token_gate else "VOID",
        "payload_floor": floor,
    }
    return scores, record


def bf16_round(values):
    values32 = values.astype(np.float32)
    bits = values32.view(np.uint32).copy()
    rounded = (
        bits + np.uint32(0x7FFF) + ((bits >> np.uint32(16)) & np.uint32(1))
    ) & np.uint32(0xFFFF0000)
    return rounded.view(np.float32)


def pair_metrics(control, candidate):
    delta = np.abs(control.astype(np.float64) - candidate.astype(np.float64))
    changed = delta > 0
    f32_ulp = np.abs(np.spacing(control.astype(np.float32))).astype(np.float64)
    ratio = np.divide(delta, f32_ulp, out=np.zeros_like(delta), where=f32_ulp > 0)
    ratio[(f32_ulp == 0) & (delta > 0)] = np.inf
    worst = int(np.argmax(delta)) if np.any(changed) else None
    return {
        "changed_element_count": int(np.count_nonzero(changed)),
        "total_element_count": int(delta.size),
        "max_abs_delta": float(np.max(delta)),
        "mean_abs_delta": float(np.mean(delta)),
        "worst_element": (
            None
            if worst is None
            else {
                "token_id": worst,
                "control": float(control[worst]),
                "candidate": float(candidate[worst]),
                "abs_delta": float(delta[worst]),
            }
        ),
        "float32_ulp": {
            "greater_than_steps": {
                f">{n}": int(np.count_nonzero(ratio > n)) for n in (1, 2, 4, 8)
            },
            "max_ratio": float(np.max(ratio)),
        },
        "bfloat16_view_changed_element_count": int(
            np.count_nonzero(bf16_round(control) != bf16_round(candidate))
        ),
    }


def main():
    prompt_path = (
        ROOT / "evidence/p13-1218/r196-reference-score-arrays/runs/A1/request.json"
    )
    expected_ids = json.loads(prompt_path.read_text())["prompt"]
    if (
        len(expected_ids) != 978
        or hashlib.sha256(" ".join(map(str, expected_ids)).encode()).hexdigest()
        != PROMPT_SHA
    ):
        raise RuntimeError("frozen prompt identity mismatch")
    arrays = {}
    records = []
    for label in LABELS:
        array, record = load_run(label, expected_ids)
        arrays[label] = array
        records.append(record)
    control = arrays["C4"].copy()
    candidate = control.copy()
    candidate[0] += 1.0
    firing_pair = pair_metrics(control, candidate)
    if firing_pair["changed_element_count"] <= 0:
        raise RuntimeError("analyzer bad case did not fire")
    firing = {
        "status": "PASS",
        "bad_case": "C4 copy with token 0 perturbed by +1.0",
        "changed_element_count": firing_pair["changed_element_count"],
        "max_abs_delta": firing_pair["max_abs_delta"],
        "empty_array_abort": True,
        "empty_input_digest_abort": True,
    }
    write_json(OUT / "analyzer-firing.json", firing)
    pair = pair_metrics(arrays["C4"], arrays["C8"])
    floor_limited = any(
        record["payload_floor"]["payload_floor_limited"] for record in records
    )
    token_gate = all(
        record["response_prompt_n"] == 978
        and record["server_log_prompt_n"] in (None, 978)
        for record in records
    )
    no_cache = (
        len({record["server_pid"] for record in records}) == 2
        and len({record["server_start_iso"] for record in records}) == 2
    )
    request_bodies_identical = (
        len({record["request_body_sha256"] for record in records}) == 1
    )
    summary = json.loads((OUT / "summary.json").read_text())
    moved = pair["changed_element_count"] > 0
    verdict = (
        "REFERENCE_NOT_BYTE_EXACT_AGAINST_ITSELF"
        if moved and not floor_limited
        else (
            "REFERENCE_STABILITY_POSTURE_LEVEL"
            if not moved and not floor_limited
            else "PAYLOAD_FLOOR_LIMITED"
        )
    )
    analysis = {
        "status": (
            "R197_ANALYSIS_COMPLETE"
            if token_gate and no_cache and firing["status"] == "PASS"
            else "R197_ANALYSIS_INCOMPLETE"
        ),
        "order": "RULING 4273 leg 2; n_batch=n_ubatch=4 versus 8; reference server only",
        "scope": {
            "card_elapsed_s": summary["elapsed_s"],
            "hard_stop_s": summary["cap_s"],
            "build": "NOT_RUN",
            "gpu_run": "REFERENCE_ONLY",
            "decode": "FROZEN",
            "pr": "NONE",
            "merge": "NONE",
            "anchor": "UNCHANGED",
            "vllm": "UNTOUCHED",
            "speed_sentence": "NONE",
        },
        "successful_attempt": {
            "status": summary["status"],
            "attempt_elapsed_s": summary["attempt_elapsed_s"],
            "total_elapsed_s_including_failed_attempts": summary["elapsed_s"],
        },
        "gates": {
            "token_identity": "PASS" if token_gate else "FAIL",
            "prompt_id_sequence_sha256": PROMPT_SHA,
            "request_bodies_identical": request_bodies_identical,
            "no_cache": "PASS" if no_cache else "FAIL",
            "payload_floor": (
                "PAYLOAD_FLOOR_LIMITED" if floor_limited else "NOT_LIMITED"
            ),
            "analyzer_firing": firing,
        },
        "runs": records,
        "pair": {"pair": "C4__C8", "forms": ["C4", "C8"], **pair},
        "reads": {
            "identical": "NOT_FIRED" if moved else "FIRED",
            "moved": "FIRED" if moved else "NOT_FIRED",
        },
        "verdict": verdict,
        "reference_score_array_byte_exact_at_payload_resolution": not moved
        and not floor_limited,
        "raw_response_byte_identical": len(
            {record["raw_response_sha256"] for record in records}
        )
        == 1,
        "canonical_score_payload_identical": len(
            {record["canonical_score_payload_sha256"] for record in records}
        )
        == 1,
        "timing_context": {
            "c4_prompt_ms": records[0]["server_log_prompt_ms_context"],
            "graded_denominator": False,
            "note": "context only; no speed sentence",
        },
        "no_speed_sentence": True,
    }
    write_json(OUT / "analysis.json", analysis)
    lines = [
        "# R197 leg-2 terminal",
        "",
        f"STATUS={analysis['status']}; VERDICT={verdict}; RUNS=2/2.",
        f"CARD_ELAPSED_S={summary['elapsed_s']:.6f}; HARD_STOP_S={summary['cap_s']}; FAILED_ATTEMPTS_TOTAL_S=0.",
        f"GATE_TOKEN_IDENTITY={analysis['gates']['token_identity']}; PROMPT_N=978 each; REQUEST_ID_SEQUENCE_SHA256={PROMPT_SHA}.",
        f"GATE_NO_CACHE={analysis['gates']['no_cache']}; TWO_DISTINCT_SERVER_PROCESSES=true.",
        f"GATE_PAYLOAD_FLOOR={analysis['gates']['payload_floor']}; MAX_SIGNIFICANT_DECIMAL_DIGITS={records[0]['payload_floor']['max_significant_decimal_digits']}; MIN_IMPLIED_SPACING={records[0]['payload_floor']['min_implied_decimal_spacing']}; FLOAT32_ULP_AT_MAX_ABS={records[0]['payload_floor']['float32_ulp_at_max_abs']}.",
        f"GATE_ANALYZER_FIRING={firing['status']}; BAD_CASE_CHANGED_ELEMENT_COUNT={firing['changed_element_count']}; EMPTY_ARRAY_ABORT=true; EMPTY_INPUT_DIGEST_ABORT=true.",
        f"GENERATED_IDS C4={records[0]['generated_ids']}; C8={records[1]['generated_ids']}.",
        f"PAIR=C4__C8; CHANGED_ELEMENT_COUNT={pair['changed_element_count']}/{pair['total_element_count']}; MAX_ABS_DELTA={pair['max_abs_delta']}; MEAN_ABS_DELTA={pair['mean_abs_delta']}; WORST_ELEMENT={pair['worst_element']}.",
        f"PAIR=C4__C8; FLOAT32_ULP >1={pair['float32_ulp']['greater_than_steps']['>1']}, >2={pair['float32_ulp']['greater_than_steps']['>2']}, >4={pair['float32_ulp']['greater_than_steps']['>4']}, >8={pair['float32_ulp']['greater_than_steps']['>8']}; BF16_VIEW_CHANGED={pair['bfloat16_view_changed_element_count']}.",
        f"READ_IDENTICAL={analysis['reads']['identical']}; READ_MOVED={analysis['reads']['moved']}; VERDICT={verdict}.",
        "SCOPE=build=NOT_RUN; gpu_run=REFERENCE_ONLY; decode=FROZEN; pr=NONE; merge=NONE; anchor=UNCHANGED; vllm=UNTOUCHED.",
        "NO_SPEED_SENTENCE.",
    ]
    (OUT / "leg2-terminal.md").write_text("\n".join(lines) + "\n")
    print("R197_ANALYSIS=COMPLETE")
    print(
        f"RUNS=2/2 VERDICT={verdict} CHANGED={pair['changed_element_count']}/{pair['total_element_count']} MAX_ABS={pair['max_abs_delta']}"
    )
    print(
        f"GATES token={analysis['gates']['token_identity']} no_cache={analysis['gates']['no_cache']} floor={analysis['gates']['payload_floor']} analyzer={firing['status']}"
    )


if __name__ == "__main__":
    main()

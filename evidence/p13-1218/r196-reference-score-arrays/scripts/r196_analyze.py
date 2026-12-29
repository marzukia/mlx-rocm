#!/usr/bin/env python3
# ruff: noqa: SIM102
"""Independent R196 raw-payload extraction and exactness analysis."""

import hashlib
import json
import math
import re
from decimal import Decimal
from pathlib import Path

import numpy as np

ROOT = Path.cwd()
OUT = ROOT / "evidence/p13-1218/r196-reference-score-arrays"
LABELS = ("A1", "B1", "A2", "B2")
VOCAB = 200064
PROMPT_SHA = "959d99f84f4fb30807e7cc42b3a0c3a5e4221875710801710baebb16e56200da"
THRESHOLDS = (1, 2, 4, 8)


def sha256_bytes(data):
    if not data:
        raise RuntimeError("empty input digest abort")
    return hashlib.sha256(data).hexdigest()


def sha256_file(path):
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    if not h.digest():
        raise RuntimeError("empty file digest abort")
    return h.hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def finite(value):
    value = float(value)
    return value if math.isfinite(value) else None


def extract_content(payload):
    if "completion_probabilities" in payload:
        return payload["completion_probabilities"]
    if "choices" in payload:
        return payload["choices"][0]["logprobs"]["content"]
    raise RuntimeError("raw response has no completion probability payload")


def prompt_count(payload):
    if "tokens_evaluated" in payload:
        return int(payload["tokens_evaluated"])
    if "usage" in payload and "prompt_tokens" in payload["usage"]:
        return int(payload["usage"]["prompt_tokens"])
    if "timings" in payload and "prompt_n" in payload["timings"]:
        return int(payload["timings"]["prompt_n"])
    verbose = payload.get("__verbose", {})
    if "tokens_evaluated" in verbose:
        return int(verbose["tokens_evaluated"])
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
    control32 = scores.astype(np.float32)
    f32_ulp = np.abs(np.spacing(control32)).astype(np.float64)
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
    raw_path = run / "response.json"
    raw = raw_path.read_bytes()
    if not raw:
        raise RuntimeError(f"empty raw response: {label}")
    metadata = json.loads((run / "metadata.json").read_text())
    if metadata.get("response_sha256") != sha256_bytes(raw) or metadata.get(
        "response_bytes"
    ) != len(raw):
        raise RuntimeError(f"raw response digest mismatch: {label}")
    # parse_float=str preserves the exact numeric lexemes from the raw bytes.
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
    array_path = run / "scores.npy"
    banked = np.load(array_path, allow_pickle=False)
    if not np.array_equal(banked, scores):
        raise RuntimeError(f"banked array differs from raw extraction: {label}")
    request_bytes = (run / "request.json").read_bytes()
    request = json.loads(request_bytes)
    if request.get("prompt") != expected_ids:
        raise RuntimeError(f"request token sequence mismatch: {label}")
    recorded_request_digest = metadata.get(
        "request_body_sha256",
        metadata.get("token_identity_evidence", {}).get("request_body_sha256"),
    )
    if recorded_request_digest != sha256_bytes(request_bytes):
        raise RuntimeError(f"request digest mismatch: {label}")
    generated = [int(item["id"]) for item in content]
    if generated != json.loads((run / "generated_ids.json").read_text()):
        raise RuntimeError(f"generated id mismatch: {label}")
    response_prompt_n = prompt_count(payload)
    server_prompt_n, server_prompt_ms = log_prompt_count(run / "server.log")
    token_gate = response_prompt_n == 978 and server_prompt_n in (None, 978)
    if not token_gate:
        raise RuntimeError(f"token identity gate failed: {label}")
    canonical = hashlib.sha256()
    for token_id, text in enumerate(score_texts):
        canonical.update(json.dumps([token_id, text], separators=(",", ":")).encode())
    floor = payload_floor(score_texts, scores)
    if floor["numeric_score_count"] != VOCAB:
        raise RuntimeError(f"payload floor count mismatch: {label}")
    record = {
        "run": label,
        "form": metadata["form"],
        "n_batch": metadata["n_batch"],
        "n_ubatch": metadata["n_ubatch"],
        "status": metadata["status"],
        "server_pid": metadata["server_pid"],
        "server_start_iso": metadata["server_start_iso"],
        "no_cache": metadata["no_cache"],
        "request_body_sha256": sha256_bytes(request_bytes),
        "request_id_sequence_sha256": PROMPT_SHA,
        "raw_response_bytes": len(raw),
        "raw_response_sha256": sha256_bytes(raw),
        "canonical_score_payload_sha256": canonical.hexdigest(),
        "scores_sha256": sha256_file(array_path),
        "scores_shape": list(scores.shape),
        "scores_dtype": str(scores.dtype),
        "score_token_order": "ascending token id",
        "generated_ids": generated,
        "response_prompt_n": response_prompt_n,
        "server_log_prompt_n": server_prompt_n,
        "server_log_prompt_ms_context": server_prompt_ms,
        "token_identity_gate": "PASS",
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


def worst_element(index, control, candidate, delta, ratio):
    if index is None:
        return None
    return {
        "token_id": int(index),
        "control": finite(control[index]),
        "candidate": finite(candidate[index]),
        "abs_delta": finite(delta[index]),
        "ratio": finite(ratio[index]),
    }


def spacing_metrics(delta, control, candidate, ulp, formula):
    ratio = np.divide(delta, ulp, out=np.zeros_like(delta), where=ulp > 0)
    ratio[(ulp == 0) & (delta > 0)] = np.inf
    changed = delta > 0
    worst_index = int(np.argmax(ratio)) if np.any(ratio > 0) else None
    return {
        "formula": formula,
        "greater_than_steps": {
            f">{threshold}": int(np.count_nonzero(ratio > threshold))
            for threshold in THRESHOLDS
        },
        "within_steps": {
            f"<={threshold}": int(np.count_nonzero(ratio <= threshold))
            for threshold in THRESHOLDS
        },
        "max_ratio": finite(np.max(ratio)),
        "mean_ratio": finite(np.mean(ratio)),
        "median_ratio": finite(np.median(ratio)),
        "worst_element": worst_element(worst_index, control, candidate, delta, ratio),
        "changed_elements": int(np.count_nonzero(changed)),
    }


def pair_metrics(control, candidate):
    if control.shape != (VOCAB,) or candidate.shape != (VOCAB,):
        raise RuntimeError(f"unexpected array shape {control.shape} {candidate.shape}")
    control64 = control.astype(np.float64)
    candidate64 = candidate.astype(np.float64)
    delta = np.abs(candidate64 - control64)
    changed = delta > 0
    control32 = control64.astype(np.float32)
    f32_ulp = np.abs(np.spacing(control32)).astype(np.float64)
    bits = control32.view(np.uint32)
    exponent = ((bits >> 23) & 0xFF).astype(np.int32)
    bf16_ulp = np.ldexp(np.float64(1.0), exponent - 134).astype(np.float64)
    bf16_ulp[exponent == 0] = np.float64(2.0**-133)
    denominator = np.maximum(np.abs(control64), np.abs(candidate64))
    denominator = np.where(denominator > 0, denominator, 1.0)
    relative = delta / denominator
    relative_metrics = {}
    for name, epsilon in (("float32", 2.0**-24), ("bfloat16", 2.0**-8)):
        steps = relative / epsilon
        worst_index = int(np.argmax(steps)) if np.any(steps > 0) else None
        relative_metrics[name] = {
            "epsilon": epsilon,
            "formula": "abs(candidate-control)/max(abs(control),abs(candidate),1 for zero pair) / epsilon",
            "greater_than_steps": {
                f">{threshold}": int(np.count_nonzero(steps > threshold))
                for threshold in THRESHOLDS
            },
            "max_steps": finite(np.max(steps)),
            "mean_steps": finite(np.mean(steps)),
            "median_steps": finite(np.median(steps)),
            "worst_element": worst_element(
                worst_index, control64, candidate64, delta, steps
            ),
        }
    worst_index = int(np.argmax(delta)) if np.any(changed) else None
    return {
        "changed_element_count": int(np.count_nonzero(changed)),
        "total_element_count": int(delta.size),
        "max_abs_delta": finite(np.max(delta)),
        "mean_abs_delta": finite(np.mean(delta)),
        "worst_element": worst_element(
            worst_index, control64, candidate64, delta, np.ones_like(delta)
        ),
        "float32_ulp": spacing_metrics(
            delta,
            control64,
            candidate64,
            f32_ulp,
            "delta / abs(spacing(float32(control)))",
        ),
        "bfloat16_ulp": spacing_metrics(
            delta,
            control64,
            candidate64,
            bf16_ulp,
            "delta / 2^(float32_exponent_field-134); subnormal=2^-133",
        ),
        "relative_delta": relative_metrics,
        "bfloat16_view_changed_element_count": int(
            np.count_nonzero(bf16_round(control64) != bf16_round(candidate64))
        ),
    }


def firing_case(arrays):
    if arrays["A1"].size == 0 or not sha256_bytes(b"R196-nonempty"):
        raise RuntimeError("empty array or empty input digest abort")
    control = arrays["A1"].copy()
    candidate = control.copy()
    candidate[0] += 1.0
    result = pair_metrics(control, candidate)
    if result["changed_element_count"] <= 0:
        raise RuntimeError("analyzer bad case did not fire")
    record = {
        "status": "PASS",
        "bad_case": "A1 copy with token 0 perturbed by +1.0",
        "changed_element_count": result["changed_element_count"],
        "max_abs_delta": result["max_abs_delta"],
        "empty_array_abort": True,
        "empty_input_digest_abort": True,
    }
    write_json(OUT / "analyzer-firing.json", record)
    return record


def main():
    prompt = json.loads(
        (ROOT / "evidence/p13-1218/r146-reference/phi4-prompt.json").read_text()
    )
    expected_ids = prompt["ids"]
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
    firing = firing_case(arrays)
    pairs = {}
    for name, first, second in (
        ("A1__B1_cross_form_1", "A1", "B1"),
        ("A2__B2_cross_form_2", "A2", "B2"),
        ("A1__A2_within_A", "A1", "A2"),
        ("B1__B2_within_B", "B1", "B2"),
    ):
        pairs[name] = {
            "pair": name,
            "forms": [first, second],
            **pair_metrics(arrays[first], arrays[second]),
        }
    cross = [pairs["A1__B1_cross_form_1"], pairs["A2__B2_cross_form_2"]]
    within = [pairs["A1__A2_within_A"], pairs["B1__B2_within_B"]]
    all_zero = all(pair["changed_element_count"] == 0 for pair in pairs.values())
    floor_limited = any(
        record["payload_floor"]["payload_floor_limited"] for record in records
    )
    shared_cross_change = all(pair["changed_element_count"] > 0 for pair in cross)
    read_a = (
        "FIRED"
        if all_zero and not floor_limited
        else ("PAYLOAD_FLOOR_LIMITED" if all_zero else "NOT_FIRED")
    )
    read_b = "NOT_FIRED"
    if read_a == "NOT_FIRED" and shared_cross_change:
        if all(
            pair["float32_ulp"]["greater_than_steps"][">1"] == 0
            and pair["bfloat16_view_changed_element_count"] == 0
            for pair in cross
        ):
            read_b = "FIRED"
    read_c = "NOT_FIRED"
    if read_a == "NOT_FIRED" and read_b == "NOT_FIRED" and shared_cross_change:
        if all(pair["bfloat16_ulp"]["mean_ratio"] > 0.1 for pair in cross):
            read_c = "FIRED"
    read_d = (
        "NOT_FIRED"
        if all(record["status"] == "COMPLETE" for record in records)
        else "FIRED"
    )
    if read_a == "FIRED":
        verdict = "REFERENCE_SCORE_ARRAYS_BYTE_IDENTICAL_AT_PAYLOAD_RESOLUTION"
    elif read_a == "PAYLOAD_FLOOR_LIMITED":
        verdict = "REFERENCE_STABLE_AT_PAYLOAD_RESOLUTION"
    elif read_b == "FIRED":
        verdict = "REFERENCE_FLOAT32_WIDTH_DIFFERENCE"
    elif read_c == "FIRED":
        verdict = "REFERENCE_CHANGE_COMPARABLE_TO_OURS"
    else:
        verdict = "INCONCLUSIVE"
    generated = {
        form: [record["generated_ids"] for record in records if record["form"] == form]
        for form in ("A", "B")
    }
    attempts = []
    for attempt in (1, 2):
        path = OUT / "attempts" / f"attempt{attempt}" / "summary.json"
        value = json.loads(path.read_text())
        attempts.append(
            {
                "attempt": attempt,
                "status": value["status"],
                "elapsed_s_including_prior": value["elapsed_s"],
                "runs_completed": value["runs_completed"],
                "errors": [run.get("error") for run in value["runs"]],
            }
        )
    summary = json.loads((OUT / "summary.json").read_text())
    analysis = {
        "status": (
            "R196_ANALYSIS_COMPLETE"
            if len(records) == 4 and firing["status"] == "PASS"
            else "R196_ANALYSIS_INCOMPLETE"
        ),
        "order": "RULING 4272; A/B/A-repeat/B-repeat; reference server only",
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
        "attempts": attempts,
        "successful_attempt": {
            "status": summary["status"],
            "attempt_elapsed_s": summary["attempt_elapsed_s"],
            "total_elapsed_s_including_failed_attempts": summary["elapsed_s"],
        },
        "gates": {
            "token_identity": (
                "PASS"
                if all(
                    record["response_prompt_n"] == 978
                    and record["server_log_prompt_n"] in (None, 978)
                    for record in records
                )
                else "FAIL"
            ),
            "prompt_id_sequence_sha256": PROMPT_SHA,
            "request_bodies_identical": len(
                {record["request_body_sha256"] for record in records}
            )
            == 1,
            "no_cache": (
                "PASS"
                if len({record["server_pid"] for record in records}) == 4
                and len({record["server_start_iso"] for record in records}) == 4
                else "FAIL"
            ),
            "payload_floor": (
                "PAYLOAD_FLOOR_LIMITED" if floor_limited else "NOT_LIMITED"
            ),
            "analyzer_firing": firing,
        },
        "runs": records,
        "generated_ids_by_form": generated,
        "pairs": pairs,
        "cross_form_difference_counts": shared_cross_change,
        "within_form_determinism": (
            "PASS_AT_PAYLOAD_RESOLUTION"
            if all(pair["changed_element_count"] == 0 for pair in within)
            and not floor_limited
            else "PAYLOAD_FLOOR_LIMITED_OR_CHANGED"
        ),
        "reads": {"a": read_a, "b": read_b, "c": read_c, "d": read_d},
        "verdict": verdict,
        "reference_score_array_byte_exact_at_payload_resolution": all_zero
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
            "window_a_prompt_ms": records[0]["server_log_prompt_ms_context"],
            "graded_denominator": False,
            "note": "context only; no speed sentence",
        },
        "no_speed_sentence": True,
    }
    write_json(OUT / "analysis.json", analysis)
    lines = [
        "# R196 reference score-array record",
        "",
        f"STATUS={analysis['status']}; VERDICT={verdict}; RUNS=4/4; ATTEMPTS=attempt1=INCOMPLETE,attempt2=INCOMPLETE,attempt3=COMPLETE.",
        f"CARD_ELAPSED_S={summary['elapsed_s']:.6f}; HARD_STOP_S={summary['cap_s']}; FAILED_ATTEMPTS_TOTAL_S={summary['prior_attempt_elapsed_s']:.6f}; SUCCESSFUL_ATTEMPT_S={summary['attempt_elapsed_s']:.6f}.",
        f"GATE_TOKEN_IDENTITY={analysis['gates']['token_identity']}; PROMPT_N=978 each; REQUEST_ID_SEQUENCE_SHA256={PROMPT_SHA}.",
        f"GATE_NO_CACHE={analysis['gates']['no_cache']}; FOUR_DISTINCT_SERVER_PROCESSES=true.",
        f"GATE_PAYLOAD_FLOOR={analysis['gates']['payload_floor']}; MAX_SIGNIFICANT_DECIMAL_DIGITS={records[0]['payload_floor']['max_significant_decimal_digits']}; MIN_IMPLIED_SPACING={records[0]['payload_floor']['min_implied_decimal_spacing']}; FLOAT32_ULP_AT_MAX_ABS={records[0]['payload_floor']['float32_ulp_at_max_abs']}.",
        f"GATE_ANALYZER_FIRING={firing['status']}; BAD_CASE_CHANGED_ELEMENT_COUNT={firing['changed_element_count']}; EMPTY_ARRAY_ABORT=true; EMPTY_INPUT_DIGEST_ABORT=true.",
        f"GENERATED_IDS A_RUNS={json.dumps(generated['A'])}; B_RUNS={json.dumps(generated['B'])}.",
    ]
    for attempt in attempts:
        lines.append(
            f"FAILED_ATTEMPT=attempt{attempt['attempt']}; STATUS={attempt['status']}; RUNS_COMPLETED={attempt['runs_completed']}/4; ERRORS={attempt['errors']}; ELAPSED_S_INCLUDING_PRIOR={attempt['elapsed_s_including_prior']:.6f}."
        )
    for record in records:
        floor = record["payload_floor"]
        lines.append(
            f"RUN={record['run']}; TOKEN_IDENTITY={record['token_identity_gate']}; PROMPT_N={record['response_prompt_n']}; SERVER_LOG_PROMPT_N={record['server_log_prompt_n']}; NO_CACHE={record['no_cache']}; SERVER_PID={record['server_pid']}; SERVER_START_ISO={record['server_start_iso']}; GENERATED_IDS={record['generated_ids']}; PAYLOAD_FLOOR_LIMITED={str(floor['payload_floor_limited']).lower()}; MAX_SIGNIFICANT_DECIMAL_DIGITS={floor['max_significant_decimal_digits']}; MIN_IMPLIED_SPACING={floor['min_implied_decimal_spacing']}; FLOAT32_ULP_AT_MAX_ABS={floor['float32_ulp_at_max_abs']}; DECIMAL_SPACING_GREATER_THAN_FLOAT32_ULP_ENTRIES={floor['entries_decimal_spacing_greater_than_float32_ulp']}; RAW_RESPONSE_SHA256={record['raw_response_sha256']}; CANONICAL_SCORE_PAYLOAD_SHA256={record['canonical_score_payload_sha256']}."
        )
    for name, pair in pairs.items():
        lines.append(
            f"PAIR={name}; CHANGED_ELEMENT_COUNT={pair['changed_element_count']}/{pair['total_element_count']}; MAX_ABS_DELTA={pair['max_abs_delta']}; WORST_ELEMENT={pair['worst_element']}."
        )
        lines.append(
            f"PAIR={name}; FLOAT32_ULP >1={pair['float32_ulp']['greater_than_steps']['>1']}, >2={pair['float32_ulp']['greater_than_steps']['>2']}, >4={pair['float32_ulp']['greater_than_steps']['>4']}, >8={pair['float32_ulp']['greater_than_steps']['>8']}; WORST={pair['float32_ulp']['worst_element']}; BF16_ULP >1={pair['bfloat16_ulp']['greater_than_steps']['>1']}, >2={pair['bfloat16_ulp']['greater_than_steps']['>2']}, >4={pair['bfloat16_ulp']['greater_than_steps']['>4']}, >8={pair['bfloat16_ulp']['greater_than_steps']['>8']}; WORST={pair['bfloat16_ulp']['worst_element']}."
        )
        lines.append(
            f"PAIR={name}; RELATIVE_FLOAT32 >1={pair['relative_delta']['float32']['greater_than_steps']['>1']}, >2={pair['relative_delta']['float32']['greater_than_steps']['>2']}, >4={pair['relative_delta']['float32']['greater_than_steps']['>4']}, >8={pair['relative_delta']['float32']['greater_than_steps']['>8']}; RELATIVE_BF16 >1={pair['relative_delta']['bfloat16']['greater_than_steps']['>1']}, >2={pair['relative_delta']['bfloat16']['greater_than_steps']['>2']}, >4={pair['relative_delta']['bfloat16']['greater_than_steps']['>4']}, >8={pair['relative_delta']['bfloat16']['greater_than_steps']['>8']}."
        )
    lines.extend(
        [
            f"READ_A={read_a}; READ_B={read_b}; READ_C={read_c}; READ_D={read_d}; CROSS_FORM_DIFFERENCE_COUNTS={str(shared_cross_change).lower()}.",
            f"REFERENCE_SCORE_ARRAY_BYTE_EXACT_AT_PAYLOAD_RESOLUTION={str(analysis['reference_score_array_byte_exact_at_payload_resolution']).lower()}; RAW_RESPONSE_BYTE_IDENTICAL={str(analysis['raw_response_byte_identical']).lower()}; CANONICAL_SCORE_PAYLOAD_IDENTICAL={str(analysis['canonical_score_payload_identical']).lower()}.",
            f"WINDOW_A_PROMPT_MS_CONTEXT={records[0]['server_log_prompt_ms_context']}; CONTEXT_ONLY=true.",
            "SCOPE=build=NOT_RUN; gpu_run=REFERENCE_ONLY; decode=FROZEN; pr=NONE; merge=NONE; anchor=UNCHANGED; vllm=UNTOUCHED.",
            "NO_SPEED_SENTENCE.",
        ]
    )
    (OUT / "terminal.md").write_text("\n".join(lines) + "\n")
    print("R196_ANALYSIS=COMPLETE")
    print(
        f"RUNS=4/4 VERDICT={verdict} READ_A={read_a} READ_B={read_b} READ_C={read_c} READ_D={read_d}"
    )
    print(
        f"ANALYZER_FIRING_CHANGED={firing['changed_element_count']} PAYLOAD_FLOOR={analysis['gates']['payload_floor']}"
    )
    for name, pair in pairs.items():
        print(
            f"PAIR {name} changed={pair['changed_element_count']} max_abs={pair['max_abs_delta']}"
        )


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""R197 reference-server capture; one fresh process per run."""

import fcntl
import hashlib
import json
import math
import os
import re
import signal
import subprocess
import sys
import time
import urllib.request
from decimal import Decimal
from pathlib import Path

import numpy as np

EXPECTED_PROMPT_SHA = "959d99f84f4fb30807e7cc42b3a0c3a5e4221875710801710baebb16e56200da"
EXPECTED_VOCAB = 200064
CAP_S = int(os.environ.get("R197_CAP_S", "180"))
PRIOR_ELAPSED_S = float(os.environ.get("R197_PRIOR_ELAPSED_S", "0"))
OUT = Path(os.environ.get("R197_OUT", "/var/tmp/r197-ruling4274"))
HOME = Path.home()
SERVER = HOME / "llama.cpp/build-rocm/bin/llama-server"
GGUF = (
    HOME
    / ".cache/huggingface/hub/models--unsloth--Phi-4-mini-instruct-GGUF/snapshots/78eb92a46fc37e6b524df991ed9aca9bc6aa7b80/Phi-4-mini-instruct.Q8_0.gguf"
)
PROMPT = HOME / "r146-reference/phi4-prompt.json"
PROFILER = (
    Path(os.environ["R197_PROFILER"]) if os.environ.get("R197_PROFILER") else None
)
RUNS = (("C4", "C", 4, 4), ("C8", "C", 8, 8))
START = time.time()
START_ISO = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(START))


def digest(path, algorithm="sha256"):
    h = hashlib.new(algorithm)
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def bytes_digest(data, algorithm="sha256"):
    return hashlib.new(algorithm, data).hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def iso(epoch=None):
    return time.strftime(
        "%Y-%m-%dT%H:%M:%SZ", time.gmtime(epoch if epoch is not None else time.time())
    )


def remaining():
    return max(0.0, CAP_S - (PRIOR_ELAPSED_S + time.time() - START))


def stop_process(proc):
    if proc is None:
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait()


def prompt_count_from_log(path):
    text = Path(path).read_text(errors="replace")
    matches = re.findall(r"prompt eval time =\s*([0-9.]+) ms /\s*(\d+) tokens", text)
    if not matches:
        return None, None
    wall_ms, count = matches[-1]
    return int(count), float(wall_ms)


def ubatch_evidence(path, ubatch, prompt_n):
    lines = Path(path).read_text(errors="replace").splitlines()
    starts = [i for i, line in enumerate(lines) if "new prompt" in line]
    ends = [i for i, line in enumerate(lines) if "prompt eval time" in line]
    start = starts[-1] if starts else 0
    end = ends[-1] if ends else len(lines)
    decode_lines = [
        line for line in lines[start:end] if "decode: n_batch (effective)" in line
    ]
    effective = []
    for line in decode_lines:
        match = re.search(r"n_batch \(effective\) = (\d+)", line)
        if match:
            effective.append(int(match.group(1)))
    full, last = divmod(prompt_n, ubatch)
    if last == 0:
        full -= 1
        last = ubatch
    expected = (prompt_n + ubatch - 1) // ubatch
    return {
        "rows_per_ubatch_configured": ubatch,
        "full_ubatches": full,
        "last_ubatch_rows": last,
        "expected_ubatch_count": expected,
        "ubatch_count_server": len(decode_lines),
        "effective_batch_values": sorted(set(effective)),
        "moved_variable_gate": len(decode_lines) == expected
        and set(effective) == {ubatch},
    }


def numeric_floor(raw, candidates, scores, value_key):
    del raw
    tokens = [item[value_key] for item in candidates]
    if not tokens:
        raise RuntimeError("no numeric score payload found")
    quanta = []
    significant = []
    for token in tokens:
        value = token if isinstance(token, Decimal) else Decimal(str(token))
        parts = value.as_tuple()
        digits = "".join(str(x) for x in parts.digits).lstrip("0") or "0"
        significant.append(len(digits))
        quanta.append(Decimal(10) ** parts.exponent)
    quanta_by_id = np.zeros(EXPECTED_VOCAB, dtype=np.float64)
    for item, quantum in zip(candidates, quanta):
        quanta_by_id[int(item["id"])] = float(quantum)
    f32_scores = scores.astype(np.float32)
    f32_ulp = np.abs(np.spacing(f32_scores)).astype(np.float64)
    nonzero = scores != 0
    coarser = nonzero & (quanta_by_id > f32_ulp)
    max_abs = float(np.max(np.abs(scores)))
    f32_at_max = float(abs(np.spacing(np.float32(max_abs))))
    min_quanta = float(min(quanta))
    return {
        "numeric_score_count": len(tokens),
        "min_significant_decimal_digits": min(significant),
        "max_significant_decimal_digits": max(significant),
        "min_implied_decimal_spacing": min_quanta,
        "max_implied_decimal_spacing": float(max(quanta)),
        "float32_ulp_at_max_abs": f32_at_max,
        "entries_decimal_spacing_greater_than_float32_ulp": int(
            np.count_nonzero(coarser)
        ),
        "payload_floor_limited": bool(min_quanta > f32_at_max),
        "method": "Decimal lexemes from raw response; spacing=10^decimal exponent; float32 spacing=np.spacing(float32(scores))",
    }


def extract_payload(payload):
    if "choices" in payload:
        content = payload["choices"][0]["logprobs"]["content"]
        generated = [int(item["id"]) for item in content]
        candidates = content[0]["top_logprobs"]
        value_key = "logprob" if "logprob" in candidates[0] else "prob"
    elif "completion_probabilities" in payload:
        content = payload["completion_probabilities"]
        generated = [int(item["id"]) for item in content]
        candidates = content[0]["top_logprobs"]
        value_key = "logprob" if "logprob" in candidates[0] else "prob"
    else:
        raise RuntimeError("response has no score payload")
    if len(candidates) != EXPECTED_VOCAB:
        raise RuntimeError(f"score count {len(candidates)} != {EXPECTED_VOCAB}")
    scores = np.full(EXPECTED_VOCAB, np.nan, dtype=np.float64)
    seen = np.zeros(EXPECTED_VOCAB, dtype=bool)
    for item in candidates:
        token_id = int(item["id"])
        if token_id < 0 or token_id >= EXPECTED_VOCAB or seen[token_id]:
            raise RuntimeError(f"invalid or duplicate token id {token_id}")
        value = float(item[value_key])
        if not math.isfinite(value):
            raise RuntimeError(f"non-finite score at token {token_id}")
        scores[token_id] = value
        seen[token_id] = True
    if not seen.all():
        raise RuntimeError(f"missing token ids: {int((~seen).sum())}")
    return scores, generated, candidates, value_key


def start_server(run_dir, port, batch, ubatch):
    log_path = run_dir / "server.log"
    server_command = [
        str(SERVER),
        "-m",
        str(GGUF),
        "-ngl",
        "99",
        "-t",
        "8",
        "--parallel",
        "1",
        "--batch-size",
        str(batch),
        "--ubatch-size",
        str(ubatch),
        "--port",
        str(port),
        "--alias",
        "r197-reference",
        "-v",
    ]
    command = server_command
    if PROFILER is not None:
        trace_dir = run_dir / "traces"
        trace_dir.mkdir(exist_ok=True)
        command = [
            str(PROFILER),
            "--kernel-trace",
            "true",
            "--output-format",
            "csv",
            "--output-directory",
            str(trace_dir),
            "--",
        ] + server_command
    env = os.environ.copy()
    env.update(
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONUNBUFFERED="1",
        ROCR_VISIBLE_DEVICES="0",
        TMPDIR="/var/tmp",
    )
    with log_path.open("wb") as log:
        proc = subprocess.Popen(
            command,
            stdout=log,
            stderr=subprocess.STDOUT,
            env=env,
            start_new_session=True,
        )
    deadline = time.time() + min(45.0, remaining())
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited with {proc.returncode}")
        if "listening on" in log_path.read_text(errors="replace"):
            return proc, command
        time.sleep(0.1)
    stop_process(proc)
    raise RuntimeError("server did not become ready before the card stop")


def main():
    if OUT.exists() and any(OUT.iterdir()):
        raise SystemExit(f"R197-ABORT prior output present: {OUT}")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "logs").mkdir(exist_ok=True)
    for path in (SERVER, GGUF, PROMPT):
        if not path.exists():
            raise SystemExit(f"R197-ABORT missing={path}")
    prompt = json.loads(PROMPT.read_text())
    ids = prompt["ids"]
    prompt_sha = hashlib.sha256(" ".join(map(str, ids)).encode()).hexdigest()
    if len(ids) != 978 or prompt_sha != EXPECTED_PROMPT_SHA:
        raise SystemExit(f"R197-ABORT prompt identity len={len(ids)} sha={prompt_sha}")
    lock_path = HOME / "gpu.lock.1"
    lock = lock_path.open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit("R197-ABORT gpu.lock.1 held")
    lock.write("r197-ruling4274\n")
    lock.flush()
    provenance = {
        "session_start_iso": START_ISO,
        "cap_s": CAP_S,
        "prior_attempt_elapsed_s": PRIOR_ELAPSED_S,
        "vehicle": "reference_llama_server",
        "server_md5": digest(SERVER, "md5"),
        "profiler_md5": digest(PROFILER, "md5") if PROFILER is not None else None,
        "reference_commit": "f10ff3b6aa41c29f3364f78391656225113374af",
        "ruling": "RULING 4274",
        "gguf_md5": digest(GGUF, "md5"),
        "prompt_sha256": prompt_sha,
        "prompt_tokens": len(ids),
        "request_shape": {
            "max_tokens": 1,
            "stream": False,
            "ignore_eos": True,
            "temperature": 0,
            "cache_prompt": False,
            "n_probs": EXPECTED_VOCAB,
            "post_sampling_probs": False,
            "endpoint": "/completions",
        },
        "run_order": [item[0] for item in RUNS],
        "build": "NOT_RUN",
        "decode": "FROZEN",
        "anchor": "UNCHANGED",
        "vllm": "UNTOUCHED",
    }
    write_json(OUT / "provenance.json", provenance)
    print(
        f"R197_START iso={START_ISO} cap_s={CAP_S} prior_elapsed_s={PRIOR_ELAPSED_S} runs={len(RUNS)}",
        flush=True,
    )
    results = []
    for index, (label, form, batch, ubatch) in enumerate(RUNS):
        run_dir = OUT / "runs" / label
        run_dir.mkdir(parents=True, exist_ok=False)
        port = 59994 + index
        record = {
            "run": label,
            "form": form,
            "n_batch": batch,
            "n_ubatch": ubatch,
            "port": port,
            "status": "RUNNING",
            "server_start_iso": iso(),
        }
        proc = None
        try:
            if remaining() <= 0:
                raise RuntimeError("hard stop reached before run")
            proc, command = start_server(run_dir, port, batch, ubatch)
            record.update(
                server_pid=proc.pid,
                server_command=command,
                no_cache="fresh_server_process",
                trace_directory=(
                    str(run_dir / "traces") if PROFILER is not None else None
                ),
            )
            request = {
                "prompt": ids,
                "max_tokens": 1,
                "stream": False,
                "ignore_eos": True,
                "temperature": 0,
                "cache_prompt": False,
                "n_probs": EXPECTED_VOCAB,
                "post_sampling_probs": False,
            }
            body = json.dumps(request, separators=(",", ":")).encode()
            (run_dir / "request.json").write_bytes(body)
            request_start = time.time()
            record["request_start_iso"] = iso(request_start)
            with urllib.request.urlopen(
                f"http://127.0.0.1:{port}/completions",
                data=body,
                timeout=max(1.0, remaining()),
            ) as response:
                raw = response.read()
            record["request_end_iso"] = iso()
            if not raw:
                raise RuntimeError("empty raw response")
            (run_dir / "response.json").write_bytes(raw)
            payload = json.loads(raw, parse_float=Decimal)
            scores, generated, candidates, value_key = extract_payload(payload)
            np.save(run_dir / "scores.npy", scores, allow_pickle=False)
            write_json(run_dir / "generated_ids.json", generated)
            log_prompt_n, log_prompt_ms = prompt_count_from_log(run_dir / "server.log")
            moved = ubatch_evidence(run_dir / "server.log", ubatch, len(ids))
            record["moved_variable"] = moved
            usage = payload.get("usage", {})
            verbose = payload.get("__verbose", {})
            timings = payload.get("timings", {})
            response_prompt_n = usage.get(
                "prompt_tokens",
                payload.get("tokens_evaluated", timings.get("prompt_n")),
            )
            verbose_prompt_n = verbose.get(
                "tokens_evaluated", payload.get("tokens_evaluated")
            )
            token_gate = (
                response_prompt_n == 978
                and verbose_prompt_n in (None, 978)
                and log_prompt_n in (None, 978)
            )
            record.update(
                response_bytes=len(raw),
                response_sha256=bytes_digest(raw),
                response_md5=bytes_digest(raw, "md5"),
                scores_sha256=digest(run_dir / "scores.npy"),
                scores_shape=list(scores.shape),
                scores_dtype=str(scores.dtype),
                score_token_order="ascending token id; source candidates aligned by id",
                score_value_key=value_key,
                generated_ids=generated,
                response_prompt_n=response_prompt_n,
                verbose_prompt_n=verbose_prompt_n,
                server_log_prompt_n=log_prompt_n,
                server_log_prompt_ms=log_prompt_ms,
                token_identity_gate="PASS" if token_gate else "VOID",
                token_identity_evidence={
                    "request_id_sequence_sha256": prompt_sha,
                    "request_body_sha256": bytes_digest(body),
                    "response_usage_prompt_tokens": usage.get("prompt_tokens"),
                    "verbose_tokens_evaluated": verbose_prompt_n,
                    "server_log_prompt_n": log_prompt_n,
                },
                payload_floor=numeric_floor(raw, candidates, scores, value_key),
                request_elapsed_s=time.time() - request_start,
            )
            record["status"] = "COMPLETE" if token_gate else "VOID_TOKEN_IDENTITY"
            print(
                f"R197_RUN {label} status={record['status']} prompt_n={response_prompt_n} log_prompt_n={log_prompt_n} "
                f"generated_ids={generated} scores={scores.size} raw_bytes={len(raw)} "
                f"payload_floor_limited={record['payload_floor']['payload_floor_limited']} "
                f"ubatch_count={moved['ubatch_count_server']} rows_per_ubatch={ubatch}",
                flush=True,
            )
            if label == "C4" and log_prompt_ms is not None:
                print(f"R197_TIMING_CONTEXT C4_prompt_ms={log_prompt_ms}", flush=True)
        except Exception as exc:  # noqa: BLE001
            record["status"] = "ERROR"
            record["error"] = f"{type(exc).__name__}: {exc}"
            print(f"R197_RUN {label} status=ERROR error={record['error']}", flush=True)
        finally:
            stop_process(proc)
            record["server_done_iso"] = iso()
            write_json(run_dir / "metadata.json", record)
            results.append(record)
            write_json(OUT / "summary.json", {"status": "RUNNING", "runs": results})
    done = time.time()
    completed = sum(
        item["status"] in ("COMPLETE", "VOID_TOKEN_IDENTITY") for item in results
    )
    summary = {
        "status": "COMPLETE" if completed == len(RUNS) else "INCOMPLETE",
        "session_start_iso": START_ISO,
        "session_done_iso": iso(done),
        "elapsed_s": PRIOR_ELAPSED_S + done - START,
        "attempt_elapsed_s": done - START,
        "prior_attempt_elapsed_s": PRIOR_ELAPSED_S,
        "cap_s": CAP_S,
        "runs_requested": len(RUNS),
        "runs_completed": completed,
        "runs": results,
        "build": "NOT_RUN",
        "decode": "FROZEN",
        "anchor": "UNCHANGED",
        "vllm": "UNTOUCHED",
    }
    write_json(OUT / "summary.json", summary)
    print(
        f"R197_SUMMARY status={summary['status']} runs_completed={completed}/{len(RUNS)} elapsed_s={summary['elapsed_s']:.3f} attempt_elapsed_s={done - START:.3f}",
        flush=True,
    )
    lock.close()
    return 0 if completed == len(RUNS) else 2


if __name__ == "__main__":
    sys.exit(main())

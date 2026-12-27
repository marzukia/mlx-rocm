#!/usr/bin/env python3
"""Run one R279 reference-server yardstick phase."""

import hashlib
import json
import os
import statistics
import sys
import time
import urllib.request
from pathlib import Path


def md5_file(path):
    digest = hashlib.md5()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    if len(sys.argv) != 5:
        raise SystemExit("usage: r279_yardstick.py MODEL_SRC SERVER_URL PHASE OUT_DIR")
    model_src, server_url, phase, out_arg = sys.argv[1:]
    out = Path(out_arg)
    out.mkdir(parents=True, exist_ok=True)
    try:
        repo = Path(os.environ["R279_REPO"]).resolve()
        os.chdir(repo)
        sys.path.insert(0, str(repo / "harness"))
        import run as R
        from transformers import AutoTokenizer

        text = (repo / "harness/battery/identity_prompt.txt").read_text()
        tokenizer = AutoTokenizer.from_pretrained(model_src)
        ids = R.encode(tokenizer, text, chat=True)
        if len(ids) != 978:
            raise RuntimeError(f"reference prompt length is {len(ids)}, expected 978")
        prompt_sha = hashlib.sha256((" ".join(map(str, ids))).encode()).hexdigest()
        server_md5 = md5_file(os.environ["R279_SERVER"])
        gguf_md5 = md5_file(os.environ["R279_GGUF"])
        if server_md5 != "3c1f5c632b780f3ec521526ed8a96f6b":
            raise RuntimeError(f"reference server md5 mismatch: {server_md5}")
        if gguf_md5 != "638ab78d9a60d636c768b0f0dbf9dcf7":
            raise RuntimeError(f"reference GGUF md5 mismatch: {gguf_md5}")
        warmups = int(os.environ.get("R279_YARDSTICK_WARMUPS", "2"))
        repetitions = int(os.environ.get("R279_YARDSTICK_REPS", "10"))
        walls = []
        records = []
        for index in range(-warmups, repetitions):
            body = json.dumps(
                {
                    "prompt": ids,
                    "max_tokens": 1,
                    "stream": False,
                    "ignore_eos": True,
                    "temperature": 0,
                    "cache_prompt": False,
                }
            ).encode()
            started = time.perf_counter()
            with urllib.request.urlopen(
                server_url + "/completions", data=body, timeout=120
            ) as response:
                payload = json.loads(response.read())
            http_wall_ms = (time.perf_counter() - started) * 1000
            timings = payload.get("timings", {})
            if int(timings.get("prompt_n", -1)) != 978:
                raise RuntimeError(f"reference prompt_n is {timings.get('prompt_n')}")
            if timings.get("prompt_ms") is None:
                raise RuntimeError("reference prompt_ms is missing")
            wall_ms = float(timings["prompt_ms"])
            record = {
                "phase": phase,
                "rep": index,
                "warmup": index < 0,
                "prompt_n": int(timings["prompt_n"]),
                "prompt_sha256": prompt_sha,
                "prompt_ms": wall_ms,
                "wall_unit": "ms",
                "predicted_ms": timings.get("predicted_ms"),
                "cache_n": timings.get("cache_n"),
                "tokens_predicted": timings.get("tokens_predicted"),
                "http_wall_ms": http_wall_ms,
            }
            records.append(record)
            print(
                "R279-YARDSTICK-REP " + json.dumps(record, sort_keys=True), flush=True
            )
            if index >= 0:
                walls.append(wall_ms)
        result = {
            "phase": phase,
            "status": "COMPLETE",
            "server": os.environ["R279_SERVER"],
            "server_md5": server_md5,
            "gguf": os.environ["R279_GGUF"],
            "gguf_md5": gguf_md5,
            "model_src": model_src,
            "prompt_tokens": len(ids),
            "prompt_sha256": prompt_sha,
            "warmups": warmups,
            "repetitions": repetitions,
            "records": records,
            "walls_ms": walls,
            "median_ms": statistics.median(walls) if walls else None,
            "spread_ms": max(walls) - min(walls) if walls else None,
        }
        (out / "result.json").write_text(
            json.dumps(result, indent=2, sort_keys=True) + "\n"
        )
        print(
            "R279-YARDSTICK-DONE "
            + json.dumps(
                {
                    "phase": phase,
                    "median_ms": result["median_ms"],
                    "spread_ms": result["spread_ms"],
                    "count": len(walls),
                },
                sort_keys=True,
            ),
            flush=True,
        )
        return 0
    except Exception as exc:  # noqa: BLE001
        error = {
            "phase": phase,
            "status": "ERROR",
            "error": f"{type(exc).__name__}: {str(exc)[:500]}",
        }
        (out / "result.json").write_text(
            json.dumps(error, indent=2, sort_keys=True) + "\n"
        )
        print("R279-YARDSTICK-ERROR " + error["error"], flush=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())

"""R453c round-2 GATE 0: the estimator bias (mistral, ~2 min, one face).

decode_wall_ms is a full re-run minus a prefill timed in a separate
one-token run (r452_decode_probe.py:427-436,:446). This probe measures the
warm/cold residual directly in the same process as the timing round: per
rep it prints the subtracted estimator and a decode-only timing of the same
steps side by side, with the difference. Pre-registered branches:
  diff < 5 ms/rep   -> the graded ruler stands, the 7B FAIL is settled
  diff >= 25 ms/rep -> every absolute decode percentage re-stated with the
                       measured bias; the operator names the ruler
  between           -> report both, rule nothing
"""
import hashlib
import json
import os
import subprocess
import sys
import time

import mlx.core as mx

repo = os.environ.get("R70_REPO", ".")
os.chdir(repo)
sys.path.insert(0, os.path.join(repo, "harness"))
import run as R  # noqa: E402
from mlx_lm.generate import greedy_sampler, make_prompt_cache  # noqa: E402

N_REPS = int(os.environ.get("G0_REPS", "6"))
GEN = int(os.environ.get("G0_GEN", "300"))
EXPECTED_SO_MD5 = os.environ.get("R70_EXPECTED_SO_MD5", "")
PREFILL_STEP_SIZE = 2048  # generate_step default


def so_path():
    return os.path.join(os.path.dirname(mx.__file__), "lib", "libmlx.so")


def md5_file(path):
    import hashlib as _h

    d = _h.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            d.update(chunk)
    return d.hexdigest()


def main():
    face, model_src, out_dir = sys.argv[1], sys.argv[2], sys.argv[3]
    wheel_md5 = md5_file(so_path())
    if EXPECTED_SO_MD5 and wheel_md5 != EXPECTED_SO_MD5:
        raise RuntimeError(f"wheel md5 mismatch: {wheel_md5}")
    mx.set_default_device(mx.gpu)
    model, tok, model_dir = R.load_engine(model_src)
    text = open(os.path.join(repo, "harness/battery/identity_prompt.txt")).read()
    ids = R.encode(tok, text, chat=True)
    os.makedirs(out_dir, exist_ok=True)
    print(
        "GATE0-START face=%s wheel_md5=%s repo_head=%s gen=%s reps=%s config=%s"
        % (
            face,
            wheel_md5,
            subprocess.check_output(
                ["git", "-C", repo, "rev-parse", "HEAD"], text=True
            ).strip(),
            GEN,
            N_REPS,
            "F32_LOGITS=%s PACKED_WORD_OUTPUT=%s"
            % (
                os.environ.get("MLX_ROCM_F32_LOGITS", "1"),
                os.environ.get("MLX_ROCM_PACKED_WORD_OUTPUT", "0"),
            ),
        ),
        flush=True,
    )

    def decode_only(model, ids, n_decode):
        """Same steps as identity_run, prefill and decode timed separately."""
        cache = make_prompt_cache(model)
        prompt = mx.array(list(ids))
        t0 = time.perf_counter()
        last = None
        while len(prompt) > 1:
            n = min(PREFILL_STEP_SIZE, len(prompt) - 1)
            last = model(prompt[:n][None], cache=cache)
            prompt = prompt[n:]
        mx.eval(last)  # force the lazy prefill before the decode window
        prefill_ms = (time.perf_counter() - t0) * 1000.0
        toks = []
        decode_ms = 0.0
        for i in range(n_decode):
            t1 = time.perf_counter()
            logits = model(prompt[None] if i == 0 else mx.array([toks[-1]])[None], cache=cache)
            logits = logits[:, -1, :]
            logprobs = logits - mx.logsumexp(logits, keepdims=True)
            sampled = greedy_sampler(logprobs)
            toks.append(int(sampled))
            decode_ms += (time.perf_counter() - t1) * 1000.0
        return prefill_ms, decode_ms, toks

    records = []
    for rep in range(N_REPS):
        t0 = time.perf_counter()
        R.identity_run(model, tok, ids, 1)
        prefill_sep_ms = (time.perf_counter() - t0) * 1000.0
        t0 = time.perf_counter()
        full_tokens = R.identity_run(model, tok, ids, GEN)
        full_ms = (time.perf_counter() - t0) * 1000.0
        estimator_ms = full_ms - prefill_sep_ms
        prefill_in_ms, decode_only_ms, d_toks = decode_only(model, ids, GEN)
        records.append(
            {
                "rep": rep,
                "cold": rep == 0,
                "prefill_sep_ms": prefill_sep_ms,
                "full_ms": full_ms,
                "estimator_ms": estimator_ms,
                "prefill_in_ms": prefill_in_ms,
                "decode_only_ms": decode_only_ms,
                "diff_ms": estimator_ms - decode_only_ms,
                "full_stream_sha": hashlib.sha256(
                    (" ".join(map(str, full_tokens)).encode())
                ).hexdigest()[:16],
                "decode_only_stream_sha": hashlib.sha256(
                    (" ".join(map(str, d_toks)).encode())
                ).hexdigest()[:16],
            }
        )
        print(
            "GATE0-REP "
            + json.dumps(
                {
                    "rep": rep,
                    "prefill_sep_ms": round(prefill_sep_ms, 3),
                    "full_ms": round(full_ms, 3),
                    "estimator_ms": round(estimator_ms, 3),
                    "prefill_in_ms": round(prefill_in_ms, 3),
                    "decode_only_ms": round(decode_only_ms, 3),
                    "diff_ms": round(estimator_ms - decode_only_ms, 3),
                    "full_stream_sha": records[-1]["full_stream_sha"],
                    "decode_only_stream_sha": records[-1]["decode_only_stream_sha"],
                },
                sort_keys=True,
            ),
            flush=True,
        )
    steady = [r for r in records if not r["cold"]]
    diffs = [r["diff_ms"] for r in steady]
    ests = [r["estimator_ms"] for r in steady]
    decs = [r["decode_only_ms"] for r in steady]
    mean = lambda xs: sum(xs) / len(xs)
    print(
        "GATE0-SUMMARY "
        + json.dumps(
            {
                "face": face,
                "steady_reps": len(steady),
                "estimator_mean_ms": round(mean(ests), 3),
                "decode_only_mean_ms": round(mean(decs), 3),
                "diff_mean_ms": round(mean(diffs), 3),
                "diff_min_ms": round(min(diffs), 3),
                "diff_max_ms": round(max(diffs), 3),
                "branch": (
                    "RULER_STANDS" if mean(diffs) < 5 else ("RESTATE" if mean(diffs) >= 25 else "REPORT_BOTH")
                ),
                "wheel_md5": wheel_md5,
                "repo_head": subprocess.check_output(
                    ["git", "-C", repo, "rev-parse", "HEAD"], text=True
                ).strip(),
            },
            sort_keys=True,
        ),
        flush=True,
    )
    with open(os.path.join(out_dir, f"{face}-gate0.json"), "w") as f:
        json.dump(
            {
                "face": face,
                "wheel_md5": wheel_md5,
                "records": records,
                "steady": {
                    "estimator_mean_ms": mean(ests),
                    "decode_only_mean_ms": mean(decs),
                    "diff_mean_ms": mean(diffs),
                },
            },
            f,
            indent=2,
        )
    print("GATE0-DONE", flush=True)


if __name__ == "__main__":
    main()

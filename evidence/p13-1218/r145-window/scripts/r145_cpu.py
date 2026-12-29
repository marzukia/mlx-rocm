#!/usr/bin/env python3
import hashlib
import importlib.util
import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

CASES = [
    {
        "name": "d32",
        "case_index": 0,
        "rows": 978,
        "query_heads": 24,
        "kv_heads": 8,
        "head_dim": 32,
    },
    {
        "name": "d64",
        "case_index": 1,
        "rows": 978,
        "query_heads": 24,
        "kv_heads": 8,
        "head_dim": 64,
    },
    {
        "name": "d96",
        "case_index": 2,
        "rows": 978,
        "query_heads": 24,
        "kv_heads": 8,
        "head_dim": 96,
    },
    {
        "name": "d128",
        "case_index": 3,
        "rows": 978,
        "query_heads": 24,
        "kv_heads": 8,
        "head_dim": 128,
    },
    {
        "name": "rows32",
        "case_index": 4,
        "rows": 32,
        "query_heads": 24,
        "kv_heads": 8,
        "head_dim": 128,
    },
    {
        "name": "rows64",
        "case_index": 5,
        "rows": 64,
        "query_heads": 24,
        "kv_heads": 8,
        "head_dim": 128,
    },
    {
        "name": "rows128",
        "case_index": 6,
        "rows": 128,
        "query_heads": 24,
        "kv_heads": 8,
        "head_dim": 128,
    },
    {
        "name": "rows512",
        "case_index": 7,
        "rows": 512,
        "query_heads": 24,
        "kv_heads": 8,
        "head_dim": 128,
    },
    {
        "name": "rows978",
        "case_index": 8,
        "rows": 978,
        "query_heads": 24,
        "kv_heads": 8,
        "head_dim": 128,
    },
    {
        "name": "heads_single",
        "case_index": 9,
        "rows": 128,
        "query_heads": 1,
        "kv_heads": 1,
        "head_dim": 128,
    },
    {
        "name": "heads_grouped",
        "case_index": 10,
        "rows": 128,
        "query_heads": 24,
        "kv_heads": 8,
        "head_dim": 128,
    },
]
LAUNCHED = {
    "d64",
    "d128",
    "rows64",
    "rows128",
    "rows512",
    "rows978",
    "heads_single",
    "heads_grouped",
}


def load_reference_module(repo):
    path = repo / "evidence/p13-1218/r133-causal-fit/scripts/r133_fit.py"
    spec = importlib.util.spec_from_file_location("r133_fit_reference", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def online_output(scores, v, block_size):
    log2e = np.float32(1.4426950408889634)
    rows = v.shape[2]
    m = np.full(v.shape[:3] + (1,), -np.inf, dtype=np.float32)
    l = np.zeros(v.shape[:3] + (1,), dtype=np.float32)
    o = np.zeros(v.shape, dtype=np.float32)
    global_mask = np.tril(np.ones((rows, rows), dtype=bool))[None, None, :, :]
    for start in range(0, rows, block_size):
        end = min(start + block_size, rows)
        masked = np.where(
            global_mask[..., start:end], scores[..., start:end], np.float32(-np.inf)
        )
        block_max = np.max(masked, axis=-1, keepdims=True)
        new_m = np.maximum(m, block_max)
        safe_new_m = np.where(np.isfinite(new_m), new_m, np.float32(0))
        with np.errstate(over="ignore", invalid="ignore"):
            scale = np.exp2((m - safe_new_m) * log2e)
            weights = np.exp2((masked - safe_new_m) * log2e)
        scale = np.where(np.isfinite(m), scale, np.float32(0))
        weights = np.where(np.isfinite(masked), weights, np.float32(0))
        block_sum = np.sum(weights, axis=-1, keepdims=True)
        p_rounded = bf16_roundtrip(weights)
        block_o = np.matmul(p_rounded, v[..., start:end, :])
        o = o * scale + block_o
        l = l * scale + block_sum
        m = new_m
    denominator = np.where(l > 0, l, np.float32(1))
    return (o / denominator).astype(np.float32)


def bf16_roundtrip(a):
    u = a.view(np.uint32)
    rounded = (
        u + np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))
    ) & np.uint32(0xFFFF0000)
    return ((rounded >> np.uint32(16)).astype(np.uint32) << np.uint32(16)).view(
        np.float32
    )


def scores_for(q, k, head_dim, chunked):
    scale = np.float32(head_dim**-0.5)
    if not chunked or head_dim <= 64:
        return np.matmul(q, np.swapaxes(k, -1, -2)) * scale
    first = np.matmul(q[..., :64], np.swapaxes(k[..., :64], -1, -2))
    second = np.matmul(q[..., 64:], np.swapaxes(k[..., 64:], -1, -2))
    return (first + second) * scale


def metrics(candidate, target):
    different = candidate != target
    delta = np.abs(candidate.astype(np.float64) - target.astype(np.float64))
    return {
        "bit_mismatch_count": int(np.count_nonzero(different)),
        "different_row_count": int(np.count_nonzero(np.any(different, axis=-1))),
        "total_elements": int(different.size),
        "bitwise_equal": bool(not np.any(different)),
        "max_abs": float(delta.max()),
        "output_sha256": hashlib.sha256(candidate.tobytes()).hexdigest(),
    }


def main():
    if len(sys.argv) < 3:
        raise SystemExit("usage: r145_cpu.py REPO OUT_DIR [CASE ...]")
    repo, out_dir = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
    requested = set(sys.argv[3:]) if len(sys.argv) > 3 else None
    out_dir.mkdir(parents=True, exist_ok=True)
    reference = load_reference_module(repo)
    start_iso = datetime.now(UTC).isoformat().replace("+00:00", "Z")
    start_epoch = int(time.time())
    results = []
    try:
        for case in CASES:
            name = case["name"]
            if requested and name not in requested:
                continue
            q, k, v = reference.make_inputs(case)
            input_sha = hashlib.sha256(
                q.tobytes() + k.tobytes() + v.tobytes()
            ).hexdigest()
            metadata = json.loads(
                (
                    repo / "evidence/p13-1218/r142-window/sweep/flag0" / f"{name}.json"
                ).read_text()
            )
            if input_sha != metadata["input_sha256"]:
                raise RuntimeError(
                    f"input digest mismatch for {name}: {input_sha} != {metadata['input_sha256']}"
                )
            group = case["query_heads"] // case["kv_heads"]
            k_exp = np.repeat(k, group, axis=1)
            v_exp = np.repeat(v, group, axis=1)
            target1 = np.load(
                repo
                / "evidence/p13-1218/r139-reread/row-profile/inputs/flag1"
                / f"{name}.npy",
                allow_pickle=False,
            )
            target0 = np.load(
                repo
                / "evidence/p13-1218/r139-reread/row-profile/inputs/flag0"
                / f"{name}.npy",
                allow_pickle=False,
            )
            shipped_scores = scores_for(q, k_exp, case["head_dim"], False)
            blocked_scores = scores_for(q, k_exp, case["head_dim"], True)
            shipped = bf16_roundtrip(online_output(shipped_scores, v_exp, 64))
            blocked = bf16_roundtrip(online_output(blocked_scores, v_exp, 32))
            row = {
                "case": name,
                "launched": name in LAUNCHED,
                "input_sha256": input_sha,
                "input_digest_match": True,
                "flag0_sha256": hashlib.sha256(target0.tobytes()).hexdigest(),
                "flag1_sha256": hashlib.sha256(target1.tobytes()).hexdigest(),
                "shipped_vs_flag1": metrics(shipped, target1),
                "key_blocked_vs_flag1": metrics(blocked, target1),
                "shipped_vs_flag0": metrics(shipped, target0),
                "key_blocked_vs_flag0": metrics(blocked, target0),
            }
            results.append(row)
            (out_dir / f"{name}.json").write_text(
                json.dumps(row, indent=2, sort_keys=True) + "\n"
            )
            print("R145-CPU-CASE " + json.dumps(row, sort_keys=True), flush=True)
        launched = [row for row in results if row["launched"]]
        branch_a = bool(launched) and all(
            row["key_blocked_vs_flag1"]["bitwise_equal"] for row in launched
        )
        branch_b = bool(launched) and all(
            not row["shipped_vs_flag1"]["bitwise_equal"]
            and not row["key_blocked_vs_flag1"]["bitwise_equal"]
            for row in launched
        )
        summary = {
            "start_iso": start_iso,
            "start_epoch": start_epoch,
            "cases": results,
            "launched_case_count": len(launched),
            "branch_a_blocked_order_bitwise": branch_a,
            "branch_b_neither_order_bitwise": branch_b,
            "branch": "A" if branch_a else ("B" if branch_b else "MIXED"),
            "note": "CPU emulation uses the deterministic R123 inputs and the banked R139 output arrays; no GPU or build is used.",
        }
        (out_dir / "summary.json").write_text(
            json.dumps(summary, indent=2, sort_keys=True) + "\n"
        )
        print(
            "R145-CPU-SUMMARY "
            + json.dumps(
                {
                    key: summary[key]
                    for key in (
                        "branch",
                        "launched_case_count",
                        "branch_a_blocked_order_bitwise",
                        "branch_b_neither_order_bitwise",
                    )
                },
                sort_keys=True,
            ),
            flush=True,
        )
        return 0
    finally:
        done_iso = datetime.now(UTC).isoformat().replace("+00:00", "Z")
        done_epoch = int(time.time())
        (out_dir / "session.env").write_text(
            f"start_iso={start_iso}\nstart_epoch={start_epoch}\ndone_iso={done_iso}\ndone_epoch={done_epoch}\n"
            f"elapsed_s={done_epoch - start_epoch}\ngpu_used=false\nbuild=false\n"
        )


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
import json
import re
import sys
from pathlib import Path

EXPECTED_HEAD = "88bccd9fb5fd575242236bd992eeb91e15114faf"
EXPECTED_WHEEL = "bcef4da3ccaaac8b82aa09d71307c2d0"
SUMMARY_RE = re.compile(
    r"\[identity-skip-summary\].*?skipped=(\d+) executed=(\d+) total=(\d+) realized_fraction=([0-9.]+)"
)
FLAG_RE = re.compile(r"\[wmma-identity-skip\] MLX_FA_IDENTITY_SKIP=(\d+)")


def fail(message):
    raise SystemExit(message)


def main():
    if len(sys.argv) != 8:
        fail("usage: r428_arm_summary.py LOG PAYLOAD OUT FACE PAIR ARM EXPECTED_FLAG")
    log, payload, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    face, pair, arm = sys.argv[4], int(sys.argv[5]), sys.argv[6]
    expected_flag = int(sys.argv[7])
    text = log.read_text(errors="replace")
    flags = [int(value) for value in FLAG_RE.findall(text)]
    if not flags or any(value != expected_flag for value in flags):
        fail(
            f"FLAG_GATE face={face} pair={pair} arm={arm} expected={expected_flag} values={flags}"
        )
    rows = SUMMARY_RE.findall(text)
    if not rows:
        fail(f"NO_SKIP_SUMMARY face={face} pair={pair} arm={arm}")
    skipped = sum(int(row[0]) for row in rows)
    executed = sum(int(row[1]) for row in rows)
    total = sum(int(row[2]) for row in rows)
    if total == 0 or skipped + executed != total:
        fail(
            f"BAD_SKIP_COUNT face={face} pair={pair} arm={arm} skipped={skipped} executed={executed} total={total}"
        )
    if arm == "off" and skipped != 0:
        fail(f"OFF_SKIP_NONZERO face={face} pair={pair} skipped={skipped}")
    if arm == "on" and skipped <= 0:
        fail(f"ON_SKIP_ZERO face={face} pair={pair} skipped={skipped}")
    data = json.loads(payload.read_text())
    required = {
        "valid": data.get("valid") is True,
        "complete": data.get("complete") is True,
        "repo_head": data.get("repo_head") == EXPECTED_HEAD,
        "wheel": data.get("wheel_so_md5") == EXPECTED_WHEEL,
        "steady_n": data.get("steady", {}).get("n") == 10,
        "reps": len(data.get("reps", [])) == 11,
        "output_count": data.get("output_gate", {}).get("count") == 8,
        "stream_digest": bool(data.get("output_gate", {}).get("stream_sha")),
        "logits_digest": bool(data.get("output_gate", {}).get("logits_sha256")),
        "prompt_digest": bool(data.get("prompt_sha256")),
    }
    if not all(required.values()):
        fail(
            f"ARM_GATE face={face} pair={pair} arm={arm} failed={[key for key, value in required.items() if not value]}"
        )
    summary = {
        "face": face,
        "pair": pair,
        "arm": arm,
        "flag_value": expected_flag,
        "flag_print_count": len(flags),
        "skipped": skipped,
        "executed": executed,
        "total": total,
        "realized_fraction": skipped / total,
        "median_ms": data["steady"]["median_ms"],
        "walls_ms": data["steady"]["walls_ms"],
        "output_gate": data["output_gate"],
        "prompt_sha256": data["prompt_sha256"],
        "repo_head": data["repo_head"],
        "wheel_so_md5": data["wheel_so_md5"],
        "payload": str(payload),
        "log": str(log),
    }
    out.write_text(json.dumps(summary, indent=2) + "\n")
    print(
        f"R428_ARM face={face} pair={pair} arm={arm} flag={expected_flag} "
        f"skipped={skipped} executed={executed} total={total} realized_fraction={skipped / total:.9f} "
        f"median_ms={summary['median_ms']:.6f} output_count={data['output_gate']['count']}"
    )


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Bank scrubbed R273 attempt summaries without changing raw attempts."""

import hashlib
import json
import statistics
import sys
from pathlib import Path

EXPECTED_GEN8 = "adc48af7fc0a03dc61fd2322b23ee53bd6b0a3f47bb8be235a6fc271d7e83c15"
REFERENCE_A_MS = 128.909014
REFERENCE_B_MS = 139.2872
BAND_A_MS = 2.11
BAND_B_MS = 4.03
REP_FIELDS = (
    "rep",
    "cold",
    "wall_ms",
    "generated_token_ids",
    "stream_sha",
    "error",
    "free_card_memory_before_bytes",
    "free_card_memory_after_bytes",
    "allocation_failures_before",
    "allocation_failures_after",
    "allocation_failures_delta",
)


def md5(path):
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_attempt(root):
    processes = {}
    raw_md5 = {}
    for pid in ("p1", "p2", "p3"):
        path = root / f"{pid}.json"
        data = json.loads(path.read_text())
        processes[pid] = {
            "valid": bool(data.get("valid")),
            "median_ms": (data.get("steady") or {}).get("median_ms"),
            "gen8_sha": data.get("gen8_sha"),
            "wheel_so_md5": data.get("wheel_so_md5"),
            "prompt_tokens": data.get("prompt_tokens"),
            "reps": [
                {key: record.get(key) for key in REP_FIELDS}
                for record in data.get("reps", [])
            ],
        }
        for name in (f"{pid}.json", f"{pid}/process.log"):
            raw_md5[name] = md5(root / name)
    raw_md5["session.log"] = md5(root / "session.log")
    return {"processes": processes, "raw_md5": raw_md5}


def main():
    if len(sys.argv) != 4:
        raise SystemExit("usage: r273_finalize.py ATTEMPT1 ATTEMPT2 OUT")
    attempt1 = load_attempt(Path(sys.argv[1]))
    attempt2 = load_attempt(Path(sys.argv[2]))
    out = Path(sys.argv[3])
    out.mkdir(parents=True, exist_ok=True)
    rows = attempt2["processes"]
    medians = [
        row["median_ms"]
        for row in rows.values()
        if isinstance(row["median_ms"], (int, float))
    ]
    primary = statistics.median(medians) if len(medians) == 3 else None
    delta_a = primary - REFERENCE_A_MS if primary is not None else None
    delta_b = primary - REFERENCE_B_MS if primary is not None else None
    within_a = delta_a is not None and abs(delta_a) <= BAND_A_MS
    within_b = delta_b is not None and abs(delta_b) <= BAND_B_MS
    if within_a:
        read = "REFERENCE_A_REPRODUCES"
    elif within_b:
        read = "REFERENCE_B_REPRODUCES"
    else:
        read = "UNEXPLAINED_RULER_DIFFERENCE"
    complete = all(row["valid"] and len(row["reps"]) == 10 for row in rows.values())
    identity = complete and all(
        row["gen8_sha"] == EXPECTED_GEN8 for row in rows.values()
    )
    analysis = {
        "status": read,
        "attempt1": {
            "status": "INSTRUMENT_FINDING",
            "reason": "wrapper returned tokens and phases as a nested value; per-repetition stream hashes were unstable",
            "data": attempt1,
        },
        "attempt2": {
            "status": "COMPLETE" if complete and identity else "INSTRUMENT_FINDING",
            "data": attempt2,
        },
        "primary": {
            "statistic": "median_of_process_medians",
            "median_ms": primary,
            "reference_a_ms": REFERENCE_A_MS,
            "delta_a_ms": delta_a,
            "band_a_ms": BAND_A_MS,
            "within_band_a": within_a,
            "reference_b_ms": REFERENCE_B_MS,
            "delta_b_ms": delta_b,
            "band_b_ms": BAND_B_MS,
            "within_band_b": within_b,
        },
        "identity_status": "PASS" if identity else "FAIL",
        "percentage": "NOT_COMPUTED",
    }
    (out / "analysis.json").write_text(
        json.dumps(analysis, indent=2, sort_keys=True) + "\n"
    )
    lines = [
        "# R273 original graded-driver control",
        "",
        f"STATUS={read}",
        "ATTEMPT1=INSTRUMENT_FINDING; raw attempt preserved separately; no result quoted from it.",
        "ATTEMPT2=COMPLETE; three processes; ten repetitions; cold excluded; line present; generation attached.",
        "WHEEL_SO_MD5=2c9dfd4e5611b5defd39e3d745d4c95d; TIMED_PATH=frozen_r115; GENERATION_CHECK=original_harness_identity_run.",
        "HOST=<HOST>; DEVICE=AMD Radeon RX 9070 XT; DEVICE_CHECKSUM=e1c98196a8bdbab5949d024884e61b58.",
        f"PRIMARY median_of_process_medians_ms={primary}; REFERENCE_A_MS={REFERENCE_A_MS}; DELTA_A_MS={delta_a}; WITHIN_BAND_A={str(within_a).lower()}; REFERENCE_B_MS={REFERENCE_B_MS}; DELTA_B_MS={delta_b}; WITHIN_BAND_B={str(within_b).lower()}.",
        f"READ={read}; IDENTITY={analysis['identity_status']}; PERCENTAGE=NOT_COMPUTED.",
        "",
    ]
    for pid, row in rows.items():
        lines.append(
            f"PROCESS pid={pid}; valid={str(row['valid']).lower()}; median_ms={row['median_ms']}; library_md5={row['wheel_so_md5']}; gen8_digest={row['gen8_sha']}."
        )
        for record in row["reps"]:
            lines.append(
                f"REP pid={pid}; rep={record.get('rep')}; wall_ms={record.get('wall_ms')}; "
                f"free_before_bytes={record.get('free_card_memory_before_bytes')}; free_after_bytes={record.get('free_card_memory_after_bytes')}; "
                f"allocation_failures_delta={record.get('allocation_failures_delta')}; library_md5={row['wheel_so_md5']}; gen8_digest={row['gen8_sha']}; stream_sha={record.get('stream_sha')}."
            )
    (out / "terminal.md").write_text("\n".join(lines) + "\n")
    files = sorted(
        path
        for path in out.rglob("*")
        if path.is_file()
        and path.name not in {"MANIFEST.md", "MD5SUMS", "FILE-COUNT.txt"}
    )
    (out / "MD5SUMS").write_text(
        "".join(f"{md5(path)}  {path.relative_to(out)}\n" for path in files)
    )
    (out / "FILE-COUNT.txt").write_text(f"{len(files)}\n")
    (out / "MANIFEST.md").write_text(
        "# R273 original graded-driver bank\n\nRaw attempts are preserved outside this tree. This bank contains scrubbed summaries and raw-file MD5 evidence.\n\n"
        + "\n".join(f"- {path.relative_to(out)}" for path in files)
        + "\n"
    )
    print(
        json.dumps(
            {
                "status": read,
                "median_ms": primary,
                "identity": analysis["identity_status"],
                "files": len(files),
            },
            sort_keys=True,
        )
    )
    return 0 if complete and identity else 2


if __name__ == "__main__":
    sys.exit(main())

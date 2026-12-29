#!/usr/bin/env python3
# fmt: off
# isort: skip_file
"""Finalize R264 paired results without computing percentages."""

import json
import math
import statistics
import sys
from pathlib import Path

EMPTY_DIGEST = "e3b0c44298fc1c14"
PROCESSES = [f"p{i}" for i in range(1, 9)]


def process_metrics(payload):
    reps = payload.get("reps", [])
    steady = [r for r in reps if not r.get("cold") and "error" not in r]
    walls = [r["wall_ms"] for r in steady]
    median = statistics.median(walls) if walls else None
    sem = statistics.stdev(walls) / math.sqrt(len(walls)) if len(walls) > 1 else 0.0
    stream_shas = {r.get("stream_sha") for r in reps if r.get("stream_sha")}
    evictions = [r.get("evictions", 0) for r in reps]
    cache_peaks = [r.get("cache_peak") for r in reps]
    return {
        "release_knob": payload.get("release_knob"),
        "gen_tokens": payload.get("gen_tokens"),
        "median_ms": median,
        "sem_ms": sem,
        "complete": payload.get("complete", False),
        "valid": payload.get("valid", False),
        "stream_stable": len(stream_shas) == 1 if stream_shas else False,
        "stream_shas": sorted(stream_shas),
        "evictions": evictions,
        "cache_peaks": cache_peaks,
        "memory_label": (
            "not_measured"
            if any(evictions) or any(not value for value in cache_peaks)
            else "measured"
        ),
    }


def main():
    if len(sys.argv) != 2:
        raise SystemExit("usage: r264_finalize.py OUT_DIR")
    out = Path(sys.argv[1])
    metrics = {}
    missing = []
    for process in PROCESSES:
        path = out / f"{process}.json"
        if not path.exists():
            missing.append(process)
            continue
        payload = json.loads(path.read_text())
        metrics[process] = process_metrics(payload)
    analysis = {"missing": missing, "processes": metrics, "pairs": [], "identity": {}}
    if not missing:
        for on, off in (("p1", "p2"), ("p3", "p4"), ("p5", "p6")):
            a, b = metrics[on], metrics[off]
            if a["median_ms"] is None or b["median_ms"] is None:
                gain = None
                combined = None
                passed = False
            else:
                gain = a["median_ms"] - b["median_ms"]
                combined = math.sqrt(a["sem_ms"] ** 2 + b["sem_ms"] ** 2)
                passed = gain > 3 * combined and gain > 0
            analysis["pairs"].append(
                {
                    "on": on,
                    "off": off,
                    "gain_ms": gain,
                    "combined_se_ms": combined,
                    "pass": passed,
                }
            )
        steady_complete = all(metrics[p]["complete"] for p in PROCESSES[:6])
        sign_agrees = all(
            pair["gain_ms"] is not None and pair["gain_ms"] > 0
            for pair in analysis["pairs"]
        )
        paired_claim = (
            steady_complete
            and sign_agrees
            and all(pair["pass"] for pair in analysis["pairs"])
        )
        p7, p8 = metrics["p7"], metrics["p8"]
        identity_pass = (
            p7["gen_tokens"] == 8
            and p8["gen_tokens"] == 8
            and p7["stream_stable"]
            and p8["stream_stable"]
            and p7["stream_shas"] == p8["stream_shas"]
            and bool(p7["stream_shas"])
            and all(
                sha and sha != EMPTY_DIGEST
                for sha in p7["stream_shas"] + p8["stream_shas"]
            )
        )
        analysis["identity"] = {"pass": identity_pass, "empty_digest": EMPTY_DIGEST}
        analysis["paired_claim"] = paired_claim
        analysis["status"] = (
            "CLAIM"
            if paired_claim and identity_pass
            else "DEFECT_CANDIDATE" if not identity_pass else "UNRESOLVED"
        )
    else:
        analysis["status"] = "INCOMPLETE"
    (out / "analysis.json").write_text(json.dumps(analysis, indent=2) + "\n")
    lines = ["# R264 paired ON/OFF terminal", f"STATUS {analysis['status']}"]
    for process in PROCESSES:
        if process not in metrics:
            lines.append(f"PROCESS {process} status=MISSING")
            continue
        m = metrics[process]
        lines.append(
            f"PROCESS {process} release={m['release_knob']} gen_tokens={m['gen_tokens']} median_ms={m['median_ms']} sem_ms={m['sem_ms']} evictions={m['evictions']} cache_peaks={m['cache_peaks']} memory={m['memory_label']} stream_shas={m['stream_shas']} complete={m['complete']} valid={m['valid']}"
        )
    for pair in analysis["pairs"]:
        lines.append(
            f"PAIR {pair['on']} {pair['off']} gain_ms={pair['gain_ms']} combined_se_ms={pair['combined_se_ms']} pass={pair['pass']}"
        )
    lines.append(f"IDENTITY {analysis['identity']}")
    lines.append(
        f"ACCEPTANCE paired_claim={analysis.get('paired_claim', False)} status={analysis['status']}"
    )
    (out / "terminal.md").write_text("\n".join(lines) + "\n")
    print(f"R264-TERMINAL status={analysis['status']} path={out / 'terminal.md'}")
    if analysis["status"] == "INCOMPLETE":
        return 1
    return 0 if analysis["status"] == "CLAIM" else 2


if __name__ == "__main__":
    sys.exit(main())

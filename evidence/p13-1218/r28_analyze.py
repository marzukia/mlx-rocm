#!/usr/bin/env python3
"""ROUND 28: analyze the pin-on/pin-off/pin-on application arms."""

import hashlib
import json
import os
import re
import sys
from pathlib import Path

EXPECTED_SO_MD5 = "7f741814096164ab1883328c11882965"


def md5_file(path):
    h = hashlib.md5()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def provenance():
    result = {}
    for label, var in (
        ("probe_md5", "R28_PROBE"),
        ("analyze_md5", "R28_ANALYZE"),
        ("wheel_so_md5", "R28_SO"),
    ):
        path = os.environ.get(var)
        result[label] = md5_file(path) if path and Path(path).exists() else "missing"
    return result


def machine_time(session):
    start = re.search(r"R28-START (\d{2}:\d{2}:\d{2})", session)
    done = re.search(r"R28-ARMS-DONE (\d{2}:\d{2}:\d{2})", session)
    if not start or not done:
        return {"start": "missing", "done": "missing", "seconds": None}

    def seconds(value):
        h, m, s = (int(x) for x in value.split(":"))
        return h * 3600 + m * 60 + s

    elapsed = seconds(done.group(1)) - seconds(start.group(1))
    if elapsed < 0:
        elapsed += 24 * 3600
    return {"start": start.group(1), "done": done.group(1), "seconds": elapsed}


def write_outputs(out, result, prov, session):
    result = dict(result)
    result["provenance"] = prov
    result["machine_time"] = machine_time(session)
    (out / "analysis.json").write_text(json.dumps(result, indent=2) + "\n")
    lines = [
        "# ROUND 28 terminal",
        "",
        "Provenance: probe_md5=%s; analyze_md5=%s; wheel_so_md5=%s."
        % (prov.get("probe_md5"), prov.get("analyze_md5"), prov.get("wheel_so_md5")),
        "Machine time: start=%s; done=%s; seconds=%s."
        % (
            result["machine_time"]["start"],
            result["machine_time"]["done"],
            result["machine_time"]["seconds"],
        ),
    ]
    for arm in ("A", "B", "C"):
        row = result.get("arms", {}).get(arm, {})
        if not row:
            lines.append("ARM %s status=MISSING." % arm)
            continue
        steady = row.get("steady", {})
        lines.append(
            "ARM %s status=%s steady_n=%s median_ms=%s spread_ms=%s evictions=%s pin_env=%s."
            % (
                arm,
                row.get("status", "VOID"),
                steady.get("n"),
                steady.get("median_ms"),
                steady.get("spread_ms"),
                row.get("evictions"),
                row.get("pin_env"),
            )
        )
        output = row.get("output_gate", {})
        lines.append(
            "OUTPUT %s generated_token_ids=%s count=%s stream_sha=%s logits_sha256=%s last_logits_shape=%s."
            % (
                arm,
                output.get("generated_token_ids"),
                output.get("count"),
                output.get("stream_sha"),
                output.get("logits_sha256"),
                output.get("last_logits_shape"),
            )
        )
    if "control" in result:
        control = result["control"]
        lines.append(
            "CONTROL A_C median_abs_delta_ms=%s streams_identical=%s logits_checksum_match=%s."
            % (
                control.get("median_abs_delta_ms"),
                control.get("streams_identical"),
                control.get("logits_checksum_match"),
            )
        )
    if "comparison" in result:
        comparison = result["comparison"]
        lines.append(
            "COMPARE B_A median_delta_ms=%s B_faster_ms=%s streams_identical=%s logits_checksum_match=%s."
            % (
                comparison.get("median_delta_ms"),
                comparison.get("b_faster_ms"),
                comparison.get("streams_identical"),
                comparison.get("logits_checksum_match"),
            )
        )
    lines.append(
        "READ: status=%s; read=%s; action=%s."
        % (
            result.get("status", "UNKNOWN"),
            result.get("read", "NONE"),
            result.get("action", "none"),
        )
    )
    if result.get("configuration_caveat"):
        lines.append("CONFIGURATION CAVEAT: %s." % result["configuration_caveat"])
    if result.get("error"):
        lines.append("INSTRUMENT ERROR: %s." % result["error"])
    lines.append(
        "PRECONDITION: see r28-precondition.md; per-shape fallback numerics are not guaranteed bit-identical."
    )
    lines.append(
        "No anchor percentage, PR, merge, or graded-gain claim is made by this terminal."
    )
    (out / "terminal.md").write_text("\n".join(lines) + "\n")


def stream_signature(data):
    return [r.get("stream_sha") for r in data.get("reps", []) if "stream_sha" in r]


def output_signature(data):
    output = data.get("output_gate", {})
    return (output.get("generated_token_ids"), output.get("logits_sha256"))


def main():
    if len(sys.argv) != 2:
        raise SystemExit("usage: r28_analyze.py RAW_OUT_DIR")
    out = Path(sys.argv[1])
    session_path = out / "session.log"
    session = session_path.read_text(errors="replace") if session_path.exists() else ""
    prov = provenance()
    arms = {}
    invalid = []
    for arm in ("A", "B", "C"):
        path = out / ("arm_%s.json" % arm)
        if not path.exists():
            invalid.append("arm %s missing" % arm)
            continue
        try:
            data = json.loads(path.read_text())
        except (OSError, ValueError) as exc:
            invalid.append("arm %s parse error" % arm)
            continue
        steady = data.get("steady", {})
        output = data.get("output_gate", {})
        checks = {
            "valid": data.get("valid") is True,
            "wheel": data.get("wheel_so_md5") == EXPECTED_SO_MD5,
            "prompt": data.get("prompt_tokens") == 978,
            "steady": steady.get("n") == 9,
            "evictions": not any(data.get("evictions", [])),
            "output": output.get("count") == 8,
            "stream_stable": len(set(stream_signature(data))) == 1,
        }
        failed = [name for name, ok in checks.items() if not ok]
        arms[arm] = {
            "status": "OK" if not failed else "VOID",
            "failed": failed,
            "steady": steady,
            "evictions": data.get("evictions", []),
            "pin_env": data.get("pin_env"),
            "output_gate": output,
            "stream_signature": stream_signature(data),
        }
        if failed:
            invalid.extend("arm %s %s" % (arm, name) for name in failed)
    if invalid:
        write_outputs(
            out,
            {"status": "INSTRUMENT_VOID", "arms": arms, "error": ";".join(invalid)},
            prov,
            session,
        )
        return
    a, b, c = (arms[x] for x in ("A", "B", "C"))
    ac_delta = abs(a["steady"]["median_ms"] - c["steady"]["median_ms"])
    ac_streams = a["stream_signature"] == c["stream_signature"] and a[
        "output_gate"
    ].get("generated_token_ids") == c["output_gate"].get("generated_token_ids")
    ac_logits = a["output_gate"].get("logits_sha256") == c["output_gate"].get(
        "logits_sha256"
    )
    control = {
        "median_abs_delta_ms": ac_delta,
        "streams_identical": ac_streams,
        "logits_checksum_match": ac_logits,
    }
    ba_delta = b["steady"]["median_ms"] - a["steady"]["median_ms"]
    ba_faster = -ba_delta
    ba_streams = a["stream_signature"] == b["stream_signature"] and a[
        "output_gate"
    ].get("generated_token_ids") == b["output_gate"].get("generated_token_ids")
    ba_logits = a["output_gate"].get("logits_sha256") == b["output_gate"].get(
        "logits_sha256"
    )
    comparison = {
        "median_delta_ms": ba_delta,
        "b_faster_ms": ba_faster,
        "streams_identical": ba_streams,
        "logits_checksum_match": ba_logits,
    }
    result = {"arms": arms, "control": control, "comparison": comparison}
    if ac_delta > 10 or not ac_streams or not ac_logits:
        result.update(
            status="INSTRUMENT_FINDING",
            read="NONE",
            action="A/C repeatability control failed; no B-versus-A claim",
            error="A/C disagreement exceeds 10 ms or output signatures differ",
        )
    elif abs(ba_delta) <= 10:
        result.update(
            status="READ_C",
            read="NO_EFFECT",
            action="pin is an instrument setting only; return to the quantized-path split",
        )
    elif ba_delta > 10:
        result.update(
            status="READ_D",
            read="PIN_ON_HELPS",
            action="record large dense matmul faults with the pin on as a defect item",
        )
    elif ba_faster >= 20 and ba_streams and ba_logits:
        result.update(
            status="READ_A",
            read="PIN_CANONICALIZATION_TIME_COST",
            action="per-shape algorithm selection is the fix class; price against 26.9 ms",
        )
    elif ba_faster >= 20:
        result.update(
            status="READ_B",
            read="CONFIGURATION_COMPARISON",
            action="strong lead only; code-read per-shape canonicalization for bit-exactness; not a graded gain",
        )
    else:
        result.update(
            status="INSTRUMENT_VOID",
            read="NONE",
            action="B/A delta is in an unruled band",
            error="B/A delta is between 10 ms and 20 ms",
        )
    if not ba_streams or not ba_logits:
        result["configuration_caveat"] = (
            "B output differs from A; the wall comparison is configuration-limited "
            "and is not a like-for-like numerical claim"
        )
    write_outputs(out, result, prov, session)


if __name__ == "__main__":
    main()

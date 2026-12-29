import json
import sys
from datetime import datetime
from pathlib import Path

bank = (
    Path(sys.argv[1])
    if len(sys.argv) > 1
    else Path(
        "/srv/fleetwork/work/r418-record/evidence/p13-1218/r450-decode-matrix-read"
    )
)
output = bank / "output-gate" / "output"
faces = {}
for face in ("phi4-mini", "mistral-7b"):
    arms = {}
    for arm in ("control", "candidate"):
        path = output / face / arm / f"{face}-unprofiled.json"
        payload = json.loads(path.read_text())
        gate = payload["output_gate"]
        arms[arm] = {
            "wheel_md5": payload["wheel_so_md5"],
            "dependency_provenance": payload["instrument_provenance"]["status"],
            "process_valid": payload["valid"],
            "stream_sha": gate["stream_sha"],
            "logits_sha256": gate["logits_sha256"],
            "generated_token_ids": gate["generated_token_ids"],
        }
    faces[face] = {
        "arms": arms,
        "stream_match": arms["control"]["stream_sha"]
        == arms["candidate"]["stream_sha"],
        "logits_match": arms["control"]["logits_sha256"]
        == arms["candidate"]["logits_sha256"],
        "token_stream_match": arms["control"]["generated_token_ids"]
        == arms["candidate"]["generated_token_ids"],
        "all_dependency_provenance_proven": all(
            a["dependency_provenance"] == "PROVEN" for a in arms.values()
        ),
    }
build = {}
for line in (bank / "buildlog" / "r450-build-session.env").read_text().splitlines():
    key, value = line.split("=", 1)
    build[key] = int(value) if value.isdigit() else value
session = (output / "SESSION.log").read_text().splitlines()
start = (
    next(line for line in session if line.startswith("R450_OUTPUT_START"))
    .split("iso=")[1]
    .split()[0]
)
done = (
    next(line for line in session if line.startswith("R450_OUTPUT_DONE"))
    .split("iso=")[1]
    .split()[0]
)
elapsed = int(
    (datetime.fromisoformat(done) - datetime.fromisoformat(start)).total_seconds()
)
analysis = {
    "status": "FAIL_SCORE_MOVE",
    "gate_order": "output gate before wall arms",
    "wall_arms": "NOT_RUN",
    "build_elapsed_s": build["elapsed_s"],
    "output_gate_elapsed_s": elapsed,
    "ordered_round_elapsed_s": build["elapsed_s"] + elapsed,
    "build": build,
    "faces": faces,
    "attribution": "UNRESOLVED: candidate and control wheel MD5s differ; the score move is not assigned to the flag alone.",
    "operator_question": "Reject the packed word-output candidate, or authorize a new output-gate basis and the same-session wall arms.",
}
(bank / "output-gate" / "ANALYSIS.json").write_text(
    json.dumps(analysis, indent=2, sort_keys=True) + "\n"
)
abort = {
    "status": "NAMED_CAPTURE_HOST_SHADOW_ALLOCATION_ABORT",
    "rc": 134,
    "class": "ROCm HIP graph capture host-shadow allocation failure; not a decode wall or kernel failure",
    "python_call_site": "/var/tmp/r449-tools/r449_decode_probe.dry.py:393: cap_logits = model(mx.array([[cur]]), cache=cache)",
    "runtime_error": "hipHostMalloc (host shadow) failed: operation not permitted when stream is capturing.",
    "native_call_site": "mlx/backend/rocm/allocator.cpp:978 in RocmAllocator::ensure_host_shadow: hipHostMalloc(&buf.host_shadow, buf.size, hipHostMallocDefault)",
    "native_throw_site": "mlx/backend/rocm/allocator.cpp:984: throw std::runtime_error(oss.str())",
    "source_call_path": "Buffer::raw_ptr calls RocmAllocator::ensure_host_shadow at mlx/backend/rocm/allocator.cpp:1118",
    "actual_captured_node_records": 0,
    "capture_line_count": 1,
    "capture_line_note": "The one grep hit is B-CAPTURE-START, not a captured-node record.",
    "source_head": "5708a0027ab31b2afe987d608d0153f8447451f5",
    "library_md5": "7561f76800808802b65e8e639e4d7b42",
    "impact": "The R449 capture instrument is untrusted for the remaining five faces until the capture allocation is fixed or a new instrument is approved.",
}
(bank / "dry-abort" / "ABORT-ANALYSIS.json").write_text(
    json.dumps(abort, indent=2, sort_keys=True) + "\n"
)
print("WROTE_R450_ANALYSES")
print(
    json.dumps(
        {
            face: {
                "stream_match": value["stream_match"],
                "logits_match": value["logits_match"],
                "token_stream_match": value["token_stream_match"],
            }
            for face, value in faces.items()
        },
        sort_keys=True,
    )
)

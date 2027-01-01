import hashlib
import json
import tarfile
from collections import Counter, defaultdict
from pathlib import Path

ARCHIVE = Path("/tmp/r4960-ruling-4968-raw-download.tar.gz")
OUT = Path("/tmp/r4960-ruling-4970-audit-summary.json")
EXPECTED_PROMPT = "2621dc4effbd5326801785b7da2b452bc735a5d344bf6550a0289f604999a93b"
EXPECTED_HEAD = "458bc6fc94dde22b4387564e619ea10ec0c80054"
EXPECTED_WHEEL = "d0d21322e66f56b01fa518a46b32f8e4"
MIXED = "ec73931cfe7852fd96989c480e4f5587481ff4b4f911fdc13c675e1aa3e35821"
FULL_F32 = "51f7b0029908300036173ba383433d46ee41514b79bb8a2d418665d17b102efd"


def read_member(tar, member):
    with tar.extractfile(member) as handle:
        return handle.read()


def read_json(tar, member):
    return json.loads(read_member(tar, member))


def hash_member(tar, member, algorithm):
    h = hashlib.new(algorithm)
    with tar.extractfile(member) as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    result = {"archive": str(ARCHIVE), "verdict": "HOLD"}
    with tarfile.open(ARCHIVE, "r:gz") as tar:
        members = [member for member in tar.getmembers() if member.isfile()]
        by_path = defaultdict(list)
        for member in members:
            by_path[member.name].append(member)
        listed = read_json(tar, by_path["raw-file-list.json"][0])
        listed_paths = [entry["path"] for entry in listed]
        listed_counts = Counter(listed_paths)
        member_counts = {path: len(items) for path, items in by_path.items()}
        result["inventory"] = {
            "archive_members": len(members),
            "unique_extracted_files": len(by_path),
            "list_entries": len(listed),
            "unique_listed_paths": len(listed_counts),
            "duplicate_list_paths": sorted(path for path, count in listed_counts.items() if count > 1),
            "duplicate_member_paths": sorted(path for path, count in member_counts.items() if count > 1),
            "unlisted_members": sorted(set(by_path) - set(listed_paths)),
        }
        mismatches = []
        for entry in listed:
            path = entry["path"]
            matches = by_path.get(path, [])
            if not matches:
                mismatches.append({"path": path, "error": "missing member"})
                continue
            for member in matches:
                actual = {
                    "bytes": member.size,
                    "md5": hash_member(tar, member, "md5"),
                    "sha256": hash_member(tar, member, "sha256"),
                }
                if any(entry[key] != actual[key] for key in actual):
                    mismatches.append({"path": path, "expected": entry, "actual": actual})
        result["inventory"]["hash_mismatches"] = mismatches
        result["inventory"]["all_listed_tuples_match"] = not mismatches
        result["references"] = {
            "mixed_sha256": hash_member(tar, by_path["reference/reference-logits.f32.bin"][0], "sha256"),
            "full_f32_sha256": hash_member(tar, by_path["reference/full-f32-logits.bin"][0], "sha256"),
        }
        result["arms"] = {}
        all_hashes = set()
        for arm in ("packed", "unpacked"):
            rows = []
            json_paths = sorted(
                path for path in by_path
                if path.startswith(f"arms/{arm}-r") and path.endswith("/llama32-3b-unprofiled.json")
            )
            for json_path in json_paths:
                process = json_path.split("/")[1]
                data = read_json(tar, by_path[json_path][0])
                output = data["output_gate"]
                raw_path = f"arms/{process}/logits.bin"
                raw_sha = hash_member(tar, by_path[raw_path][0], "sha256")
                all_hashes.add(raw_sha)
                capture_path = f"arms/{process}/captures.jsonl"
                capture_records = [json.loads(line) for line in read_member(tar, by_path[capture_path][0]).splitlines()]
                independent = len(capture_records) == 1 and f"arms/{process}/logits-1.bin" not in by_path
                exit_code = int(read_member(tar, by_path[f"arms/{process}/raw-exit-code"][0]).strip())
                row = {
                    "process": process,
                    "independent_capture": independent,
                    "capture_records": len(capture_records),
                    "raw_exit_code": exit_code,
                    "raw_logits_sha256": raw_sha,
                    "raw_json_hash_match": raw_sha == output["logits_sha256"] == output["identity_8token"]["logits_sha256"],
                    "prompt_gate": data["prompt_tokens"] == 1021 and data["prompt_sha256"] == EXPECTED_PROMPT,
                    "one_token_gate": output["identity_1token"]["stream_sha"] == "6ae9e4d22c4670b9",
                    "eight_token_gate": output["identity_8token"]["stream_sha"] == "203d43225919e3bd",
                    "stream_bank_match": data["stream_bank_match"],
                    "valid": data["valid"],
                    "complete": data["complete"],
                    "code_head_wheel_match": data["repo_head"] == EXPECTED_HEAD and data["wheel_so_md5"] == EXPECTED_WHEEL,
                    "matches_mixed_reference": raw_sha == MIXED,
                    "matches_full_f32_reference": raw_sha == FULL_F32,
                }
                row["all_gates"] = all(row[key] for key in (
                    "independent_capture", "raw_json_hash_match", "prompt_gate", "one_token_gate",
                    "eight_token_gate", "stream_bank_match", "valid", "complete", "code_head_wheel_match",
                )) and exit_code == 0
                rows.append(row)
            result["arms"][arm] = {
                "processes": len(rows),
                "independent_captures": sum(row["independent_capture"] for row in rows),
                "all_gates_pass": all(row["all_gates"] for row in rows),
                "matches_mixed_reference": sum(row["matches_mixed_reference"] for row in rows),
                "matches_full_f32_reference": sum(row["matches_full_f32_reference"] for row in rows),
                "rows": rows,
            }
        result["unique_arm_payload_hashes"] = len(all_hashes)
        result["pytest"] = {}
        for prefix in ("pytest-os-status", "pytest-prior"):
            rows = [json.loads(line) for line in read_member(tar, by_path[f"{prefix}/exit-codes.jsonl"][0]).splitlines()]
            counts = Counter(row["status"] for row in rows)
            summary = read_json(tar, by_path[f"{prefix}/summary.json"][0])
            item = {
                "rows": len(rows),
                "counts": dict(counts),
                "runner_rc": summary["runner_rc"],
                "raw_runner_exit_code": int(read_member(tar, by_path[f"{prefix}/raw-runner-exit-code"][0]).strip()),
            }
            if prefix == "pytest-os-status":
                status = read_json(tar, by_path[f"{prefix}/os-wait-status.json"][0])
                item["os_wait_returncode"] = status["os_wait_returncode"]
                item["runner_reported_exit_code"] = status["runner_reported_exit_code"]
                item["independent_os_status"] = status["independent_os_status"]
                item["fingerprint"] = read_json(tar, by_path[f"{prefix}/session-fingerprint.json"][0])
            result["pytest"][prefix] = item
        result["preserved_failures"] = read_json(tar, by_path["provenance.json"][0])["preserved_failures"] if "preserved_failures" in read_json(tar, by_path["provenance.json"][0]) else [
            "NO_WIDE route-control failures remain in the prior evidence archive",
            "preflight-missing failures remain in the prior evidence archive",
            "decode remains below 80 percent",
        ]
    OUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({
        "inventory": result["inventory"],
        "references": result["references"],
        "arms": {arm: {key: value for key, value in data.items() if key != "rows"} for arm, data in result["arms"].items()},
        "unique_arm_payload_hashes": result["unique_arm_payload_hashes"],
        "pytest": result["pytest"],
        "verdict": result["verdict"],
    }, indent=2))


if __name__ == "__main__":
    main()

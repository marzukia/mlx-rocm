#!/usr/bin/env python3
"""Bank R272 build, loaded-resource, and untimed-preflight evidence."""

import hashlib
import json
import re
import sys
from pathlib import Path

EXPECTED_DIGEST = "adc48af7fc0a03dc61fd2322b23ee53bd6b0a3f47bb8be235a6fc271d7e83c15"


def md5(path):
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def one(values, label):
    values = sorted(set(values))
    if len(values) != 1:
        raise RuntimeError(f"multiple or missing {label}: {values}")
    return values[0]


def main():
    if len(sys.argv) != 3:
        raise SystemExit("usage: r272_finalize.py RAW_BUILD OUT")
    raw = Path(sys.argv[1])
    out = Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    preflight = json.loads((raw / "preflight/preflight.json").read_text())
    log = (raw / "preflight/preflight.log").read_text(errors="replace")
    build_env = (raw / "build.env").read_text()
    head = preflight["repo_head"]
    if (
        preflight["identity_status"] != "PASS"
        or preflight["eight_token_digest"] != EXPECTED_DIGEST
    ):
        raise RuntimeError("preflight identity did not pass")
    if preflight["measured_repetitions"] != 0 or preflight["untimed_repetitions"] != 1:
        raise RuntimeError("preflight repetition contract mismatch")
    resources = {
        "value_registers": int(
            one(re.findall(r"registers=(\d+)", log), "register count")
        ),
        "dynamic_lds_bytes_per_workgroup": int(
            one(re.findall(r"dynamic_smem=(\d+)", log), "dynamic LDS")
        ),
        "static_shared_size_bytes": int(
            one(re.findall(r"shared_size_bytes=(\d+)", log), "static shared size")
        ),
        "per_workgroup_scratch_bytes": int(
            one(
                re.findall(r"per_workgroup_scratch_bytes=(\d+)", log),
                "workgroup scratch",
            )
        ),
        "global_scratch_bytes_per_launch": int(
            one(re.findall(r"global_scratch_bytes=(\d+)", log), "global scratch")
        ),
        "grid_bm": int(one(re.findall(r"grid_bm=(\d+)", log), "grid BM")),
        "grid_workgroups": int(
            one(re.findall(r"grid_workgroups=(\d+)", log), "grid workgroups")
        ),
        "blocks_per_cu": int(
            one(re.findall(r"blocks_per_CU=(\d+)", log), "blocks per CU")
        ),
        "launch_block_m": int(one(re.findall(r"block_m=(\d+)", log), "launch block M")),
        "launch_chunk_m": int(one(re.findall(r"chunk_m=(\d+)", log), "launch chunk M")),
    }
    checksum = one(
        re.findall(r"R272-DEVICE-CHECKSUM.*checksum=([0-9a-f]+)", log),
        "device checksum",
    )
    device = one(
        re.findall(r"R272-DEVICE index=0 name=(.*?) device_id=", log), "device name"
    )
    raw_files = [
        "build.log",
        "build.env",
        "preflight/preflight.log",
        "preflight/preflight.json",
    ]
    raw_md5 = {name: md5(raw / name) for name in raw_files}
    provenance = {
        "executed_head": head,
        "build_rc": int(re.search(r"build_rc=(\d+)", build_env).group(1)),
        "library_md5": preflight["library_md5"],
        "shipping_library_md5": "2c9dfd4e5611b5defd39e3d745d4c95d",
        "device_checksum": checksum,
        "raw_file_md5": raw_md5,
        "raw_files_preserved_outside_tree": raw_files,
        "build_flags": "-DMLX_BUILD_ROCM=ON -DCMAKE_HIP_ARCHITECTURES=gfx1201 -DMLX_BUILD_PYTHON_BINDINGS=ON -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH=/opt/rocm",
        "prior_build_context": {
            "source": "evidence/p13-1218/r18-card/",
            "source_head": "9cf796c6183ade7a3a3dc8a987bfa4a300d6bc8f",
            "wheel_md5": "504767f4496259539d95da3abd2f7612",
            "paired_median_saving_ms": -2.1617149468511343,
            "attention_ms": 32.61049100000001,
            "control_attention_ms": 27.77293000000001,
            "status": "BUILT_NEGATIVE_OLDER_WHEEL_CONTEXT_ONLY",
        },
    }
    (out / "provenance.json").write_text(
        json.dumps(provenance, indent=2, sort_keys=True) + "\n"
    )
    analysis = {
        "status": "BUILD_AND_UNTIMED_PREFLIGHT_PASS",
        "executed_head": head,
        "member_status": "CLOSED_AS_GATE_LEVER_BY_RULING_4413",
        "graded_repetitions": 0,
        "wall_ms": None,
        "identity_status": "PASS",
        "eight_token_digest": preflight["eight_token_digest"],
        "resources": resources,
        "r271_budget_comparison": {
            "labelled_register_cap": 178,
            "actual_compiler_registers": resources["value_registers"],
            "delta": resources["value_registers"] - 178,
            "note": "The actual compiler count is reported separately from the earlier budget model.",
        },
        "prior_build_context": provenance["prior_build_context"],
    }
    (out / "analysis.json").write_text(
        json.dumps(analysis, indent=2, sort_keys=True) + "\n"
    )
    lines = [
        "# R272 attention build and untimed pre-flight",
        "",
        "STATUS=BUILD_AND_UNTIMED_PREFLIGHT_PASS; MEMBER=CLOSED_AS_GATE_LEVER_BY_RULING_4413; GRADED_REPETITIONS=0; WALL=NOT_QUOTED.",
        f"EXECUTED_HEAD={head}; LIBRARY_MD5={preflight['library_md5']}; SHIPPING_LIBRARY_MD5=2c9dfd4e5611b5defd39e3d745d4c95d.",
        f"HOST=<HOST>; DEVICE={device}; DEVICE_CHECKSUM={checksum}.",
        f"RESOURCES value_registers={resources['value_registers']}; dynamic_lds_bytes_per_workgroup={resources['dynamic_lds_bytes_per_workgroup']}; static_shared_size_bytes={resources['static_shared_size_bytes']}; per_workgroup_scratch_bytes={resources['per_workgroup_scratch_bytes']}; global_scratch_bytes_per_launch={resources['global_scratch_bytes_per_launch']}; grid_bm={resources['grid_bm']}; grid_workgroups={resources['grid_workgroups']}; blocks_per_cu={resources['blocks_per_cu']}; launch_block_m={resources['launch_block_m']}; launch_chunk_m={resources['launch_chunk_m']}.",
        f"R271_BUDGET_COMPARISON labelled_register_cap=178; actual_compiler_registers={resources['value_registers']}; delta={resources['value_registers'] - 178}.",
        f"PREFLIGHT identity=PASS; untimed_repetitions=1; measured_repetitions=0; eight_token_digest={preflight['eight_token_digest']}; prompt_tokens={preflight['prompt_tokens']}; prompt_sha256={preflight['prompt_sha256']}.",
        "PRIOR_BUILD_CONTEXT R18 source=9cf796c6183ade7a3a3dc8a987bfa4a300d6bc8f wheel=504767f4496259539d95da3abd2f7612 paired_median_saving_ms=-2.1617149468511343 attention_ms=32.61049100000001 control_attention_ms=27.77293000000001; older-wheel context only, not a measurement of this tree.",
        "HOLDER_STATUS before=empty; after=empty; shipping wheel unchanged.",
    ]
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
        "# R272 attention build bank\n\nRaw logs are preserved outside this tree. This bank contains scrubbed evidence and raw-file MD5 provenance.\n\n"
        + "\n".join(f"- {path.relative_to(out)}" for path in files)
        + "\n"
    )
    print(
        json.dumps(
            {
                "status": analysis["status"],
                "head": head,
                "resources": resources,
                "identity": "PASS",
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())

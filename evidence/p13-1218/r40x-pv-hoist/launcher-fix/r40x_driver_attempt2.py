#!/usr/bin/env python3
"""R40x: one build, 11-case bitwise gate, route gate, then two capped wall rounds."""

import fcntl
import hashlib
import importlib.util
import json
import os
import signal
import statistics
import subprocess
import sys
import time
import traceback
from pathlib import Path

HOME = Path("<HOME>")
OUT = HOME / "r40x-pv-hoist-attempt2-session"
REPO = HOME / "r40x-pv-hoist"
PR_REPO = HOME / "r72-pr-control-20261222"
TARGET = HOME / "r40x-pv-hoist-target"
PR_TARGET = HOME / "r72-pr-target-20261221"
BUILD = HOME / "r40x-pv-hoist-build"
VENV = HOME / ".venvs/mlx-rocm-p13"
PY = VENV / "bin/python"
PYROOT = VENV / "lib/python3.14/site-packages"
TOOLS = HOME / "r40x-pv-hoist-tools"
PROBE = TOOLS / "r40x_probe.py"
SWEEP = TOOLS / "r40x_sweep.py"
COMPARE = TOOLS / "r40x_sweep_compare.py"
OCC_PROBE = TOOLS / "r40x_occupancy_probe"
OCC_SYMBOL = "_ZN3mlx4core4rocm22kernel_sdpa_flash_wmmaI12hip_bfloat16Lb1ELi128ELi64ELi64EEEvPKT_S6_S6_PS4_PfS8_NS1_12FAWmmaParamsE"
UV = HOME / ".local/bin/uv"
MODEL = HOME / "models/Phi-4-mini-instruct-q8full"
PROMPT = HOME / "r141-phi4-attempt3/phi4-prompt.json"
PR_HEAD = "ff7bb2589018cc079e375d65d5d44e89dc19fffc"
CANDIDATE_HEAD = "56856892078cb30c565cda49a132222479f40e09"
PR_WHEEL_MD5 = "637ff91e27b1ed966bec41335bd6e674"
ATTEMPT1_WHEEL_MD5 = "01fc70ed03dabca54b333821ebd0f839"
FLASH = "mlx/backend/rocm/flash_attention_wmma.hip"
QMM = "mlx/backend/rocm/quantized/qmm.hip"
CAP_S = 420
SCOPE_LABEL = "ONE_INSTANCE_P_AND_V_FRAGMENT_LOAD_REORDER_FOR_LATENCY_HIDING"
START_EPOCH = int(time.time())
START_ISO = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(START_EPOCH))
FAILED = 0
CAP_STOPPED = 0
CANDIDATE_MD5 = "NOT_BUILT"
BITWISE_PASS = "NOT_RUN"
BITWISE_FAIL = "NOT_RUN"
ROUTE_PASS = "NOT_RUN"
WALL_FAILED = False
WALL_ATTEMPTED = False
PHASE = "PREFLIGHT"
LOCK_HANDLE = None
OCCUPANCY_CACHE = {}

os.environ["R40_HOME"] = str(HOME)
spec = importlib.util.spec_from_file_location(
    "r40x_base", TOOLS / "r40x_driver_base.py"
)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
for name, value in {
    "OUT": OUT,
    "REPO": REPO,
    "PR_REPO": PR_REPO,
    "TARGET": TARGET,
    "PR_TARGET": PR_TARGET,
    "BUILD": BUILD,
    "VENV": VENV,
    "PY": PY,
    "PYROOT": PYROOT,
    "PROBE": PROBE,
    "UV": UV,
    "MODEL": MODEL,
    "PROMPT": PROMPT,
    "PR_HEAD": PR_HEAD,
    "CANDIDATE_HEAD": CANDIDATE_HEAD,
    "REPAIR_SOURCE": PR_HEAD,
    "RESTORE_HEAD": PR_HEAD,
    "PR_WHEEL_MD5": PR_WHEEL_MD5,
    "CAP_S": CAP_S,
    "LABEL": "R40X",
    "START_EPOCH": START_EPOCH,
    "START_ISO": START_ISO,
    "FAILED": 0,
    "CAP_STOPPED": 0,
    "CANDIDATE_MD5": "NOT_BUILT",
    "LOCK_HANDLE": None,
}.items():
    setattr(m, name, value)
for directory in (OUT, OUT / "logs", OUT / "results"):
    directory.mkdir(parents=True, exist_ok=True)
m.DRIVER_LOG = OUT / "logs/driver.log"
m.BASE_ENV = m.base_env()


def log(message):
    m.log(message)


def remaining():
    return m.remaining()


def git_head(repo):
    return subprocess.check_output(
        ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True
    ).strip()


def preflight():
    if git_head(REPO) != CANDIDATE_HEAD:
        raise RuntimeError(f"candidate head mismatch: {git_head(REPO)}")
    parent = subprocess.check_output(
        ["git", "-C", str(REPO), "rev-parse", "HEAD^"], text=True
    ).strip()
    if parent != PR_HEAD:
        raise RuntimeError(f"candidate parent mismatch: {parent}")
    if git_head(PR_REPO) != PR_HEAD:
        raise RuntimeError(f"PR head mismatch: {git_head(PR_REPO)}")
    if subprocess.check_output(
        ["git", "-C", str(REPO), "status", "--porcelain"], text=True
    ).strip():
        raise RuntimeError("candidate worktree is not clean")
    names = subprocess.check_output(
        [
            "git",
            "-C",
            str(REPO),
            "diff",
            "--name-only",
            PR_HEAD,
            "HEAD",
            "--",
            "mlx/",
            "python/",
        ],
        text=True,
    ).splitlines()
    if names != [FLASH]:
        raise RuntimeError(f"unexpected product diff: {names}")
    if m.git_blob(REPO, "HEAD", QMM) != m.git_blob(PR_REPO, PR_HEAD, QMM):
        raise RuntimeError("QMM differs from PR tip")
    presence_counts = {}
    for symbol in ("register_score", "Q_CHUNKS", "RETILE_LAYOUT"):
        grep = subprocess.run(
            ["grep", "-c", symbol, str(REPO / FLASH)],
            text=True,
            capture_output=True,
            check=False,
        )
        count = int(grep.stdout.strip() or "0")
        presence_counts[symbol] = count
        if count != 0:
            raise RuntimeError(f"{symbol} presence gate failed: {count}")
    register_count = presence_counts["register_score"]
    pr_library = PR_TARGET / "mlx/lib/libmlx.so"
    pr_md5 = m.md5(pr_library)
    if pr_md5 != PR_WHEEL_MD5:
        raise RuntimeError(f"PR wheel mismatch: {pr_md5}")
    required = [PY, PROBE, SWEEP, COMPARE, UV, MODEL, PROMPT, pr_library]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise RuntimeError(f"missing preflight inputs: {missing}")
    payload = {
        "candidate_head": CANDIDATE_HEAD,
        "parent_head": parent,
        "pr_head": PR_HEAD,
        "product_diff": names,
        "qmm_matches_pr": True,
        "register_score_count": register_count,
        "presence_counts": presence_counts,
        "scope_label": SCOPE_LABEL,
        "family_ceiling_not_arm_target": True,
        "pr_wheel_md5": pr_md5,
        "tmpdir": "/var/tmp",
        "tmpdir_root_filesystem": not os.path.ismount("/var/tmp"),
        "fa_profile": "OFF",
        "status": "PASS",
    }
    (OUT / "results/base-presence.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n"
    )
    log("R40X-BASE-PRESENCE PASS " + json.dumps(payload, sort_keys=True))


def build_candidate():
    global FAILED, CAP_STOPPED, CANDIDATE_MD5, PHASE
    PHASE = "BUILD"
    library = TARGET / "mlx/lib/libmlx.so"
    installed_md5 = m.md5(library) if library.exists() else "MISSING"
    log(f"R40X-INSTALLED-LIB-MD5 path={library} md5={installed_md5} source=file")
    if installed_md5 == ATTEMPT1_WHEEL_MD5:
        CANDIDATE_MD5 = installed_md5
        m.CANDIDATE_MD5 = installed_md5
        symbols = sum(
            "rocm" in line
            for line in subprocess.check_output(
                ["nm", "-D", str(library)], text=True
            ).splitlines()
        )
        prior_configure = HOME / "r40x-pv-hoist-session/logs/configure.log"
        configure = (
            prior_configure.read_text(errors="replace")
            if prior_configure.exists()
            else ""
        )
        cmake_line = next(
            (
                line
                for line in configure.splitlines()
                if "Build files have been written to:" in line
            ),
            "",
        )
        rocm_line = next(
            (
                line
                for line in configure.splitlines()
                if "ROCm backend using" in line or "ROCm WMMA support: ON" in line
            ),
            "",
        )
        gates = {
            "build_rc": 0,
            "build_skipped": True,
            "cmake_configure_line": cmake_line,
            "rocm_enabled_assertion": rocm_line,
            "rocm_symbol_count": symbols,
            "candidate_wheel_md5": installed_md5,
            "installed_library_md5": installed_md5,
            "md5_proof": "installed_file",
            "configure_proof_source": str(prior_configure),
            "source_head": git_head(REPO),
            "parent_head": subprocess.check_output(
                ["git", "-C", str(REPO), "rev-parse", "HEAD^"], text=True
            ).strip(),
            "tmpdir": "/var/tmp",
            "tmpdir_root_filesystem": not os.path.ismount("/var/tmp"),
        }
        gates["status"] = "PASS" if cmake_line and rocm_line and symbols > 0 else "FAIL"
        (OUT / "results/build.env").write_text(
            f"build_rc=0\nbuild_skipped=True\nlibrary={library}\nlibrary_md5={installed_md5}\n"
            f"rocm_symbol_count={symbols}\nsource_head={git_head(REPO)}\n"
            f"base_pr_head={PR_HEAD}\nrestore_head={PR_HEAD}\nrepair_source={PR_HEAD}\n"
        )
        (OUT / "results/build-gates.json").write_text(
            json.dumps(gates, indent=2, sort_keys=True) + "\n"
        )
        (OUT / "results/installed-wheel.json").write_text(
            json.dumps(
                {
                    "status": gates["status"],
                    "md5_source": "installed_file",
                    "library": str(library),
                    "md5": installed_md5,
                    "rocm_symbol_count": symbols,
                    "source_head": git_head(REPO),
                },
                indent=2,
                sort_keys=True,
            )
            + "\n"
        )
        (OUT / "logs/build.log").write_text(
            f"R40X-BUILD-SKIP installed_md5={installed_md5} proof=file\n"
        )
        PHASE = "POST_BUILD"
        log(
            "R40X-BUILD-SKIP "
            + json.dumps(
                {"installed_md5": installed_md5, "proof": "installed_file"},
                sort_keys=True,
            )
        )
        log(
            "R40X-BUILD-GATES "
            + gates["status"]
            + " "
            + json.dumps(gates, sort_keys=True)
        )
        return 0 if gates["status"] == "PASS" else 2
    if installed_md5 != "MISSING":
        raise RuntimeError(f"installed wheel mismatch: {installed_md5}")
    rc = m.build_candidate()
    FAILED = m.FAILED
    CAP_STOPPED = m.CAP_STOPPED
    CANDIDATE_MD5 = m.CANDIDATE_MD5
    if rc != 0:
        return rc
    configure = (OUT / "logs/configure.log").read_text(errors="replace")
    cmake_line = next(
        (
            line
            for line in configure.splitlines()
            if "Build files have been written to:" in line
        ),
        "",
    )
    rocm_line = next(
        (
            line
            for line in configure.splitlines()
            if "ROCm backend using" in line or "ROCm WMMA support: ON" in line
        ),
        "",
    )
    library = TARGET / "mlx/lib/libmlx.so"
    symbols = 0
    if library.exists():
        symbols = sum(
            "rocm" in line
            for line in subprocess.check_output(
                ["nm", "-D", str(library)], text=True
            ).splitlines()
        )
    gates = {
        "build_rc": rc,
        "cmake_configure_line": cmake_line,
        "rocm_enabled_assertion": rocm_line,
        "rocm_symbol_count": symbols,
        "candidate_wheel_md5": CANDIDATE_MD5,
        "source_head": git_head(REPO),
        "parent_head": subprocess.check_output(
            ["git", "-C", str(REPO), "rev-parse", "HEAD^"], text=True
        ).strip(),
        "tmpdir": "/var/tmp",
        "tmpdir_root_filesystem": not os.path.ismount("/var/tmp"),
    }
    gates["status"] = (
        "PASS"
        if cmake_line and rocm_line and symbols > 0 and CANDIDATE_MD5 != "MISSING"
        else "FAIL"
    )
    (OUT / "results/build-gates.json").write_text(
        json.dumps(gates, indent=2, sort_keys=True) + "\n"
    )
    if gates["status"] != "PASS":
        FAILED += 1
        log("R40X-BUILD-GATES FAIL " + json.dumps(gates, sort_keys=True))
        return 2
    PHASE = "POST_BUILD"
    log("R40X-BUILD-GATES PASS " + json.dumps(gates, sort_keys=True))
    return 0


def wheel_capability(library, flag):
    return flag.encode() in Path(library).read_bytes()


def run_process_with_capability(
    command, env, logfile, cwd, timeout_s, header, expected, inert=False
):
    logfile.parent.mkdir(parents=True, exist_ok=True)
    timeout_s = max(1, int(timeout_s))
    with logfile.open("a") as handle:
        handle.write(header)
        actual = {key: env[key] for key in env if key.startswith("MLX_ROCM_")}
        if inert:
            handle.write("MLX_ROCM_VARS=INERT_FLAG\nASSERTION=INERT_FLAG\n")
        else:
            matches = actual == expected
            handle.write(
                f"MLX_ROCM_VARS={'EMPTY' if not actual else ('EXPECTED_FLAGS' if matches else 'UNEXPECTED_FLAGS')}\n"
            )
            handle.write("ASSERTION=" + ("PASS" if matches else "FAIL_VOID") + "\n")
        handle.write(
            "DEFAULT_ROUTE="
            + ("no" if env.get("MLX_ROCM_PV_HOIST") == "1" else "yes")
            + "\n"
        )
        for key in sorted(actual):
            handle.write(f"{key}={actual[key]}\n")
        handle.flush()
        try:
            proc = subprocess.run(
                ["timeout", str(timeout_s)] + [str(value) for value in command],
                cwd=str(cwd),
                env=env,
                stdout=handle,
                stderr=subprocess.STDOUT,
                timeout=timeout_s + 5,
                check=False,
            )
            return proc.returncode
        except subprocess.TimeoutExpired:
            handle.write("R40X-PROCESS-TIMEOUT\n")
            return 124


def run_sweep():
    global FAILED, CAP_STOPPED, BITWISE_PASS, BITWISE_FAIL, ROUTE_PASS, PHASE
    PHASE = "SWEEP"
    root = OUT / "sweep"
    root.mkdir(parents=True, exist_ok=True)
    env_records = {}
    for label, repo, target, wheel in (
        ("board", PR_REPO, PR_TARGET, PR_WHEEL_MD5),
        ("candidate", REPO, TARGET, CANDIDATE_MD5),
    ):
        left = remaining()
        if left <= 0:
            CAP_STOPPED = 1
            FAILED += 1
            return False
        out = root / label
        out.mkdir(parents=True, exist_ok=True)
        capability = wheel_capability(
            Path(target) / "mlx/lib/libmlx.so", "MLX_ROCM_PV_HOIST"
        )
        env = m.BASE_ENV.copy()
        env.update(
            {
                "PYTHONPATH": f"{target}:{PYROOT}",
                "R116_EXPECTED_SO_MD5": wheel,
                "ROCR_VISIBLE_DEVICES": "0",
            }
        )
        if capability:
            env["MLX_ROCM_PV_HOIST"] = "1"
        wanted = {"MLX_ROCM_PV_HOIST": "1"} if capability else {}
        actual = {key: env[key] for key in env if key.startswith("MLX_ROCM_")}
        inert = not capability
        env_records[label] = {
            "wheel_reads_flag": capability,
            "capability_source": "wheel_binary_flag_presence",
            "expected_mlx_rocm_vars": wanted,
            "actual_mlx_rocm_vars": actual,
            "inert_flag": inert,
        }
        (root / f"{label}-env.json").write_text(
            json.dumps(env_records[label], indent=2, sort_keys=True) + "\n"
        )
        header = f"R40X-SWEEP-ENV arm={label} wheel_md5={wheel} cases=11 flag=MLX_ROCM_PV_HOIST=1\n"
        rc = run_process_with_capability(
            [PY, SWEEP, out],
            env,
            root / f"{label}.log",
            repo,
            left,
            header,
            wanted,
            inert,
        )
        (root / f"{label}.rc").write_text(f"{rc}\n")
        if rc != 0:
            FAILED += 1
            if rc == 124:
                CAP_STOPPED = 1
            log(f"R40X-SWEEP-FAIL arm={label} rc={rc}")
            return False
    analysis_path = root / "analysis.json"
    rc = m.run_process(
        [PY, COMPARE, root / "board", root / "candidate", analysis_path],
        m.BASE_ENV,
        root / "compare.log",
        REPO,
        remaining(),
    )
    if rc != 0 or not analysis_path.exists():
        FAILED += 1
        log(f"R40X-SWEEP-COMPARE-FAIL rc={rc}")
        return False
    analysis = json.loads(analysis_path.read_text())
    cases = analysis.get("cases", [])
    BITWISE_PASS = sum(
        bool((case.get("difference") or {}).get("bitwise_equal")) for case in cases
    )
    BITWISE_FAIL = len(cases) - BITWISE_PASS
    candidate_log = (root / "candidate.log").read_text(errors="replace")
    board_log = (root / "board.log").read_text(errors="replace")
    candidate_marker = "[r40x-pv-hoist]" in candidate_log
    board_marker = "[r40x-pv-hoist]" in board_log
    ROUTE_PASS = (
        BITWISE_PASS == 11
        and len(cases) == 11
        and candidate_marker
        and not board_marker
    )
    gate = {
        "status": "PASS" if ROUTE_PASS else "FAIL",
        "bitwise_pass": BITWISE_PASS,
        "bitwise_fail": BITWISE_FAIL,
        "cases": len(cases),
        "same_wheel": analysis.get("same_wheel"),
        "all_input_digests_match": analysis.get("all_input_digests_match"),
        "candidate_route_marker": candidate_marker,
        "board_route_marker": board_marker,
        "bad_case_proven": candidate_marker and not board_marker,
        "env_capability": env_records,
        "board_inert_flag": env_records["board"]["inert_flag"],
        "analysis": str(analysis_path),
    }
    (OUT / "results/bitwise-gate.json").write_text(
        json.dumps(gate, indent=2, sort_keys=True) + "\n"
    )
    log("R40X-BITWISE-ROUTE-GATE " + json.dumps(gate, sort_keys=True))
    if not ROUTE_PASS:
        FAILED += 1
    return ROUTE_PASS


def inspect_arm_env(env, target, wheel, route):
    code = r"""
import hashlib, json, os, sys
from pathlib import Path
import numpy
import mlx.core as mx

def md5(path):
    h = hashlib.md5()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()
core = Path(mx.__file__).resolve()
library = core.parent / 'lib' / 'libmlx.so'
flag = 'MLX_ROCM_PV_HOIST'
capability = flag.encode() in library.read_bytes()
print(json.dumps({'venv': sys.prefix, 'numpy_version': numpy.__version__, 'numpy_path': str(Path(numpy.__file__).resolve()), 'numpy_md5': md5(numpy.__file__), 'mlx_core_path': str(core), 'mlx_core_md5': md5(core), 'libmlx_so_path': str(library), 'libmlx_so_md5': md5(library), 'wheel_reads_flag': capability}))
"""
    try:
        output = subprocess.check_output(
            [PY, "-c", code], env=env, text=True, timeout=30
        )
        payload = json.loads(output.strip().splitlines()[-1])
    except Exception as exc:  # noqa: BLE001
        return {"status": "FAIL_VOID", "error": f"{type(exc).__name__}: {exc}"}
    actual = {key: env[key] for key in env if key.startswith("MLX_ROCM_")}
    capability = bool(payload.get("wheel_reads_flag"))
    wanted = {"MLX_ROCM_PV_HOIST": "1"} if capability and route == "flag" else {}
    inert = not capability
    if inert:
        assertion = "INERT_FLAG"
    elif actual != wanted or payload.get("libmlx_so_md5") != wheel:
        assertion = "FAIL_VOID"
    else:
        assertion = "PASS"
    payload.update(
        {
            "target": str(target),
            "expected_wheel_md5": wheel,
            "wheel_reads_flag": capability,
            "capability_source": "wheel_binary_flag_presence",
            "capability_derived_expected": wanted,
            "expected_mlx_rocm_vars": wanted,
            "actual_mlx_rocm_vars": actual,
            "inert_flag": inert,
            "assertion": assertion,
        }
    )
    payload["status"] = assertion
    return payload


def occupancy_for(key, target, wheel):
    if key in OCCUPANCY_CACHE:
        return OCCUPANCY_CACHE[key]
    library = Path(target) / "mlx/lib/libmlx.so"
    root = OUT / "occupancy"
    root.mkdir(parents=True, exist_ok=True)
    record = {
        "arm": key,
        "target": str(target),
        "expected_wheel_md5": wheel,
        "status": "FAIL_VOID",
        "dynamic_smem_bytes": 32768,
    }
    try:
        actual = m.md5(library)
        record["installed_library_md5"] = actual
        record["wheel_md5"] = actual
        record["template_instantiation"] = OCC_SYMBOL
        if actual != wheel:
            raise RuntimeError(f"installed wheel mismatch: {actual} != {wheel}")
        fatbin = root / f"{key}-fatbin.bin"
        copied = subprocess.run(
            ["objcopy", "--dump-section", f".hip_fatbin={fatbin}", str(library)],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=30,
            check=False,
        )
        record["objcopy_rc"] = copied.returncode
        if copied.returncode != 0:
            raise RuntimeError(f"objcopy failed: {copied.stdout}")
        log_path = root / f"{key}.log"
        env = os.environ.copy()
        env["LD_LIBRARY_PATH"] = (
            f"{library.parent}:/opt/rocm/lib:/opt/rocm/lib64:"
            + env.get("LD_LIBRARY_PATH", "")
        )
        with log_path.open("w") as handle:
            proc = subprocess.run(
                [str(OCC_PROBE), str(library), "32768", str(fatbin), OCC_SYMBOL],
                env=env,
                stdout=handle,
                stderr=subprocess.STDOUT,
                timeout=30,
                check=False,
            )
        raw = log_path.read_text(errors="replace")
        attributes = [
            line for line in raw.splitlines() if line.startswith("KERNEL_ATTRIBUTES ")
        ]
        occupancy_lines = [
            line for line in raw.splitlines() if line.startswith("OCCUPANCY ")
        ]
        record.update(
            {
                "raw_log": str(log_path),
                "raw": raw,
                "probe_rc": proc.returncode,
                "kernel_attributes": attributes,
                "occupancy": occupancy_lines,
                "traffic_model": [
                    line
                    for line in raw.splitlines()
                    if line.startswith("TRAFFIC_MODEL ")
                ],
                "global_load_store_counters": "NOT_EXPOSED",
                "status": (
                    "PASS"
                    if proc.returncode == 0 and attributes and occupancy_lines
                    else "FAIL_VOID"
                ),
            }
        )
    except Exception as exc:  # noqa: BLE001
        record["error"] = f"{type(exc).__name__}: {exc}"
        record["status"] = "FAIL_VOID"
    (root / f"{key}.json").write_text(
        json.dumps(record, indent=2, sort_keys=True) + "\n"
    )
    OCCUPANCY_CACHE[key] = record
    return record


def run_arm(label, repo, target, wheel, route):
    global FAILED, CAP_STOPPED
    left = remaining()
    if left <= 0:
        CAP_STOPPED = 1
        FAILED += 1
        return 124
    root = OUT / "arms" / label
    raw = root / "raw"
    results = root / "results"
    raw.mkdir(parents=True, exist_ok=True)
    results.mkdir(parents=True, exist_ok=True)
    env = m.BASE_ENV.copy()
    env.update(
        {
            "PYTHONPATH": f"{target}:{PYROOT}",
            "R89_PYROOT": str(PYROOT),
            "R70_REPO": str(repo),
            "R70_EXPECTED_SO_MD5": wheel,
            "R70_BINARY_SOURCE": f"R40X_{label}",
            "R70_REQUIRE_RESIDENCY": "1",
            "R70_REPS": "10",
            "R70_OUTPUT_GATE": "1",
            "R70_ENGINE_CHANGE": "R40X_PV_HOIST" if repo == REPO else "NONE",
            "R140_PROMPT_JSON": str(PROMPT),
            "R141_PROMPT_JSON": str(PROMPT),
        }
    )
    capability = wheel_capability(
        Path(target) / "mlx/lib/libmlx.so", "MLX_ROCM_PV_HOIST"
    )
    if route == "flag" and capability:
        env["MLX_ROCM_PV_HOIST"] = "1"
    env_record = inspect_arm_env(env, target, wheel, route)
    (results / "arm-env.json").write_text(
        json.dumps(env_record, indent=2, sort_keys=True) + "\n"
    )
    if env_record.get("status") not in ("PASS", "INERT_FLAG"):
        (results / "phi4-mini.rc").write_text("1\n")
        FAILED += 1
        log(
            f"R40X-ARM-ENV-FAIL arm={label} record={json.dumps(env_record, sort_keys=True)}"
        )
        return 1
    occupancy_key = "board" if repo == PR_REPO else "candidate"
    occupancy = occupancy_for(occupancy_key, target, wheel)
    (results / "occupancy.json").write_text(
        json.dumps(occupancy, indent=2, sort_keys=True) + "\n"
    )
    if occupancy["status"] != "PASS":
        (results / "phi4-mini.rc").write_text("1\n")
        FAILED += 1
        log(
            f"R40X-OCCUPANCY-FAIL arm={label} record={json.dumps(occupancy, sort_keys=True)}"
        )
        return 1
    with (root / "phi4-mini.log").open("a") as handle:
        handle.write(occupancy.get("raw", ""))
    header = f"R40X-ARM-ENV arm={label} repo={repo} target={target} wheel_md5={wheel} route={route} prompt_tokens=978\n"
    rc = run_process_with_capability(
        [PY, PROBE, "phi4-mini", MODEL, raw, "unprofiled"],
        env,
        root / "phi4-mini.log",
        repo,
        left,
        header,
        env_record["capability_derived_expected"],
        env_record["inert_flag"],
    )
    (results / "phi4-mini.rc").write_text(f"{rc}\n")
    produced = raw / "phi4-mini-unprofiled.json"
    output_fail = False
    if produced.exists():
        (results / "phi4-mini.json").write_bytes(produced.read_bytes())
        try:
            payload = json.loads(produced.read_text())
            output_fail = not m.output_gate_pass(payload)
            steady = payload.get("steady") or {}
            gate = payload.get("output_gate") or {}
            log(
                "R40X-ARM-RESULT "
                + json.dumps(
                    {
                        "arm": label,
                        "rc": rc,
                        "valid": payload.get("valid"),
                        "complete": payload.get("complete"),
                        "steady_n": steady.get("n"),
                        "median_ms": steady.get("median_ms"),
                        "stream_sha": gate.get("stream_sha"),
                        "logits_sha256": gate.get("logits_sha256"),
                        "output_gate_pass": not output_fail,
                    },
                    sort_keys=True,
                )
            )
        except Exception as exc:  # noqa: BLE001
            output_fail = True
            log(f"R40X-ARM-PARSE-FAIL arm={label} error={exc}")
    else:
        output_fail = True
    if rc != 0 or output_fail:
        FAILED += 1
    if rc == 124:
        CAP_STOPPED = 1
    log(f"R40X-ARM-DONE arm={label} rc={rc} output_gate_fail={output_fail}")
    return rc if rc != 0 else (2 if output_fail else 0)


def screened_median(payload):
    steady = payload.get("steady") or {}
    walls = steady.get("walls_ms") or []
    kept = [value for value in walls if value is not None and value <= 200]
    return (statistics.median(kept) if kept else None, len(walls) - len(kept))


def analyze():
    global PHASE
    PHASE = "ANALYZE"
    arm_names = ["board", "candidate-off", "candidate-on"]
    arms = {}
    counter_keys = (
        "hits",
        "inserts",
        "evictions",
        "cache_peak",
        "cap",
        "effective_cap",
        "resident_entries",
        "resident_bytes",
        "active_after_bytes",
        "peak_after_bytes",
        "allocator_cache_after_bytes",
    )
    for round_name in ("r1", "r2"):
        for name in arm_names:
            label = f"{round_name}-{name}"
            path = OUT / "arms" / label / "results/phi4-mini.json"
            rc_path = OUT / "arms" / label / "results/phi4-mini.rc"
            if not path.exists():
                arms[label] = {
                    "present": False,
                    "output_gate_pass": False,
                    "rc": (
                        int(rc_path.read_text().strip()) if rc_path.exists() else None
                    ),
                }
                continue
            payload = json.loads(path.read_text())
            steady = payload.get("steady") or {}
            gate = payload.get("output_gate") or {}
            reps = payload.get("reps", [])
            median, excluded = screened_median(payload)
            arms[label] = {
                "present": True,
                "valid": payload.get("valid"),
                "complete": payload.get("complete"),
                "rc": int(rc_path.read_text().strip()) if rc_path.exists() else None,
                "raw_median_ms": steady.get("median_ms"),
                "screened_median_ms": median,
                "excluded_over_200_count": excluded,
                "steady_n": steady.get("n"),
                "stream_sha": gate.get("stream_sha"),
                "logits_sha256": gate.get("logits_sha256"),
                "generated_token_ids": gate.get("generated_token_ids"),
                "top1_value": gate.get("top1_value"),
                "top1_minus_top10_margin": gate.get("top1_minus_top10_margin"),
                "output_gate_pass": m.output_gate_pass(payload),
                "wheel_md5": payload.get("wheel_so_md5"),
                "repo_head": payload.get("repo_head"),
                "hits": sum(
                    (rep.get("hits") or 0) for rep in reps if not rep.get("cold")
                ),
                "inserts": sum(
                    (rep.get("inserts") or 0) for rep in reps if not rep.get("cold")
                ),
                "evictions": sum(
                    (rep.get("evictions") or 0) for rep in reps if not rep.get("cold")
                ),
                "churn_counters": [
                    {key: rep.get(key) for key in counter_keys} for rep in reps
                ],
                "state_labels": {
                    "engine_change": (payload.get("scope") or {}).get("engine_change"),
                    "stream_stable": payload.get("stream_stable"),
                    "counter_layout_valid": payload.get("counter_layout_valid"),
                    "active_after_bytes": [
                        rep.get("active_after_bytes") for rep in reps
                    ],
                    "peak_after_bytes": [rep.get("peak_after_bytes") for rep in reps],
                    "allocator_cache_after_bytes": [
                        rep.get("allocator_cache_after_bytes") for rep in reps
                    ],
                },
            }
    bands = {}
    cross_medians = {}
    for name in arm_names:
        values = [
            arms.get(f"{round_name}-{name}", {}).get("screened_median_ms")
            for round_name in ("r1", "r2")
        ]
        values = [value for value in values if value is not None]
        cross_medians[name] = statistics.median(values) if values else None
        bands[name] = {
            "round_medians_ms": values,
            "cross_round_median_ms": cross_medians[name],
            "band_ms": max(values) - min(values) if len(values) == 2 else None,
        }
    face_wall = cross_medians.get("board")
    candidate_band = bands.get("candidate-on", {}).get("band_ms")
    default_band = bands.get("candidate-off", {}).get("band_ms")
    band_ratio = (
        candidate_band / face_wall if candidate_band is not None and face_wall else None
    )
    default_band_ratio = (
        default_band / face_wall if default_band is not None and face_wall else None
    )
    instrument_finding = band_ratio is not None and band_ratio > 0.25
    default_instrument_finding = (
        default_band_ratio is not None and default_band_ratio > 0.25
    )
    comparisons = {}
    for label, left, right in (
        ("primary_board_minus_candidate_on_ms", "board", "candidate-on"),
        (
            "flag_effect_candidate_off_minus_candidate_on_ms",
            "candidate-off",
            "candidate-on",
        ),
        ("default_route_cost_candidate_off_minus_board_ms", "candidate-off", "board"),
    ):
        gains = []
        for round_name in ("r1", "r2"):
            a = arms.get(f"{round_name}-{left}", {}).get("screened_median_ms")
            b = arms.get(f"{round_name}-{right}", {}).get("screened_median_ms")
            if a is not None and b is not None:
                gains.append(a - b)
        comparisons[label] = {
            "round_gains_ms": gains,
            "median_gain_ms": statistics.median(gains) if gains else None,
        }
    primary = comparisons["primary_board_minus_candidate_on_ms"]["median_gain_ms"]
    default_cost = comparisons["default_route_cost_candidate_off_minus_board_ms"][
        "median_gain_ms"
    ]
    all_valid = (
        all(
            arm.get("present")
            and arm.get("valid")
            and arm.get("complete")
            and arm.get("rc") == 0
            for arm in arms.values()
        )
        and len(arms) == 6
    )
    all_outputs = (
        all(arm.get("output_gate_pass") for arm in arms.values()) and len(arms) == 6
    )
    band_gate = (
        primary is not None
        and candidate_band is not None
        and not instrument_finding
        and primary > 3 * candidate_band
    )
    default_route_c3 = (
        default_cost is not None
        and default_band is not None
        and default_cost > 3 * default_band
    )
    if CAP_STOPPED or WALL_FAILED or (WALL_ATTEMPTED and not all_valid):
        status = "R40X_ARM_OR_CAP_FAIL"
    elif BITWISE_PASS != 11 or not ROUTE_PASS:
        status = "R40X_BITWISE_OR_ROUTE_FAIL"
    elif not all_outputs:
        status = "R40X_OUTPUT_GATE_FAIL"
    elif instrument_finding or default_instrument_finding:
        status = "R40X_INSTRUMENT_FINDING"
    elif default_route_c3:
        status = "R40X_DEFAULT_ROUTE_C3_FINDING"
    elif primary is None or primary < 12:
        status = "R40X_UNDER_12"
    elif not band_gate:
        status = "R40X_BAND_GATE_FAIL"
    else:
        status = "R40X_LIVE_ROUTE"
    live = status == "R40X_LIVE_ROUTE"
    result = {
        "status": status,
        "cap_s": CAP_S,
        "cap_stopped": CAP_STOPPED,
        "machine_acts": 8,
        "expected_wall_session": "5-6 minutes",
        "shape": "graded_978_token",
        "steady_n": 9,
        "decode": "FROZEN",
        "scope_label": SCOPE_LABEL,
        "family_ceiling_not_arm_target": True,
        "arm_set_per_round": arm_names,
        "bitwise_gate": {
            "pass": BITWISE_PASS,
            "fail": BITWISE_FAIL,
            "route_pass": ROUTE_PASS,
        },
        "arms": arms,
        "bands": bands,
        "comparisons_ms": comparisons,
        "candidate_band_ms": candidate_band,
        "default_route_band_ms": default_band,
        "face_wall_ms": face_wall,
        "band_ratio_to_face_wall": band_ratio,
        "default_route_band_ratio_to_face_wall": default_band_ratio,
        "instrument_finding": instrument_finding or default_instrument_finding,
        "default_route_cost_ms": default_cost,
        "default_route_c3_finding": default_route_c3,
        "band_gate_pass": band_gate,
        "bar_12_ms_met": primary is not None and primary >= 12,
        "all_arms_valid": all_valid,
        "all_output_gates_pass": all_outputs,
        "stack_live_candidate": live,
        "minimum_gain_ms": 12,
        "candidate_wheel_md5": CANDIDATE_MD5,
        "pr_wheel_md5": PR_WHEEL_MD5,
        "candidate_source_head": CANDIDATE_HEAD,
        "pr_source_head": PR_HEAD,
        "occupancy": OCCUPANCY_CACHE,
    }
    (OUT / "results/analysis.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n"
    )
    lines = [
        "DESIGN_STAGE_BIT_EXACTNESS_DECLARATION=FIRST: score-math reassociation requires pinned token ids, pinned stream, pinned logits, identical top-10 values, and all-11 bitwise cases before identity or wall arms; no build is authorised by this read.",
        "# R40x terminal",
        "",
        f"STATUS={status} STACK_LIVE_CANDIDATE={live} BITWISE_PASS={BITWISE_PASS} BITWISE_FAIL={BITWISE_FAIL} ROUTE_PASS={ROUTE_PASS}",
        f"SCOPE_LABEL={SCOPE_LABEL}; FAMILY_CEILING_NOT_ARM_TARGET=True; MACHINE_ACTS=8; WALL_SESSION_CAP_S={CAP_S}",
        f"PRIMARY_GAIN_MS={primary} DEFAULT_ROUTE_COST_MS={default_cost} DEFAULT_ROUTE_C3_FINDING={default_route_c3}",
        f"CANDIDATE_CROSS_ROUND_BAND_MS={candidate_band} BAND_GATE_PASS={band_gate} INSTRUMENT_FINDING={instrument_finding or default_instrument_finding}",
        f"ALL_ARMS_VALID={all_valid} ALL_OUTPUT_GATES_PASS={all_outputs} DECODE=FROZEN",
        "OCCUPANCY=" + json.dumps(OCCUPANCY_CACHE, sort_keys=True),
        "ARMS=" + json.dumps(arms, sort_keys=True),
        "COMPARISONS=" + json.dumps(comparisons, sort_keys=True),
        "ASSERTIONS: one build; bitwise 11/11 and route gate before wall; three arms per round reversed; one arm per process; no percentage in this terminal.",
        "",
    ]
    (OUT / "terminal.md").write_text("\n".join(lines))
    log(
        "R40X-ANALYSIS "
        + json.dumps(
            {
                "status": status,
                "primary_gain_ms": primary,
                "default_route_cost_ms": default_cost,
                "default_route_c3_finding": default_route_c3,
                "band_gate_pass": band_gate,
                "instrument_finding": instrument_finding or default_instrument_finding,
            },
            sort_keys=True,
        )
    )


def run_walls():
    global WALL_FAILED, PHASE, WALL_ATTEMPTED
    WALL_ATTEMPTED = True
    PHASE = "WALL"
    round_one = [
        ("board", PR_REPO, PR_TARGET, PR_WHEEL_MD5, "flag"),
        ("candidate-off", REPO, TARGET, CANDIDATE_MD5, "off"),
        ("candidate-on", REPO, TARGET, CANDIDATE_MD5, "flag"),
    ]
    for round_name, arms in (("r1", round_one), ("r2", list(reversed(round_one)))):
        for name, repo, target, wheel, route in arms:
            rc = run_arm(f"{round_name}-{name}", repo, target, wheel, route)
            if rc != 0:
                WALL_FAILED = True
                log(f"R40X-WALL-STOP round={round_name} arm={name} rc={rc}")
                return False
    return True


def write_manifests():
    metadata = {"MANIFEST.md", "MD5SUMS", "FILE-COUNT.txt"}
    payload = [p for p in OUT.rglob("*") if p.is_file() and p.name not in metadata]
    rows = [
        f"{hashlib.md5(p.read_bytes()).hexdigest()}  {p.relative_to(OUT)}"
        for p in sorted(payload)
    ]
    (OUT / "MD5SUMS").write_text("\n".join(rows) + "\n")
    (OUT / "MANIFEST.md").write_text(
        "# R40x evidence manifest\n\n" + "\n".join(rows) + "\n"
    )
    (OUT / "FILE-COUNT.txt").write_text("pending\n")
    count = len([p for p in OUT.rglob("*") if p.is_file()])
    (OUT / "FILE-COUNT.txt").write_text(
        f"{count} files including FILE-COUNT.txt, MANIFEST.md, and MD5SUMS\n"
    )


def gate_build_md5():
    path = OUT / "results/build.env"
    if not path.exists():
        return CANDIDATE_MD5
    values = {}
    for line in path.read_text(errors="replace").splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            values[key] = value
    if values.get("build_rc") == "0":
        candidate = values.get("library_md5", "NOT_BUILT")
        if candidate not in ("", "MISSING", "NOT_BUILT"):
            return candidate
    return CANDIDATE_MD5


def effective_phase():
    if PHASE != "BUILD":
        return PHASE
    path = OUT / "results/build.env"
    if path.exists():
        values = {}
        for line in path.read_text(errors="replace").splitlines():
            if "=" in line:
                key, value = line.split("=", 1)
                values[key] = value
        if (
            values.get("build_rc") == "0"
            and values.get("library_md5") not in ("", "MISSING", "NOT_BUILT", None)
            and values.get("rocm_symbol_count", "0") != "0"
        ):
            return "POST_BUILD"
    return PHASE


def finish(rc):
    done_epoch = int(time.time())
    done_iso = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(done_epoch))
    elapsed = done_epoch - START_EPOCH
    session_md5 = gate_build_md5()
    phase = effective_phase()
    (OUT / "results/session.env").write_text(
        f"start_iso={START_ISO}\nstart_epoch={START_EPOCH}\ndone_iso={done_iso}\ndone_epoch={done_epoch}\n"
        f"elapsed_s={elapsed}\nfailed={FAILED}\nrc={rc}\ncap_s={CAP_S}\ncap_stopped={CAP_STOPPED}\n"
        f"candidate_wheel_md5={session_md5}\npr_wheel_md5={PR_WHEEL_MD5}\n"
        f"candidate_source_head={CANDIDATE_HEAD}\npr_source_head={PR_HEAD}\n"
        f"bitwise_pass={BITWISE_PASS}\nbitwise_fail={BITWISE_FAIL}\nroute_pass={ROUTE_PASS}\n"
        f"phase={phase}\ndecode=FROZEN\n"
    )
    if not (OUT / "terminal.md").exists():
        (OUT / "terminal.md").write_text(
            f"# R40x terminal\n\nSTATUS=R40X_{phase}_FAIL; CANDIDATE_WHEEL_MD5={session_md5}; BITWISE={BITWISE_PASS}; ROUTE={ROUTE_PASS}; GPU=GATED; DECODE=FROZEN.\nELAPSED_S={elapsed} CAP_S={CAP_S} CAP_STOPPED={CAP_STOPPED} FAILED={FAILED} RC={rc}\n"
        )
    with (OUT / "terminal.md").open("a") as handle:
        handle.write(
            f"ELAPSED_S={elapsed} CAP_S={CAP_S} CAP_STOPPED={CAP_STOPPED} FAILED={FAILED} RC={rc}\n"
        )
    write_manifests()
    log(
        f"R40X-SESSION-DONE iso={done_iso} elapsed_s={elapsed} rc={rc} failed={FAILED} cap_stopped={CAP_STOPPED}"
    )


def main():
    global FAILED
    if (OUT / "results/session.env").exists():
        raise RuntimeError("prior R40x session output present")
    preflight()
    LOCK_HANDLE = (HOME / "gpu.lock.1").open("a")
    try:
        fcntl.flock(LOCK_HANDLE, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise RuntimeError("GPU lock held")
    LOCK_HANDLE.write("r40x-pv-hoist\n")
    LOCK_HANDLE.flush()
    log(
        f"R40X-START iso={START_ISO} cap_s={CAP_S} candidate={CANDIDATE_HEAD} pr={PR_HEAD}"
    )
    build_rc = build_candidate()
    if build_rc != 0:
        FAILED += 1
        return FAILED
    if not run_sweep():
        analyze()
        return FAILED
    run_walls()
    analyze()
    return FAILED


if __name__ == "__main__":
    signal.signal(
        signal.SIGTERM,
        lambda signum, frame: (_ for _ in ()).throw(RuntimeError(f"signal {signum}")),
    )
    signal.signal(
        signal.SIGINT,
        lambda signum, frame: (_ for _ in ()).throw(RuntimeError(f"signal {signum}")),
    )
    rc = 1
    try:
        rc = main()
    except Exception as exc:  # noqa: BLE001
        FAILED += 1
        tb = traceback.format_exc()
        (OUT / "traceback.txt").write_text(tb)
        log(f"R40X-EXCEPTION {type(exc).__name__}: {exc}")
        log(tb)
        frames = [
            line.strip() for line in tb.splitlines() if line.strip().startswith("File ")
        ]
        last_frame = frames[-1] if frames else "NO_FRAME"
        log(f"R40X-EXCEPTION-LAST-FRAME {last_frame}")
        rc = 1
    finally:
        finish(rc)
        if LOCK_HANDLE is not None:
            LOCK_HANDLE.close()
    sys.exit(rc)

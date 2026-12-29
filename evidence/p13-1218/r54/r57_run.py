#!/usr/bin/env python3
"""R57 three fresh mistral processes with per-process allocation dry runs."""

import fcntl
import hashlib
import os
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

EXPECTED_SO = "7f741814096164ab1883328c11882965"
ATTEMPT_BOUND = 90
MAX_ATTEMPTS = 4
REQUIRED_PROCESSES = 3


def md5_file(path):
    digest = hashlib.md5()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def stamp():
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def main():
    required = ("R57_REPO", "R57_PY", "R57_SO", "R57_PROMPT", "R57_MODEL", "GPU_LOCK")
    for name in required:
        if not os.environ.get(name):
            raise RuntimeError(f"{name} required")
    repo = Path(os.environ["R57_REPO"]).resolve()
    python = os.environ["R57_PY"]
    so = Path(os.environ["R57_SO"])
    prompt = Path(os.environ["R57_PROMPT"])
    model = os.environ["R57_MODEL"]
    if md5_file(so) != EXPECTED_SO:
        raise RuntimeError("R57 wheel MD5 mismatch")
    probe = repo / "evidence/p13-1218/r54/r54_probe.py"
    analyzer = repo / "evidence/p13-1218/r54/r57_analyze.py"
    root = Path(os.environ.get("R57_ROOT", f"/var/tmp/r57-{os.getpid()}"))
    root.mkdir(parents=True, exist_ok=True)
    session_path = root / "session.log"
    with open(os.environ["GPU_LOCK"], "a+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            session_path.write_text("R57-LOCK-HELD\n")
            return 4
        session_path.write_text(
            f"R57-START {stamp()} bound_s={ATTEMPT_BOUND} max_attempts={MAX_ATTEMPTS} repo={repo}\n"
            f"R57-PROBE-MD5 {md5_file(probe)}\n"
            f"R57-ANALYZE-MD5 {md5_file(analyzer)}\n"
            f"R57-WHEEL-SO-MD5 {md5_file(so)}\n"
            f"R57-PROMPT-MD5 {md5_file(prompt)}\n"
        )
        started = time.monotonic()
        arm_rc = 0
        completed = 0
        for index in range(1, MAX_ATTEMPTS + 1):
            if completed >= REQUIRED_PROCESSES:
                break
            directory = root / f"process-{index}"
            raw = directory / "raw"
            raw.mkdir(parents=True, exist_ok=True)
            process_start = time.monotonic()
            with (directory / "session.log").open("w") as process_session:
                process_session.write(f"R57-PROCESS-START {stamp()} process={index}\n")
            base_env = os.environ.copy()
            base_env.update(
                {
                    "R54_REPO": str(repo),
                    "R54_WALL_GATE_MODE": "record_only",
                    "HF_HUB_OFFLINE": "1",
                    "TRANSFORMERS_OFFLINE": "1",
                    "PYTHONDONTWRITEBYTECODE": "1",
                    "TMPDIR": "/var/tmp",
                    "XDG_CACHE_HOME": str(directory / "cache"),
                }
            )
            dry_env = base_env.copy()
            dry_env.update(
                {"R54_DRY_RUN": "1", "R54_DRY_ALLOCATION_BYTES": "117440512"}
            )
            remaining = max(1, int(ATTEMPT_BOUND - (time.monotonic() - process_start)))
            dry_command = [
                "timeout",
                str(remaining),
                python,
                str(probe),
                "mistral-7b",
                model,
                str(raw),
                "unprofiled",
            ]
            with (directory / "dry.log").open("w") as log:
                dry_rc = subprocess.run(
                    dry_command,
                    env=dry_env,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    check=False,
                ).returncode
            (directory / "dry.rc").write_text(f"{dry_rc}\n")
            with (directory / "session.log").open("a") as process_session:
                process_session.write(f"R57-DRY-DONE {stamp()} rc={dry_rc}\n")
            if dry_rc != 0:
                arm_rc = dry_rc
                break
            remaining = max(1, int(ATTEMPT_BOUND - (time.monotonic() - process_start)))
            actual_env = base_env.copy()
            actual_env.pop("R54_DRY_RUN", None)
            actual_command = [
                "timeout",
                str(remaining),
                python,
                str(probe),
                "mistral-7b",
                model,
                str(raw),
                "unprofiled",
            ]
            with (directory / "unprofiled.log").open("w") as log:
                actual_rc = subprocess.run(
                    actual_command,
                    env=actual_env,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    check=False,
                ).returncode
            (directory / "unprofiled.rc").write_text(f"{actual_rc}\n")
            with (directory / "session.log").open("a") as process_session:
                process_session.write(
                    f"R57-PROCESS-DONE {stamp()} rc={actual_rc} elapsed_s={time.monotonic() - process_start:.3f}\n"
                )
            if actual_rc != 0:
                arm_rc = actual_rc
                break
            completed += 1
        with session_path.open("a") as session:
            session.write(
                f"R57-PROCESSES-DONE {stamp()} completed={completed} rc={arm_rc}\n"
            )
        analyze_rc = 0
        with (root / "analyze.log").open("w") as log:
            analyze_rc = subprocess.run(
                [python, str(analyzer), str(root), str(repo), str(so), str(prompt)],
                stdout=log,
                stderr=subprocess.STDOUT,
                check=False,
            ).returncode
        with session_path.open("a") as session:
            session.write(f"R57-ANALYZE-DONE {stamp()} rc={analyze_rc}\n")
        rc = arm_rc if arm_rc != 0 else analyze_rc
        with session_path.open("a") as session:
            session.write(
                f"R57-DONE {stamp()} rc={rc} elapsed_s={time.monotonic() - started:.3f}\n"
            )
        print(f"R57-LATEST {root} RC={rc} COMPLETED={completed}")
        return rc


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:  # noqa: BLE001
        print(f"R57-ERROR {type(exc).__name__}: {str(exc)[:500]}", file=sys.stderr)
        sys.exit(1)

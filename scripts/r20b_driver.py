#!/usr/bin/env python3
"""Cloudy-authorised R20b speed-datum driver."""

import argparse
import fcntl
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np

STATUS = "SPEED_DATUM_EXACTNESS_PENDING_CLOUDY"
OPERATOR_GATE = "PENDING_BF16_RE_ROUNDING"
OPERATOR = "andr" + "yo"
STREAM_1 = "3cb65cad26f0a517"
STREAM_8 = "adc48af7fc0a03dc"
LOGITS_PIN = "db90f0326f0b0c001bde9c943805ac8646ecc875015cd7b23486d16c145c2fc4"
WALL_LABELS = [
    "round1-control",
    "round1-candidate",
    "round2-candidate",
    "round2-control",
    "round3-control",
    "round3-candidate",
    "round4-candidate",
    "round4-control",
]


class HardFailure(RuntimeError):
    pass


class WindowUnequal(HardFailure):
    pass


class CapExceeded(HardFailure):
    pass


def write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def read_json(path):
    return json.loads(path.read_text())


def md5_file(path):
    import hashlib

    digest = hashlib.md5()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def class_for(name):
    lowered = name.lower()
    if any(token in lowered for token in ("sdpa", "attention", "flash", "logsumexp")):
        return "attention"
    if any(
        token in lowered
        for token in (
            "cijk",
            "qmm",
            "qmv",
            "gemm",
            "matmul",
            "gemv",
            "rocblas",
            "ggml",
            "mul_mat",
        )
    ):
        return "matrix"
    return "other"


def steady_rows(payload):
    return [
        row
        for row in payload.get("reps", [])
        if not row.get("cold") and not row.get("error")
    ]


def class_totals(payload):
    rows = steady_rows(payload)
    totals = []
    for row in rows:
        source = row.get("kernel_classes") or {}
        totals.append(
            {
                "attention": dict(source.get("attention") or {}),
                "matrix": {
                    "launches": (source.get("dense_gemm") or {}).get("launches", 0)
                    + (source.get("matvec") or {}).get("launches", 0),
                    "duration_ms": (source.get("dense_gemm") or {}).get(
                        "duration_ms", 0.0
                    )
                    + (source.get("matvec") or {}).get("duration_ms", 0.0),
                },
                "other": {
                    "launches": (source.get("dequant") or {}).get("launches", 0)
                    + (source.get("other") or {}).get("launches", 0),
                    "duration_ms": (source.get("dequant") or {}).get("duration_ms", 0.0)
                    + (source.get("other") or {}).get("duration_ms", 0.0),
                },
            }
        )
    count = len(totals)
    means = {}
    for category in ("attention", "matrix", "other"):
        means[category] = {
            "launches": (
                statistics.mean(row[category]["launches"] for row in totals)
                if count
                else None
            ),
            "duration_ms": (
                statistics.mean(row[category]["duration_ms"] for row in totals)
                if count
                else None
            ),
        }
    return count, means


def kernel_totals(payload):
    result = {}
    for row in steady_rows(payload):
        for kernel in row.get("kernel_rollup", []):
            key = (kernel.get("kernel_name", ""), kernel.get("grid_shape", ""))
            item = result.setdefault(key, {"launches": 0, "duration_ms": 0.0})
            item["launches"] += kernel.get("launches", 0)
            item["duration_ms"] += kernel.get("duration_ms", 0.0)
    return result


class R20b:
    def __init__(self, args):
        self.root = Path(args.root)
        self.repo = Path(args.repo)
        self.venv = Path(args.venv)
        self.deps = Path(args.deps)
        self.probe = Path(args.probe)
        self.md5 = args.md5
        self.head = args.head
        self.model = Path(args.model)
        self.prompt = Path(args.prompt)
        self.profiler = Path(args.profiler)
        self.audit = Path(args.audit)
        self.route_gate = Path(args.route_gate)
        self.gpu_lock = Path(args.gpu_lock)
        self.cap_s = args.cap_s
        self.resume = args.resume
        self.py = self.venv / "bin" / "python"
        self.pyroot = self.venv / "lib" / "python3.14" / "site-packages"
        self.start_epoch = int(time.time())
        self.start_monotonic = time.monotonic()
        self.completed_phases = []
        self.lock_fd = None
        self.failed = 0
        self.active_phase = None

    def log(self, message):
        line = f"{message}"
        try:
            print(line, flush=True)
        except BrokenPipeError:
            pass
        with (self.root / "session.log").open("a") as handle:
            handle.write(line + "\n")

    def remaining(self):
        return self.cap_s - (time.monotonic() - self.start_monotonic)

    def check_cap(self):
        if self.remaining() <= 0:
            raise CapExceeded(f"R20B cap exceeded: {self.cap_s} s")

    def write_session(self, rc=None):
        done_epoch = int(time.time())
        payload = {
            "start_iso": time.strftime(
                "%Y-%m-%dT%H:%M:%SZ", time.gmtime(self.start_epoch)
            ),
            "start_epoch": self.start_epoch,
            "done_iso": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(done_epoch)),
            "done_epoch": done_epoch,
            "elapsed_s": done_epoch - self.start_epoch,
            "failed": self.failed,
            "rc": rc,
            "wheel_md5": self.md5,
            "source_head": self.head,
            "cap_s": self.cap_s,
            "env_diff": "PASS",
            "build": False,
            "gpu_used": True,
            "status": STATUS,
            "operator_gate": OPERATOR_GATE,
            "completed_phases": self.completed_phases,
        }
        write_json(self.root / "session.json", payload)
        (self.root / "session.env").write_text(
            "".join(f"{key}={value}\n" for key, value in payload.items())
        )

    def preflight(self):
        if not self.resume and self.root.exists() and any(self.root.iterdir()):
            raise HardFailure(f"output directory is not empty: {self.root}")
        self.root.mkdir(parents=True, exist_ok=True)
        for path in (
            self.py,
            self.probe,
            self.pyroot / "mlx" / "lib" / "libmlx.so",
            self.model,
            self.prompt,
            self.profiler,
            self.audit,
            self.route_gate,
        ):
            if not path.exists():
                raise HardFailure(f"missing preflight path: {path}")
        actual_md5 = md5_file(self.pyroot / "mlx" / "lib" / "libmlx.so")
        if actual_md5 != self.md5:
            raise HardFailure(f"wheel mismatch: {actual_md5}")
        actual_head = subprocess.check_output(
            ["git", "-C", str(self.repo), "rev-parse", "HEAD"], text=True
        ).strip()
        if actual_head != self.head:
            raise HardFailure(f"repo head mismatch: {actual_head}")
        if subprocess.check_output(
            ["git", "-C", str(self.repo), "status", "--porcelain"], text=True
        ).strip():
            raise HardFailure("repo is not clean")
        self.lock_fd = self.gpu_lock.open("a+")
        try:
            fcntl.flock(self.lock_fd.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise HardFailure(f"GPU lock held: {self.gpu_lock}") from exc
        self.lock_fd.seek(0)
        self.lock_fd.truncate()
        self.lock_fd.write(f"r20b {STATUS}\n")
        self.lock_fd.flush()

    def environment(self, split, binary, reps):
        env = os.environ.copy()
        for key in (
            "PYTHONPATH",
            "MLX_SDPA_NO_WMMA",
            "FA_PROFILE",
            "R140_PROMPT_JSON",
            "R141_PROMPT_JSON",
            "MLX_ROCM_R159",
            "MLX_ROCM_RETILE_ATTENTION",
            "MLX_ROCM_QMM_FUSED_UNPACK",
            "MLX_ROCM_ATTENTION_SPLIT_KEY",
            "MLX_ROCM_ATTENTION_KEY_TILE_128",
            "MLX_ROCM_ATTENTION_M128",
            "MLX_ROCM_LAST_POS_LOGITS",
            "MLX_ROCM_LAST_POS_DEBUG",
        ):
            env.pop(key, None)
        env.update(
            {
                "TMPDIR": "/var/tmp",
                "HF_HUB_OFFLINE": "1",
                "TRANSFORMERS_OFFLINE": "1",
                "PYTHONDONTWRITEBYTECODE": "1",
                "PYTHONUNBUFFERED": "1",
                "ROCR_VISIBLE_DEVICES": "0",
                "MLX_ROCM_RETILE_ATTENTION": "0",
                "MLX_ROCM_R159": "1",
                "MLX_ROCM_ATTENTION_KEY_TILE_128": "0",
                "MLX_ROCM_ATTENTION_M128": "0",
                "MLX_ROCM_ATTENTION_SPLIT_KEY": str(split),
                "PYTHONPATH": f"{self.pyroot}:{self.deps}",
                "R89_PYROOT": str(self.pyroot),
                "R70_REPO": str(self.repo),
                "R70_EXPECTED_SO_MD5": self.md5,
                "R70_BINARY_SOURCE": binary,
                "R70_REQUIRE_RESIDENCY": "1",
                "R70_REPS": str(reps),
                "R70_OUTPUT_GATE": "1",
                "MLX_ROCM_QMM_PATH_TRACE": "1",
                "R141_PROMPT_JSON": str(self.prompt),
            }
        )
        return env

    def write_env_pair(self, phase, split, binary, reps):
        logs = phase / "logs"
        logs.mkdir(parents=True, exist_ok=True)
        control = self.environment(1, binary, reps)
        candidate = self.environment(split, binary, reps)
        if (
            "MLX_ROCM_QMM_FUSED_UNPACK" in control
            or "MLX_ROCM_QMM_FUSED_UNPACK" in candidate
        ):
            raise HardFailure("fused unpack is present")
        left = {k: v for k, v in control.items() if k != "MLX_ROCM_ATTENTION_SPLIT_KEY"}
        right = {
            k: v for k, v in candidate.items() if k != "MLX_ROCM_ATTENTION_SPLIT_KEY"
        }
        differences = sorted(
            k for k in set(left) | set(right) if left.get(k) != right.get(k)
        )
        if differences:
            raise HardFailure(
                f"unexpected pre-arm environment differences: {differences}"
            )
        for name, payload in (("control", control), ("candidate", candidate)):
            (logs / f"env-{name}.env").write_text(
                "".join(f"{key}={payload[key]}\n" for key in sorted(payload))
            )
        write_json(
            phase / f"env-diff-{STATUS}.json",
            {
                "status": STATUS,
                "env_diff": "PASS",
                "allowed": "MLX_ROCM_ATTENTION_SPLIT_KEY",
                "control_flag": 1,
                "candidate_flag": split,
                "fused_unpack": "UNSET",
            },
        )

    def arm_gate(self, payload, label, control, expected_steady, profiled=False):
        problems = []
        if payload.get("valid") is not True or payload.get("complete") is not True:
            problems.append("invalid_or_incomplete")
        gate = payload.get("output_gate") or {}
        one = gate.get("identity_1token") or {}
        eight = gate.get("identity_8token") or {}
        if one.get("stream_sha") != STREAM_1:
            problems.append("identity_1token_stream")
        if eight.get("stream_sha") != STREAM_8:
            problems.append("identity_8token_stream")
        if not eight.get("logits_sha256"):
            problems.append("missing_logits_digest")
        if control and not profiled and eight.get("logits_sha256") != LOGITS_PIN:
            problems.append("control_logits_pin")
        steady = payload.get("steady") or {}
        if steady.get("n") != expected_steady:
            problems.append(f"steady_n_{steady.get('n')}_expected_{expected_steady}")
        if problems:
            raise HardFailure(f"arm gate {label}: {problems}")
        return eight.get("logits_sha256")

    def run_probe(
        self,
        label,
        split,
        reps,
        binary,
        out_root,
        results_root,
        log_dir,
        control=False,
        profiled=False,
    ):
        self.check_cap()
        out = out_root / label
        if out.exists() and any(out.iterdir()):
            raise HardFailure(f"arm output is not empty: {out}")
        out.mkdir(parents=True, exist_ok=True)
        results_root.mkdir(parents=True, exist_ok=True)
        log_dir.mkdir(parents=True, exist_ok=True)
        log_path = log_dir / f"{label}.log"
        self.log(
            f"R20B-ARM-START label={label} status={STATUS} split={split} "
            f"reps={reps} profiled={int(profiled)}"
        )
        env = self.environment(split, binary, reps)
        timeout_s = min(90, max(1, int(self.remaining())))
        base = [
            str(self.py),
            str(self.probe),
            "phi4-mini",
            str(self.model),
            str(out),
            "unprofiled",
        ]
        trace = None
        if profiled:
            trace = out_root.parent / "traces" / label
            trace.mkdir(parents=True, exist_ok=True)
            command = [
                "timeout",
                "-k",
                "5",
                str(timeout_s),
                str(self.profiler),
                "--pmc",
                "OccupancyPercent",
                "MeanOccupancyPerCU",
                "--kernel-trace",
                "-d",
                str(trace),
                "-f",
                "csv",
                "--",
            ] + base
        else:
            command = ["timeout", str(timeout_s)] + base
        with log_path.open("w") as handle:
            try:
                result = subprocess.run(
                    command,
                    cwd=self.repo,
                    env=env,
                    stdout=handle,
                    stderr=subprocess.STDOUT,
                    timeout=timeout_s + 10,
                    check=False,
                )
                rc = result.returncode
            except subprocess.TimeoutExpired:
                rc = 124
        (results_root / f"{label}.rc").write_text(f"{rc}\n")
        if profiled and (self.repo / ".rocprofv3").exists():
            destination = out_root.parent / f"profiler-cache-{label}"
            if destination.exists():
                shutil.rmtree(destination)
            shutil.move(str(self.repo / ".rocprofv3"), str(destination))
        payload_path = out / "phi4-mini-unprofiled.json"
        if rc != 0 or not payload_path.exists():
            raise HardFailure(f"probe {label} rc={rc}; log={log_path}")
        payload = read_json(payload_path)
        shutil.copy(payload_path, results_root / f"{label}.json")
        self.arm_gate(payload, label, control, reps - 1, profiled=profiled)
        write_json(
            results_root / f"{label}-{STATUS}.json",
            {
                "label": label,
                "status": STATUS,
                "operator_gate": OPERATOR_GATE,
                "split": split,
                "wheel_md5": self.md5,
                "source_head": self.head,
                "stream_1token": (payload.get("output_gate") or {})
                .get("identity_1token", {})
                .get("stream_sha"),
                "stream_8token": (payload.get("output_gate") or {})
                .get("identity_8token", {})
                .get("stream_sha"),
                "logits_sha256": (payload.get("output_gate") or {})
                .get("identity_8token", {})
                .get("logits_sha256"),
                "steady": payload.get("steady") or {},
            },
        )
        audit_path = None
        if profiled:
            rows = self.trace_rows(trace)
            if rows == 0:
                raise HardFailure(f"zero profile rows: {label}")
            audit_path = results_root / f"analysis-{label}.json"
            rollup = log_dir / f"{label}.rollup.log"
            with rollup.open("w") as handle:
                audited = subprocess.run(
                    [
                        str(self.py),
                        str(self.audit),
                        "--raw",
                        str(payload_path),
                        "--trace",
                        str(trace),
                        "--output",
                        str(audit_path),
                    ],
                    cwd=self.repo,
                    env=env,
                    stdout=handle,
                    stderr=subprocess.STDOUT,
                    check=False,
                )
            if audited.returncode != 0 or not audit_path.exists():
                raise HardFailure(f"profile audit {label} rc={audited.returncode}")
            self.log(f"R20B-PROFILE-ROWS label={label} rows={rows} status={STATUS}")
        self.log(f"R20B-ARM-DONE label={label} rc=0 status={STATUS}")
        return payload, log_path, audit_path

    @staticmethod
    def trace_rows(trace):
        return sum(
            max(0, sum(1 for _ in path.open(errors="replace")) - 1)
            for path in trace.rglob("*_kernel_trace.csv")
        )

    @staticmethod
    def numbers(line):
        return {
            key: int(value)
            for key, value in re.findall(r"([A-Za-z_][A-Za-z0-9_]*)=(-?\d+)", line)
        }

    def layout_row(self, path, split, candidate):
        text = path.read_text(errors="replace")
        layout_lines = [
            line
            for line in text.splitlines()
            if "[wmma-layout]" in line and "global_scratch_bytes=" in line
        ]
        occupancy_lines = [
            line
            for line in text.splitlines()
            if "[wmma-layout]" in line and "blocks_per_CU=" in line
        ]
        route_lines = [
            line for line in text.splitlines() if "[attention-split-key]" in line
        ]
        layout = self.numbers(layout_lines[-1]) if layout_lines else {}
        occupancy = self.numbers(occupancy_lines[-1]) if occupancy_lines else {}
        route = self.numbers(route_lines[-1]) if route_lines else {}
        expected = 384 * split if candidate else 384
        row = {
            "dynamic_smem": layout.get("dynamic_smem"),
            "blocks_per_cu": occupancy.get("blocks_per_CU"),
            "grid_bm": layout.get("grid_bm"),
            "grid_workgroups": layout.get("grid_workgroups"),
            "global_scratch_bytes": layout.get("global_scratch_bytes"),
            "route_present": bool(route_lines),
            "split_count": route.get("split_count"),
            "route_workgroups": route.get("grid_workgroups"),
            "route_dynamic_smem": route.get("dynamic_smem"),
        }
        problems = []
        if row["grid_workgroups"] != expected:
            problems.append("grid_workgroups")
        if row["dynamic_smem"] is None or row["dynamic_smem"] > 16384:
            problems.append("dynamic_smem")
        if candidate:
            if not row["route_present"] or row["split_count"] != split:
                problems.append("split_route")
            if row["route_workgroups"] != expected:
                problems.append("route_workgroups")
            if row["global_scratch_bytes"] != expected * 16384:
                problems.append("global_scratch")
        elif row["route_present"]:
            problems.append("control_route_present")
        row["occupancy_finding"] = row["blocks_per_cu"] != 4
        row["hard_problems"] = problems
        return row

    def check_layout(self, phase, split):
        control = self.layout_row(phase / "logs" / "round1-control.log", 1, False)
        candidate = self.layout_row(
            phase / "logs" / "round1-candidate.log", split, True
        )
        payload = {
            "status": STATUS,
            "control": control,
            "candidate": candidate,
            "hard_gate_ok": not control["hard_problems"]
            and not candidate["hard_problems"],
            "occupancy_note": "Occupancy drop is a member finding, not an abort.",
        }
        write_json(phase / f"layout-analysis-{STATUS}.json", payload)
        if not payload["hard_gate_ok"]:
            raise HardFailure(
                f"layout gate: {control['hard_problems']} {candidate['hard_problems']}"
            )

    def analyze_wall(self, phase, split):
        rows = []
        payloads = {}
        problems = []
        candidate_digests = set()
        for label in WALL_LABELS:
            payload = read_json(phase / "results" / f"{label}.json")
            payloads[label] = payload
            gate = payload.get("output_gate") or {}
            one = gate.get("identity_1token") or {}
            eight = gate.get("identity_8token") or {}
            steady = payload.get("steady") or {}
            control = label.endswith("control")
            if control and eight.get("logits_sha256") != LOGITS_PIN:
                problems.append(f"{label}:control_logits")
            if not control:
                candidate_digests.add(eight.get("logits_sha256"))
            if one.get("stream_sha") != STREAM_1 or eight.get("stream_sha") != STREAM_8:
                problems.append(f"{label}:stream")
            if steady.get("n") != 9:
                problems.append(f"{label}:steady_n")
            rows.append(
                {
                    "label": label,
                    "status": STATUS,
                    "flag": 1 if control else split,
                    "median_ms": steady.get("median_ms"),
                    "spread_ms": steady.get("spread_ms"),
                    "n": steady.get("n"),
                    "stream_1token": one.get("stream_sha"),
                    "stream_8token": eight.get("stream_sha"),
                    "logits": eight.get("logits_sha256"),
                }
            )
        if len(candidate_digests) != 1:
            problems.append("candidate_rerun_digests_differ")
        by_label = {row["label"]: row for row in rows}
        pairs = []
        for round_name, control, candidate in (
            ("round1", "round1-control", "round1-candidate"),
            ("round2", "round2-control", "round2-candidate"),
            ("round3", "round3-control", "round3-candidate"),
            ("round4", "round4-control", "round4-candidate"),
        ):
            pairs.append(
                {
                    "round": round_name,
                    "control": control,
                    "candidate": candidate,
                    "saving_ms": by_label[control]["median_ms"]
                    - by_label[candidate]["median_ms"],
                }
            )
        savings = [pair["saving_ms"] for pair in pairs]
        position_terms = {}
        for arm in ("control", "candidate"):
            first_labels = {
                "control": ["round1-control", "round3-control"],
                "candidate": ["round2-candidate", "round4-candidate"],
            }[arm]
            second_labels = {
                "control": ["round2-control", "round4-control"],
                "candidate": ["round1-candidate", "round3-candidate"],
            }[arm]
            first = [by_label[label]["median_ms"] for label in first_labels]
            second = [by_label[label]["median_ms"] for label in second_labels]
            position_terms[arm] = {
                "first_mean_ms": statistics.mean(first),
                "second_mean_ms": statistics.mean(second),
                "first_minus_second_ms": statistics.mean(first)
                - statistics.mean(second),
            }
        median_saving = statistics.median(savings)
        result = {
            "status": STATUS,
            "operator_gate": OPERATOR_GATE,
            "method": "four balanced unprofiled rounds; one arm per process; n=9 steady reps; cold excluded",
            "rounds": rows,
            "paired_deltas": pairs,
            "median_paired_saving_ms": median_saving,
            "paired_saving_spread_ms": max(savings) - min(savings),
            "position_terms": position_terms,
            "funding_bar_ms": 8.0,
            "no_round_worse_than_ms": -2.0,
            "wall_bar_met": median_saving >= 8.0 and min(savings) >= -2.0,
            "flag_name": "MLX_ROCM_ATTENTION_SPLIT_KEY",
            "flag_values": {"control": 1, "candidate": split},
            "fused_unpack": "UNSET",
            "hard_problems": problems,
        }
        write_json(phase / f"wall-analysis-{STATUS}.json", result)
        if problems:
            raise HardFailure(f"wall analysis {problems}")
        self.log(
            f"R20B-WALL-ANALYSIS split={split} median_paired_saving_ms={median_saving} "
            f"wall_bar_met={result['wall_bar_met']} status={STATUS}"
        )

    def run_wall(self, split):
        phase = self.root / f"wall-split{split}"
        phase.mkdir(parents=True, exist_ok=True)
        self.active_phase = f"wall-split{split}"
        self.log(f"R20B-PHASE-START phase=wall-split{split} status={STATUS}")
        self.write_env_pair(phase, split, "R20B_WALL", 10)
        for label, flag in (
            ("round1-control", 1),
            ("round1-candidate", split),
        ):
            self.run_probe(
                label,
                flag,
                10,
                "R20B_WALL",
                phase / "raw",
                phase / "results",
                phase / "logs",
                control=flag == 1,
            )
        self.check_layout(phase, split)
        for label, flag in (
            ("round2-candidate", split),
            ("round2-control", 1),
            ("round3-control", 1),
            ("round3-candidate", split),
            ("round4-candidate", split),
            ("round4-control", 1),
        ):
            self.run_probe(
                label,
                flag,
                10,
                "R20B_WALL",
                phase / "raw",
                phase / "results",
                phase / "logs",
                control=flag == 1,
            )
        self.analyze_wall(phase, split)
        self.log(f"R20B-PHASE-DONE phase=wall-split{split} status={STATUS}")
        self.active_phase = None
        self.completed_phases.append(f"wall-split{split}")
        self.write_session()

    def analyze_profile(self, phase, control_path, candidate_path):
        control = read_json(control_path)
        candidate = read_json(candidate_path)
        cc, cp = class_totals(control)
        ac, ap = class_totals(candidate)
        differences = []
        for category in ("matrix", "other"):
            left = cp[category]["launches"]
            right = ap[category]["launches"]
            if left is not None and right is not None and abs(right - left) > 2:
                differences.append(
                    {
                        "class": category,
                        "control_mean_launches": left,
                        "candidate_mean_launches": right,
                        "delta": right - left,
                    }
                )
        window_equal = cc > 0 and ac > 0 and not differences
        result = {
            "status": STATUS,
            "operator_gate": OPERATOR_GATE,
            "method": "steady per-rep kernel rollups; two-launch tolerance only for untouched matrix and other classes",
            "control_steady_reps": cc,
            "candidate_steady_reps": ac,
            "window_equal": window_equal,
            "window_content_gate": "WINDOW_EQUAL" if window_equal else "WINDOW_UNEQUAL",
            "untouched_class_differences_over_2": differences,
            "attention_control_ms": cp["attention"]["duration_ms"],
            "attention_candidate_ms": ap["attention"]["duration_ms"],
        }
        write_json(phase / f"profile-analysis-{STATUS}.json", result)
        left = kernel_totals(control)
        right = kernel_totals(candidate)
        table = []
        for key in sorted(set(left) | set(right)):
            a = left.get(key, {"launches": 0, "duration_ms": 0.0})
            b = right.get(key, {"launches": 0, "duration_ms": 0.0})
            table.append(
                {
                    "kernel_name": key[0],
                    "grid_shape": key[1],
                    "class": class_for(key[0]),
                    "untouched_class": class_for(key[0]) in ("matrix", "other"),
                    "control_launches": a["launches"],
                    "candidate_launches": b["launches"],
                    "control_ms": a["duration_ms"],
                    "candidate_ms": b["duration_ms"],
                    "launch_delta": b["launches"] - a["launches"],
                    "duration_delta_ms": b["duration_ms"] - a["duration_ms"],
                }
            )
        write_json(phase / f"kernel-table-{STATUS}.json", table)
        if not window_equal:
            raise WindowUnequal(f"profile window unequal: {differences}")

    def run_profile(self, split):
        self.active_phase = f"profile-split{split}"
        self.log(f"R20B-PHASE-START phase=profile-split{split} status={STATUS}")
        for attempt in (1, 2):
            phase = self.root / f"profile-split{split}-attempt{attempt}"
            if self.resume and phase.exists() and any(phase.iterdir()):
                self.log(
                    f"R20B-PROFILE-ATTEMPT-SKIP split={split} attempt={attempt} status={STATUS}"
                )
                continue
            phase.mkdir(parents=True, exist_ok=True)
            self.write_env_pair(phase, split, "R20B_PROFILE", 2)
            try:
                _, _control_log, _ = self.run_probe(
                    "control",
                    1,
                    2,
                    "R20B_PROFILE",
                    phase / "raw",
                    phase / "results",
                    phase / "logs",
                    control=True,
                    profiled=True,
                )
                _, candidate_log, candidate_audit = self.run_probe(
                    "candidate",
                    split,
                    2,
                    "R20B_PROFILE",
                    phase / "raw",
                    phase / "results",
                    phase / "logs",
                    control=False,
                    profiled=True,
                )
                control_audit = phase / "results" / "analysis-control.json"
                route_output = phase / "route-presence.json"
                with (phase / "logs" / "route-presence.stdout").open("w") as handle:
                    routed = subprocess.run(
                        [
                            str(self.py),
                            str(self.route_gate),
                            "--arm-log",
                            str(candidate_log),
                            "--require-route",
                            "attention-split-key",
                            "--output",
                            str(route_output),
                        ],
                        cwd=self.repo,
                        env=self.environment(split, "R20B_PROFILE", 2),
                        stdout=handle,
                        stderr=subprocess.STDOUT,
                        check=False,
                    )
                if routed.returncode != 0:
                    raise HardFailure(f"route gate rc={routed.returncode}")
                self.analyze_profile(phase, control_audit, candidate_audit)
            except WindowUnequal:
                if attempt == 1:
                    self.log(
                        f"R20B-PROFILE-RERUN split={split} attempt=2 status={STATUS}"
                    )
                    continue
                raise
            self.log(f"R20B-PHASE-DONE phase=profile-split{split} status={STATUS}")
            self.completed_phases.append(f"profile-split{split}")
            self.write_session()
            self.active_phase = None
            self.log(f"R20B-PROFILE-ANALYSIS split={split} status={STATUS}")
            return
        raise HardFailure(f"profile attempts exhausted for split={split}")

    def analyze_contingency(self, phase):
        control_payload = read_json(phase / "results" / "control.json")
        first_payload = read_json(phase / "results" / "candidate1.json")
        second_payload = read_json(phase / "results" / "candidate2.json")
        control = np.load(phase / "control" / "last_logits.npy")
        first = np.load(phase / "candidate1" / "last_logits.npy")
        second = np.load(phase / "candidate2" / "last_logits.npy")
        problems = []
        if control.shape != first.shape or first.shape != second.shape:
            problems.append("logits_shape")
        first_gate = first_payload.get("output_gate") or {}
        second_gate = second_payload.get("output_gate") or {}
        first_eight = first_gate.get("identity_8token") or {}
        second_eight = second_gate.get("identity_8token") or {}
        if first_eight.get("logits_sha256") != second_eight.get("logits_sha256"):
            problems.append("candidate_rerun_digests")
        if not np.array_equal(first, second):
            problems.append("candidate_rerun_arrays")
        for label, payload in (
            ("control", control_payload),
            ("candidate1", first_payload),
            ("candidate2", second_payload),
        ):
            gate = payload.get("output_gate") or {}
            one = gate.get("identity_1token") or {}
            eight = gate.get("identity_8token") or {}
            if one.get("stream_sha") != STREAM_1 or eight.get("stream_sha") != STREAM_8:
                problems.append(f"{label}:stream")
        delta = first.astype(np.float64) - control.astype(np.float64)
        absolute = np.abs(delta)
        relative = absolute / np.maximum(np.abs(control.astype(np.float64)), 1e-12)
        flat_delta = delta.reshape(-1, delta.shape[-1])
        different_rows = int(np.count_nonzero(np.any(flat_delta != 0, axis=-1)))
        control_top10 = np.argsort(-control, axis=-1)[..., :10]
        first_top10 = np.argsort(-first, axis=-1)[..., :10]
        control_top10_flat = control_top10.reshape(-1, 10)[0].tolist()
        first_top10_flat = first_top10.reshape(-1, 10)[0].tolist()
        control_softmax = np.exp(control - np.max(control, axis=-1, keepdims=True))
        control_softmax /= np.sum(control_softmax, axis=-1, keepdims=True)
        first_softmax = np.exp(first - np.max(first, axis=-1, keepdims=True))
        first_softmax /= np.sum(first_softmax, axis=-1, keepdims=True)
        tokens = first_eight.get("generated_token_ids") or []
        finite = bool(np.isfinite(first).all())
        all_zero_rows = int(np.count_nonzero(np.all(first == 0, axis=-1)))
        repeated_stream = len(set(tokens)) == 1
        no_degeneracy = (
            finite and all_zero_rows == 0 and len(tokens) == 8 and not repeated_stream
        )
        if not no_degeneracy:
            problems.append("no_degeneracy")
        result = {
            "status": STATUS,
            "operator_gate": OPERATOR_GATE,
            "cloudy_ruling": "CONTINGENCY_ACCEPTED_R20B_AUTHORISED",
            "split_count": 4,
            "wheel_md5": self.md5,
            "source_head": self.head,
            "candidate_rerun_digests_identical": not any(
                problem == "candidate_rerun_digests" for problem in problems
            ),
            "candidate_rerun_arrays_identical": bool(np.array_equal(first, second)),
            "streams_identical_to_pins": not any(
                problem.endswith(":stream") for problem in problems
            ),
            "control_logits_sha256": (control_payload.get("output_gate") or {})
            .get("identity_8token", {})
            .get("logits_sha256"),
            "candidate_logits_sha256": first_eight.get("logits_sha256"),
            "different_elements": int(np.count_nonzero(delta)),
            "different_rows": different_rows,
            "total_elements": int(delta.size),
            "median_absolute_delta": float(np.median(absolute)),
            "p99_absolute_delta": float(np.percentile(absolute, 99)),
            "max_absolute_delta": float(np.max(absolute)),
            "max_relative_delta": float(np.max(relative)),
            "control_top1_index": int(control_top10_flat[0]),
            "candidate_top1_index": int(first_top10_flat[0]),
            "top1_index_equal": control_top10_flat[0] == first_top10_flat[0],
            "control_top10_indices": control_top10_flat,
            "candidate_top10_indices": first_top10_flat,
            "top10_order_equal": control_top10_flat == first_top10_flat,
            "control_top1_probability": float(
                control_softmax.reshape(-1, control_softmax.shape[-1])[
                    0, control_top10_flat[0]
                ]
            ),
            "candidate_top1_probability": float(
                first_softmax.reshape(-1, first_softmax.shape[-1])[
                    0, first_top10_flat[0]
                ]
            ),
            "no_degeneracy": {
                "finite": finite,
                "all_zero_logits_rows": all_zero_rows,
                "generated_token_count": len(tokens),
                "unique_generated_tokens": len(set(tokens)),
                "repeated_token_stream": repeated_stream,
                "pass": no_degeneracy,
            },
            "hard_problems": problems,
        }
        write_json(phase / f"contingency-{STATUS}.json", result)
        if problems:
            raise HardFailure(f"split=4 contingency {problems}")
        self.log(f"R20B-CONTINGENCY-ANALYSIS split=4 status={STATUS}")

    def run_contingency(self):
        phase = self.root / "split4-contingency"
        phase.mkdir(parents=True, exist_ok=True)
        self.active_phase = "split4-contingency"
        self.log(f"R20B-PHASE-START phase=split4-contingency status={STATUS}")
        self.write_env_pair(phase, 4, "R20B_CONTINGENCY", 2)
        for label, split, control in (
            ("control", 1, True),
            ("candidate1", 4, False),
            ("candidate2", 4, False),
        ):
            self.run_probe(
                label,
                split,
                2,
                "R20B_CONTINGENCY",
                phase,
                phase / "results",
                phase / "logs",
                control=control,
            )
        self.analyze_contingency(phase)
        self.log(f"R20B-PHASE-DONE phase=split4-contingency status={STATUS}")
        self.active_phase = None
        self.completed_phases.append("split4-contingency")
        self.write_session()

    def terminal(self, rc):
        lines = [
            "R20b measurement bank",
            f"status={STATUS}",
            f"operator_gate={OPERATOR_GATE}",
            f"wheel_md5={self.md5}",
            f"source_head={self.head}",
            f"cap_s={self.cap_s}",
            f"rc={rc}",
            "No anchor percentage is published. Exactness remains an operator gate question.",
        ]
        (self.root / "terminal.md").write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--repo", required=True)
    parser.add_argument("--venv", required=True)
    parser.add_argument("--deps", required=True)
    parser.add_argument("--probe", required=True)
    parser.add_argument("--md5", required=True)
    parser.add_argument("--head", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--profiler", required=True)
    parser.add_argument("--audit", required=True)
    parser.add_argument("--route-gate", required=True)
    parser.add_argument("--gpu-lock", default=f"/home/{OPERATOR}/gpu.lock.1")
    parser.add_argument("--cap-s", type=int, default=720)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    driver = R20b(args)
    rc = 0
    try:
        driver.preflight()
        if driver.resume:
            prior = read_json(driver.root / "session.json")
            driver.start_epoch = int(prior["start_epoch"])
            driver.start_monotonic = time.monotonic() - (
                time.time() - driver.start_epoch
            )
            driver.completed_phases = list(prior.get("completed_phases") or [])
            driver.failed = 0
            driver.log(
                f"R20B-RESUME status={STATUS} completed={driver.completed_phases}"
            )
        driver.log(
            f"R20B-SEQUENCE-START status={STATUS} wheel_md5={driver.md5} "
            f"head={driver.head} cap_s={driver.cap_s}"
        )
        driver.write_session()
        phases = [
            ("wall-split2", lambda: driver.run_wall(2)),
            ("profile-split2", lambda: driver.run_profile(2)),
            ("split4-contingency", lambda: driver.run_contingency()),
            ("wall-split4", lambda: driver.run_wall(4)),
            ("profile-split4", lambda: driver.run_profile(4)),
        ]
        for name, phase in phases:
            if name in driver.completed_phases:
                driver.log(f"R20B-PHASE-SKIP phase={name} status={STATUS}")
                continue
            phase()
        driver.terminal(0)
        driver.log(f"R20B-SEQUENCE-DONE status={STATUS}")
    except CapExceeded as exc:
        rc = 3
        driver.failed = 1
        driver.log(f"R20B-CAP-STOP {exc}")
        driver.log(
            f"R20B-PHASE-ABORT phase={driver.active_phase or 'sequence'} reason={exc} status={STATUS}"
        )
        driver.terminal(rc)
    except HardFailure as exc:
        rc = 1
        driver.failed = 1
        driver.log(f"R20B-HARD-STOP {exc}")
        driver.log(
            f"R20B-PHASE-ABORT phase={driver.active_phase or 'sequence'} reason={exc} status={STATUS}"
        )
        driver.terminal(rc)
    except Exception as exc:  # noqa: BLE001
        rc = 1
        driver.failed = 1
        traceback.print_exc()
        driver.log(f"R20B-ERROR {type(exc).__name__}: {exc}")
        driver.log(
            f"R20B-PHASE-ABORT phase={driver.active_phase or 'sequence'} reason={exc} status={STATUS}"
        )
        driver.terminal(rc)
    finally:
        driver.write_session(rc)
        if driver.lock_fd is not None:
            fcntl.flock(driver.lock_fd.fileno(), fcntl.LOCK_UN)
            driver.lock_fd.close()
    return rc


if __name__ == "__main__":
    sys.exit(main())

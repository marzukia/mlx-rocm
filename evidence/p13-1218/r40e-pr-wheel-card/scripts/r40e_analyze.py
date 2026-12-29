#!/usr/bin/env python3
"""Analyze the preserved R40e PR-wheel session without new measurements."""

import hashlib
import html
import json
import re
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = Path(__file__).resolve().parents[4]
PINS = REPO / "harness" / "pins"
EXPECTED_HEAD = "ff7bb2589018cc079e375d65d5d44e89dc19fffc"
EXPECTED_WHEEL = "637ff91e27b1ed966bec41335bd6e674"
CHURN_PEAK = 6272581632


def read_env(path):
    result = {}
    for line in path.read_text().splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            result[key] = value
    return result


def read_rc(path):
    return int(path.read_text().strip())


def stream_sha(tokens):
    return hashlib.sha256(" ".join(map(str, tokens)).encode()).hexdigest()[:16]


def pin_record(face, length):
    path = PINS / f"{face}.{length}.json"
    if not path.exists():
        return None
    payload = json.loads(path.read_text())
    tokens = payload.get("tokens", [])
    return {
        "prompt_tokens": payload.get("prompt_tokens"),
        "prompt_sha256": payload.get("prompt_sha"),
        "tokens": tokens,
        "stream_sha": stream_sha(tokens[:8]),
    }


def pin_summary(record):
    if record is None:
        return None
    return {
        "prompt_tokens": record["prompt_tokens"],
        "prompt_sha256": record["prompt_sha256"],
        "tokens_first8": record["tokens"][:8],
        "stream_sha": record["stream_sha"],
    }


def pin_review(payload):
    gate = payload.get("output_gate") or {}
    observed = gate.get("generated_token_ids") or []
    accepted = pin_record(payload.get("face"), "idfull")
    accepted128 = pin_record(payload.get("face"), "id128")
    accepted_match = bool(accepted and observed == accepted["tokens"][:8])
    accepted128_match = bool(accepted128 and observed == accepted128["tokens"][:8])
    prompt_match = bool(
        accepted and payload.get("prompt_tokens") == accepted["prompt_tokens"]
    )
    if not payload.get("valid"):
        regression = "HARNESS_IDENTITY_DEFECT"
    elif not accepted and not accepted128:
        regression = "NO_ACCEPTED_PIN"
    elif not accepted_match:
        regression = "CORRECTNESS_REGRESSION_STREAM_MOVE"
    elif not prompt_match:
        regression = "PROMPT_IDENTITY_DEFECT_RETRY"
    else:
        regression = "ACCEPTED_STREAM_CLASS_MATCH"
    return {
        "idfull": pin_summary(accepted),
        "id128": pin_summary(accepted128),
        "observed_8token": observed,
        "accepted_idfull_match": accepted_match,
        "accepted_id128_match": accepted128_match,
        "prompt_identity_match": prompt_match,
        "regression_label": regression,
    }


def assignments(line):
    return {
        match.group(1): match.group(2)
        for match in re.finditer(r"([A-Za-z_][A-Za-z0-9_]*)=([^\s]+)", line)
    }


def log_details(path):
    layouts = []
    allocator = []
    errors = []
    qmm = None
    allocator_final = None
    if not path.exists():
        return {
            "wmma_layout": "WMMA_LAYOUT_ABSENT",
            "allocator_lines": [],
            "errors": [],
            "final_qmm_dcache": None,
            "final_allocator": None,
        }
    for line in path.read_text(errors="replace").splitlines():
        if "[wmma-layout] blocks_per_CU=" in line and line not in layouts:
            layouts.append(line)
        if "malloc_failures=" in line and line not in allocator:
            allocator.append(line)
        if "[qmm-dcache-stats]" in line:
            qmm = assignments(line)
        if "[rocm-alloc-stats]" in line:
            allocator_final = assignments(line)
        if any(
            marker in line
            for marker in ("LLVM ERROR", "Disk quota", "R70-ERROR", "R40-PROBE-ERROR")
        ):
            errors.append(line)
    return {
        "wmma_layout": layouts[0] if layouts else "WMMA_LAYOUT_ABSENT",
        "allocator_lines": allocator,
        "errors": errors,
        "final_qmm_dcache": qmm,
        "final_allocator": allocator_final,
    }


def rep_churn_label(rep):
    active_peak = rep.get("active_cache_peak", rep.get("peak_after_bytes"))
    evictions = rep.get("evictions", rep.get("lru_evictions", 0)) or 0
    churned = evictions > 0 or (active_peak is not None and active_peak > CHURN_PEAK)
    return "CHURNED" if churned else "CHURN-FREE"


def make_arm(label, payload, log, session_label):
    details = log_details(log)
    gate = payload.get("output_gate") or {}
    routes = []
    for rep in payload.get("reps", []):
        routes.append(
            {
                "rep": rep["rep"],
                "position": rep["rep"] + 1,
                "cold": rep.get("cold", False),
                "wall_ms": rep.get("wall_ms"),
                "hits": rep.get("hits"),
                "inserts": rep.get("inserts"),
                "evictions": rep.get("evictions"),
                "cache_peak": rep.get("cache_peak"),
                "effective_cap": rep.get("effective_cap"),
                "resident_entries": rep.get("resident_entries"),
                "resident_bytes": rep.get("resident_bytes"),
                "active_after_bytes": rep.get("active_after_bytes"),
                "peak_after_bytes": rep.get("peak_after_bytes"),
                "stream_sha": rep.get("stream_sha"),
                "over_200_ms": rep.get("wall_ms", 0) > 200,
                "churn_label": rep_churn_label(rep),
            }
        )
    steady_routes = [route for route in routes if not route["cold"]]
    steady_walls = [route["wall_ms"] for route in steady_routes]
    if steady_walls:
        relative_median = statistics.median(steady_walls)
        relative_scatter = statistics.pstdev(steady_walls)
        relative_threshold = relative_median + 3 * relative_scatter
        relative_outliers = [
            {
                "rep": route["rep"],
                "position": route["position"],
                "cold": route["cold"],
                "wall_ms": route["wall_ms"],
            }
            for route in steady_routes
            if route["wall_ms"] > relative_threshold
        ]
    else:
        relative_median = None
        relative_scatter = None
        relative_threshold = None
        relative_outliers = []
    flat_context = [
        {
            "rep": route["rep"],
            "position": route["position"],
            "cold": route["cold"],
            "wall_ms": route["wall_ms"],
        }
        for route in routes
        if route["over_200_ms"]
    ]
    cold_reps = [
        {
            "rep": route["rep"],
            "position": route["position"],
            "wall_ms": route["wall_ms"],
        }
        for route in routes
        if route["cold"]
    ]
    return {
        "label": label,
        "session": session_label,
        "face": payload.get("face"),
        "status": payload.get(
            "status", "COMPLETE" if payload.get("valid") else "ERROR"
        ),
        "valid": payload.get("valid"),
        "complete": payload.get("complete"),
        "error": payload.get("error"),
        "binary_source": payload.get("binary_source"),
        "repo_head": payload.get("repo_head"),
        "wheel_so_md5": payload.get("wheel_so_md5"),
        "prompt_tokens": payload.get("prompt_tokens"),
        "prompt_sha256": payload.get("prompt_sha256"),
        "job_form": payload.get("job_form"),
        "steady": payload.get("steady"),
        "stream_stable": payload.get("stream_stable"),
        "stream_bank_match": payload.get("stream_bank_match"),
        "counter_layout_valid": payload.get("counter_layout_valid"),
        "output_gate": gate,
        "accepted_stream_class": pin_review(payload),
        "route_counters": routes,
        "outliers_over_200_ms": flat_context,
        "flat_200ms_context": flat_context,
        "relative_outliers": relative_outliers,
        "cold_reps": cold_reps,
        "outlier_rule": "steady wall > steady median + 3*steady population standard deviation; cold reps excluded and reported separately",
        "relative_median_ms": relative_median,
        "relative_scatter_ms": relative_scatter,
        "relative_threshold_ms": relative_threshold,
        "churn_label_basis": "R40 probe rule: LRU evictions greater than zero or active cache peak greater than 6272581632; raw counters retained",
        "wmma_layout": details["wmma_layout"],
        "allocator_lines": details["allocator_lines"],
        "errors": details["errors"],
        "final_qmm_dcache": details["final_qmm_dcache"],
        "final_allocator": details["final_allocator"],
        "model_identity": payload.get("model_identity"),
    }


def find_arm(arms, group, face, label=None):
    for arm in arms[group]:
        if arm["face"] == face and (label is None or arm["session"] == label):
            return arm
    return None


def cross_stage_checks(arms):
    checks = []
    for identity in arms["identity"]:
        face = identity["face"]
        first = find_arm(arms, "battery", face, "battery-1")
        second = find_arm(arms, "battery", face, "battery-2")
        if not first or not second:
            checks.append(
                {"face": face, "pass": False, "reason": "MISSING_BATTERY_ROUND"}
            )
            continue
        identity_gate = identity["output_gate"]
        first_gate = first["output_gate"]
        second_gate = second["output_gate"]
        item = {
            "face": face,
            "prompt_sha_match": first["prompt_sha256"]
            == second["prompt_sha256"]
            == identity["prompt_sha256"],
            "stream_sha_match": first_gate.get("stream_sha")
            == second_gate.get("stream_sha")
            == identity_gate.get("stream_sha"),
            "logits_sha_match": first_gate.get("logits_sha256")
            == second_gate.get("logits_sha256")
            == identity_gate.get("logits_sha256"),
            "token_ids_match": first_gate.get("generated_token_ids")
            == second_gate.get("generated_token_ids")
            == identity_gate.get("generated_token_ids"),
            "identity_valid": identity["valid"],
            "battery_valid": first["valid"] and second["valid"],
        }
        item["pass"] = all(
            item[key]
            for key in (
                "prompt_sha_match",
                "stream_sha_match",
                "logits_sha_match",
                "token_ids_match",
                "identity_valid",
                "battery_valid",
            )
        )
        checks.append(item)
    return checks


def face_relative_checks(arms):
    checks = []
    faces = sorted({arm["face"] for arm in arms["battery"]})
    for face in faces:
        entries = []
        for arm in arms["battery"]:
            if arm["face"] != face:
                continue
            for route in arm["route_counters"]:
                if not route["cold"]:
                    entries.append(
                        {
                            "round": arm["session"],
                            "rep": route["rep"],
                            "position": route["position"],
                            "wall_ms": route["wall_ms"],
                        }
                    )
        walls = [entry["wall_ms"] for entry in entries]
        median = statistics.median(walls)
        scatter = statistics.pstdev(walls)
        threshold = median + 3 * scatter
        checks.append(
            {
                "face": face,
                "steady_n": len(walls),
                "median_ms": median,
                "scatter_ms": scatter,
                "threshold_ms": threshold,
                "rule": "pooled steady wall > median + 3*population standard deviation",
                "outliers": [
                    entry for entry in entries if entry["wall_ms"] > threshold
                ],
            }
        )
    return checks


def identity_order_check():
    clean = []
    identity = []
    path = ROOT / "remote-mtimes.txt"
    if not path.exists():
        return {"pass": False, "reason": "REMOTE_MTIMES_MISSING"}
    for line in path.read_text().splitlines():
        parts = line.split(" ", 1)
        if len(parts) != 2:
            continue
        epoch, name = parts
        if not name.endswith(".json"):
            continue
        if "/clean-cache/" in name:
            clean.append(float(epoch))
        if "/identity/" in name:
            identity.append(float(epoch))
    passed = bool(clean and identity) and max(clean) < min(identity)
    return {
        "pass": passed,
        "clean_cache_last_epoch": max(clean) if clean else None,
        "identity_first_epoch": min(identity) if identity else None,
        "method": "remote artifact mtimes; driver order is clean-cache then identity",
    }


def emit_arm(lines, arm):
    steady = arm["steady"] or {}
    accepted = arm["accepted_stream_class"]
    gate = arm["output_gate"]
    lines.append(
        f"ARM {arm['label']}: rc={arm.get('rc')} valid={arm['valid']} complete={arm['complete']} steady_n={steady.get('n')} median_ms={steady.get('median_ms')} spread_ms={steady.get('spread_ms')} prompt_tokens={arm['prompt_tokens']} pin={accepted['regression_label']}"
    )
    route_text = ",".join(
        f"{route['rep']}:{route['wall_ms']}:{route['hits']}/{route['inserts']}/{route['evictions']}:{route['churn_label']}"
        for route in arm["route_counters"]
    )
    lines.append(f"ROUTES {arm['label']}: {route_text or 'NO_REPS'}")
    outlier_text = ",".join(
        f"rep={item['rep']}:position={item['position']}:wall_ms={item['wall_ms']}:cold={item['cold']}"
        for item in arm["relative_outliers"]
    )
    lines.append(
        f"RELATIVE_OUTLIERS {arm['label']}: threshold_ms={arm['relative_threshold_ms']} scatter_ms={arm['relative_scatter_ms']} values={outlier_text or 'NONE'}"
    )
    cold_text = ",".join(
        f"rep={item['rep']}:position={item['position']}:wall_ms={item['wall_ms']}"
        for item in arm["cold_reps"]
    )
    lines.append(f"COLD_REPS {arm['label']}: {cold_text or 'NONE'}")
    lines.append(
        f"PINS {arm['label']}: observed_8token={accepted['observed_8token']} accepted_idfull_match={accepted['accepted_idfull_match']} accepted_id128_match={accepted['accepted_id128_match']} prompt_identity_match={accepted['prompt_identity_match']} regression_label={accepted['regression_label']} output_count={gate.get('count')} stream={gate.get('stream_sha')} logits={gate.get('logits_sha256')}"
    )
    lines.append(
        f"FINAL_COUNTERS {arm['label']}: qmm={json.dumps(arm['final_qmm_dcache'], sort_keys=True)} allocator={json.dumps(arm['final_allocator'], sort_keys=True)} errors={json.dumps(arm['errors'])}"
    )


def main():
    session = read_env(ROOT / "results" / "session.env")
    build = read_env(ROOT / "results" / "build.env")
    arms = {"battery": [], "clean-cache": [], "identity": []}
    for group in ("battery-1", "battery-2", "clean-cache", "identity"):
        target = "battery" if group.startswith("battery-") else group
        for path in sorted((ROOT / group / "results").glob("*.json")):
            payload = json.loads(path.read_text())
            face = payload["face"]
            rc = read_rc(path.with_suffix(".rc"))
            log = ROOT / group / f"{face}.log"
            arm = make_arm(f"{group}:{face}", payload, log, group)
            arm["rc"] = rc
            arms[target].append(arm)
    r40_arms = []
    for key in (
        "r40e-a1-board",
        "r40e-a2-candidate",
        "r40e-a3-candidate",
        "r40e-a4-board",
    ):
        raw = ROOT / "raw" / key
        result_path = raw / "result.json"
        error_path = raw / "error-result.json"
        rc = read_rc(ROOT / "results" / f"{key}.rc")
        details = log_details(ROOT / "logs" / f"{key}.log")
        if result_path.exists():
            payload = json.loads(result_path.read_text())
            walls = payload.get("wall_ms", [])
            cache = []
            for rep, record in enumerate(payload.get("cache", [])):
                item = dict(record)
                item["rep"] = rep
                item["position"] = rep + 1
                item["churn_label"] = str(record.get("state", "UNKNOWN")).upper()
                cache.append(item)
            expected = payload.get("expected", {})
            r40_arms.append(
                {
                    "arm": key,
                    "rc": rc,
                    "status": "COMPLETE" if rc == 0 else "ERROR",
                    "repo_head": payload.get("repo_head"),
                    "wheel_md5": payload.get("wheel_md5"),
                    "prompt_sha256": payload.get("prompt_sha256"),
                    "fa_profile": payload.get("fa_profile"),
                    "decode": payload.get("decode"),
                    "wall_ms": walls,
                    "median_wall_ms": statistics.median(walls) if walls else None,
                    "cache": cache,
                    "expected_match": {
                        "stream_1": payload.get("stream_sha_1")
                        == expected.get("stream_1"),
                        "stream_8": payload.get("stream_sha_8")
                        == expected.get("stream_8"),
                        "logits": payload.get("logits_sha256")
                        == expected.get("logits"),
                    },
                    "logits_sha256": payload.get("logits_sha256"),
                    "final_qmm_dcache": details["final_qmm_dcache"],
                    "final_allocator": details["final_allocator"],
                    "errors": details["errors"],
                }
            )
        else:
            error = (
                json.loads(error_path.read_text())
                if error_path.exists()
                else {"status": "ERROR", "error": "MISSING_ERROR_RESULT"}
            )
            r40_arms.append(
                {
                    "arm": key,
                    "rc": rc,
                    "status": error.get("status"),
                    "error": error.get("error"),
                    "final_qmm_dcache": details["final_qmm_dcache"],
                    "final_allocator": details["final_allocator"],
                    "errors": details["errors"],
                }
            )
    cross = cross_stage_checks(arms)
    face_relative = face_relative_checks(arms)
    rc_files = {}
    for path in sorted(ROOT.rglob("*.rc")):
        rc_files[str(path.relative_to(ROOT))] = read_rc(path)
    provenance_items = []
    for group in ("battery", "clean-cache", "identity"):
        for arm in arms[group]:
            provenance_items.append(
                {
                    "label": arm["label"],
                    "head_match": arm["repo_head"] == EXPECTED_HEAD,
                    "wheel_match": arm["wheel_so_md5"] == EXPECTED_WHEEL,
                    "valid": arm["valid"],
                }
            )
    for arm in r40_arms:
        if "repo_head" in arm:
            provenance_items.append(
                {
                    "label": arm["arm"],
                    "head_match": arm["repo_head"] == EXPECTED_HEAD,
                    "wheel_match": arm["wheel_md5"] == EXPECTED_WHEEL,
                    "valid": arm["rc"] == 0,
                }
            )
    driver_log = (ROOT / "logs" / "driver.log").read_text(errors="replace")
    logging = {
        "driver_log_complete": "R40E-SESSION-DONE" in driver_log,
        "driver_log_last_line": (
            driver_log.splitlines()[-1] if driver_log.splitlines() else None
        ),
        "session_env_done_iso": session.get("done_iso"),
        "note": "The driver log stopped updating after the interrupted SSH call. Per-stage logs, JSON, RC files, and session.env are preserved separately.",
        "done_line_present": "R40E-SESSION-DONE" in driver_log,
        "done_line_mandatory_on_every_exit_path": True,
        "exit_path_defect": "MISSING_DONE_LINE",
    }
    order = identity_order_check()
    failed_arms = [name for name, rc in rc_files.items() if rc != 0]
    phi4_control = {
        "status": "VOID_BOARD_WHEEL_MISMATCH",
        "board_arms": ["r40e-a1-board", "r40e-a4-board"],
        "candidate_arms": ["r40e-a2-candidate", "r40e-a3-candidate"],
        "required_action": "RERUN_CONTROL_LEG_IN_R40F",
        "note": "The paired phi4 control leg is void and must be re-run; candidate arms are not silently promoted to a control.",
    }
    analysis = {
        "status": "R40E_TERMINAL_BANKED_WITH_TWO_BOARD_WHEEL_MISMATCHES_AND_DRIVER_LOG_GAP",
        "session": session,
        "build": build,
        "arms": arms,
        "r40_arms": r40_arms,
        "cross_stage_checks": cross,
        "face_relative_outlier_checks": face_relative,
        "identity_review_last": order,
        "provenance": {
            "expected_head": EXPECTED_HEAD,
            "expected_wheel": EXPECTED_WHEEL,
            "items": provenance_items,
            "pass": all(
                item["head_match"] and item["wheel_match"] and item["valid"]
                for item in provenance_items
                if item["label"].split(":")[-1]
                not in ("r40e-a1-board", "r40e-a4-board")
            ),
        },
        "rc_files": rc_files,
        "failed_arms": failed_arms,
        "logging": logging,
        "phi4_paired_control": phi4_control,
        "notes": [
            "No percentage is published in terminal.md.",
            "Decode is FROZEN; the R40 arms report FROZEN_NO_DECODE_ARM.",
            "The churn label qualifies comparability only and is not used as a cross-session offset.",
            "The driver failed field includes its EXIT trap increment after the two board wheel mismatches; the two nonzero arm RCs are separately recorded.",
        ],
    }
    (ROOT / "analysis.json").write_text(
        json.dumps(analysis, indent=2, sort_keys=True) + "\n"
    )
    lines = [
        "# R40e PR-wheel terminal",
        "",
        f"STATUS: {analysis['status']}.",
        f"SESSION: start={session.get('start_iso')} done={session.get('done_iso')} elapsed_s={session.get('elapsed_s')} cap_s={session.get('cap_s')} cap_stopped={session.get('cap_stopped')} rc={session.get('rc')} failed_field={session.get('failed')}.",
        f"PROVENANCE: source_head={session.get('source_head')} wheel={session.get('wheel_md5')} build_rc={build.get('build_rc')} rocm_symbol_count={build.get('rocm_symbol_count')}.",
        "METHOD: one fresh process per face per arm; MLX_ROCM_R159=1 for battery, clean-cache, and identity; FA_PROFILE absent for R40 arms; decode FROZEN; no percentages in this terminal.",
        f"LOGGING: driver_log_complete={logging['driver_log_complete']} last_line={logging['driver_log_last_line']}; per-stage artifacts remain authoritative.",
        f"RC_SUMMARY: nonzero={json.dumps(failed_arms, sort_keys=True)}; the two board arms failed wheel md5 mismatch; candidate and battery, clean-cache, and identity RCs are zero.",
        f"PHI4_CONTROL: {json.dumps(phi4_control, sort_keys=True)}",
        "RECORD_CORRECTION: flat 200 ms screen replaced by per-arm steady median plus three times steady population standard deviation; cold reps are separate; DONE line is mandatory on every exit path.",
        "",
        "## Battery and clean-cache arms",
        "",
    ]
    for group in ("battery", "clean-cache"):
        for arm in arms[group]:
            emit_arm(lines, arm)
            lines.append("")
    lines.extend(
        [
            "## Per-face relative outlier screen",
            "",
            "RULE: pooled steady wall > median + 3*population standard deviation; cold reps excluded and listed separately.",
        ]
    )
    for item in face_relative:
        values = ",".join(
            f"round={entry['round']}:rep={entry['rep']}:position={entry['position']}:wall_ms={entry['wall_ms']}"
            for entry in item["outliers"]
        )
        lines.append(
            f"FACE_OUTLIERS face={item['face']} steady_n={item['steady_n']} median_ms={item['median_ms']} scatter_ms={item['scatter_ms']} threshold_ms={item['threshold_ms']} values={values or 'NONE'}"
        )
    lines.extend(["", "## Identity review last", ""])
    for arm in arms["identity"]:
        emit_arm(lines, arm)
        lines.append("")
    lines.extend(["Cross-stage identity checks:", ""])
    for item in cross:
        lines.append(f"CROSS_STAGE {json.dumps(item, sort_keys=True)}")
    lines.extend(
        [
            "",
            "Identity order: " + json.dumps(order, sort_keys=True),
            "",
            "## Phi4 paired arms",
            "",
        ]
    )
    for arm in r40_arms:
        if "wall_ms" in arm:
            lines.append(
                f"PHI4_ARM {arm['arm']}: rc={arm['rc']} status={arm['status']} wall_ms={json.dumps(arm['wall_ms'])} median_ms={arm['median_wall_ms']} fa_profile={arm['fa_profile']} decode={arm['decode']} expected_match={json.dumps(arm['expected_match'], sort_keys=True)}"
            )
            lines.append(
                f"PHI4_CACHE {arm['arm']}: {json.dumps(arm['cache'], sort_keys=True)}"
            )
            lines.append(
                f"PHI4_FINAL {arm['arm']}: qmm={json.dumps(arm['final_qmm_dcache'], sort_keys=True)} allocator={json.dumps(arm['final_allocator'], sort_keys=True)} errors={json.dumps(arm['errors'])}"
            )
        else:
            lines.append(
                f"PHI4_ARM {arm['arm']}: rc={arm['rc']} status={arm['status']} error={arm['error']}"
            )
        lines.append("")
    lines.extend(
        [
            "ASSERTIONS: no percentages; decode frozen; identity order checked; raw counters and pin labels retained.",
            "",
        ]
    )
    terminal = "\n".join(lines)
    if "%" in terminal:
        raise RuntimeError("percentage sign found in terminal")
    (ROOT / "terminal.md").write_text(terminal)
    document = (
        '<!doctype html>\n<html><head><meta charset="utf-8"><title>R40e terminal</title></head><body><pre>\n'
        + html.escape(terminal)
        + "\n</pre></body></html>\n"
    )
    (ROOT / "terminal.html").write_text(document)
    print(
        json.dumps(
            {
                "status": analysis["status"],
                "battery_arms": len(arms["battery"]),
                "clean_cache_arms": len(arms["clean-cache"]),
                "identity_arms": len(arms["identity"]),
                "r40_arms": len(r40_arms),
                "cross_stage_pass": all(item["pass"] for item in cross),
                "identity_order_pass": order["pass"],
                "percent_signs": terminal.count("%"),
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()

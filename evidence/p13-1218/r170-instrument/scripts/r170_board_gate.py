#!/usr/bin/env python3
"""Refuse to publish a battery board when any face fails the hard gate."""

import argparse
import json
from pathlib import Path


def load(path):
    return json.loads(path.read_text())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", required=True)
    parser.add_argument("--log-dir", required=True)
    parser.add_argument("--session-log")
    parser.add_argument("--pins")
    parser.add_argument("--board-output")
    parser.add_argument("--flag-name", default="MLX_ROCM_R159")
    parser.add_argument("--flag-value", default="1")
    args = parser.parse_args()
    results = Path(args.results_dir)
    logs = Path(args.log_dir)
    pins = load(Path(args.pins)) if args.pins else None
    board_line = pins.get("board_line") if pins else None
    board_arithmetic = pins.get("board_arithmetic") if pins else None
    failed = 0
    board = {}
    for path in sorted(results.glob("*.json")):
        payload = load(path)
        face = payload.get("face")
        if not face:
            continue
        log_path = logs / f"{face}.log"
        if not log_path.exists():
            log_path = logs / "logs" / f"{face}.log"
        text = log_path.read_text(errors="replace") if log_path.exists() else ""
        flag_text = text
        if args.session_log:
            session_path = Path(args.session_log)
            if session_path.exists():
                flag_text += session_path.read_text(errors="replace")
        flag_ok = (
            f"flag={args.flag_name} value={args.flag_value}" in flag_text
            or f"r159_flag={args.flag_name} r159_value={args.flag_value}" in flag_text
        )
        layout_ok = all(
            token in text
            for token in ("[wmma-layout]", "dynamic_smem=", "blocks_per_CU=")
        )
        reasons = []
        if not payload.get("valid"):
            reasons.append("INVALID_RESULT")
        if not payload.get("complete"):
            reasons.append("INCOMPLETE_RESULT")
        if payload.get("error"):
            reasons.append("PROCESS_ERROR")
        if not flag_ok:
            reasons.append("FLAG_LINE_MISSING")
        if not layout_ok:
            reasons.append("WMMA_LAYOUT_MISSING")
        gate = payload.get("output_gate") or {}
        pin = None
        if pins is not None:
            wheel = payload.get("wheel_so_md5")
            pin = pins.get("wheels", {}).get(wheel, {}).get(face) or {}
            if not pin:
                reasons.append("OUTPUT_PIN_MISSING")
            else:
                if pin.get("stream_sha") != (gate.get("identity_1token") or {}).get(
                    "stream_sha"
                ):
                    reasons.append("STREAM_PIN_MISMATCH")
                if pin.get("logits_sha256") != (gate.get("identity_8token") or {}).get(
                    "logits_sha256"
                ):
                    reasons.append("LOGITS_PIN_MISMATCH")
        if reasons:
            failed += 1
        board[face] = {
            "valid": payload.get("valid"),
            "complete": payload.get("complete"),
            "flag_ok": flag_ok,
            "layout_ok": layout_ok,
            "failed_reasons": reasons,
        }
        if pin:
            board[face].update(
                {
                    "regression_label": pin.get("regression_label"),
                    "accepted_idfull_match": pin.get("accepted_idfull_match"),
                    "stream_bank_match": pin.get("stream_bank_match"),
                    "pin_vintage_class": (
                        "PIN_VINTAGE"
                        if pin.get("regression_label")
                        == "CORRECTNESS_REGRESSION_STREAM_MOVE"
                        and not pin.get("accepted_idfull_match")
                        else None
                    ),
                }
            )
        print(
            f"FACE {face} flag={args.flag_name} value={args.flag_value} layout_ok={layout_ok} failed={len(reasons)} reasons={','.join(reasons) or 'NONE'}"
        )
    if failed:
        print(f"R170-BOARD-ABORT failed={failed}")
        raise SystemExit(2)
    if board_line:
        print(f"R170-BOARD-LINE {board_line}")
    if args.board_output:
        if board_line:
            board["_board_line"] = board_line
        if board_arithmetic:
            board["_board_arithmetic"] = board_arithmetic
        Path(args.board_output).write_text(
            json.dumps(board, indent=2, sort_keys=True) + "\n"
        )
    print("R170-BOARD failed=0")


if __name__ == "__main__":
    main()

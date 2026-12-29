#!/usr/bin/env python3
"""Run one R262 session through the proven R258 driver."""

import importlib.util
import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True
SCRIPT_DIR = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location(
    "r258_driver_for_r262", SCRIPT_DIR / "r258_driver.py"
)
driver = importlib.util.module_from_spec(spec)
spec.loader.exec_module(driver)

session = os.environ.get("R262_SESSION", "1")
if session not in {"1", "2"}:
    raise RuntimeError(f"R262_SESSION_INVALID:{session}")
first, count = (1, 8) if session == "1" else (9, 7)
labels = [f"R262-{index}" for index in range(first, first + count)]
driver.ARM_SPECS = {
    label: {
        "kind": "candidate",
        "vehicle": "candidate",
        "arm": "candidate",
        "reps": 10,
        "steady": 9,
        "round": index,
        "pair": "R262",
        "session": session,
    }
    for label, index in zip(labels, range(first, first + count))
}
driver.ALL_LABELS = tuple(labels)
driver.PROCESS_COUNT = len(labels)

_original_counter_gate = driver.r258_counter_gate


def _counter_gate(label, repetitions, steady_required):
    if not label.startswith("R262-"):
        return _original_counter_gate(label, repetitions, steady_required)
    steady = [
        item
        for item in repetitions
        if not item.get("cold") and isinstance(item.get("hits"), (int, float))
    ]
    return len(steady) == steady_required and all(
        item.get("hits") == 125
        and item.get("evictions") == 0
        and isinstance(item.get("resident_entries"), int)
        and item.get("resident_entries") > 0
        and isinstance(item.get("resident_bytes"), int)
        and item.get("resident_bytes") > 0
        for item in steady
    )


driver.r258_counter_gate = _counter_gate


def _launch_schedule():
    return {
        label: {
            "launch_index": index + 1,
            "launcher_sleep_before_s": 0 if index == 0 else 90,
        }
        for index, label in enumerate(labels)
    }


driver.launch_schedule = _launch_schedule
raise SystemExit(driver.main())

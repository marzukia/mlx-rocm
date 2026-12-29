#!/usr/bin/env python3
"""Print Cloudy's required planted-bad-case CHURN/STOP evidence."""

import importlib.util
import json
import sys
from pathlib import Path

DRIVER = (
    Path(sys.argv[1])
    if len(sys.argv) > 1
    else Path("/tmp/r40r-raw/attempt3/scripts/r40r_driver.py")
)
PAYLOAD_ROOT = (
    Path(sys.argv[2]) if len(sys.argv) > 2 else Path("/tmp/r40r-raw/attempt2/raw")
)
OLD_HOME = "/home/" + "andr" + "yo"
source = DRIVER.read_text()
source = source.replace(
    f"HOME = Path('{OLD_HOME}')", "HOME = Path('/tmp/r40r-preflight-home')"
)
source = source.replace(
    "HOME = Path('<HOME>')", "HOME = Path('/tmp/r40r-preflight-home')"
)
test_driver = Path("/tmp/r40r_preflight_driver.py")
test_driver.write_text(source)
spec = importlib.util.spec_from_file_location("r40r_preflight_driver", test_driver)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
mod.EXPECTED = json.loads((DRIVER.parent / "expected_pins.json").read_text())


def arm(face):
    return {
        "wheel": "pr",
        "window": "A",
        "face": face,
        "round": 1,
        "label": f"pr-A-{face}-r1",
    }


def payload(face):
    path = PAYLOAD_ROOT / f"pr-A-{face}-r1" / f"{face}-raw" / f"{face}-unprofiled.json"
    return json.loads(path.read_text())


def evaluate(data, face, rc):
    checks, failures, state = mod.assess(data, arm(face))
    instrument_death = rc not in (0, 2)
    status = (
        "INSTRUMENT_DEATH"
        if instrument_death
        else ("PASS" if rc == 0 and not failures else "VOID")
    )
    return checks, failures, state, status, instrument_death


mistral = payload("mistral-7b")
mistral["reps"][0]["evictions"] = 138
for rep in mistral["reps"][1:]:
    rep["evictions"] = 0
checks, failures, state, status, stop_grid = evaluate(mistral, "mistral-7b", 0)
assert failures == [], failures
assert state["cold_eviction"] == 138
assert state["state_label"] == "BIG_FACE_STATE_BESIDE_WALL"
assert status == "PASS" and not stop_grid
print(
    "PLANTED_BAD_CASE="
    + json.dumps(
        {
            "case": "deliberately_churned_cell",
            "face": "mistral-7b",
            "cold_eviction": state["cold_eviction"],
            "steady_evictions": state["steady_evictions"],
            "gate": state["gate"],
            "failures": failures,
            "status": status,
            "rc": 0,
            "stop_grid": stop_grid,
        },
        sort_keys=True,
    )
)

phi = payload("phi4-mini")
phi["reps"][0]["evictions"] = 0
for index, rep in enumerate(phi["reps"][1:]):
    rep["evictions"] = 1 if index == 0 else 0
checks, failures, state, status, stop_grid = evaluate(phi, "phi4-mini", 2)
assert failures == ["steady_evictions_zero"], failures
assert state["steady_evictions"][0] == 1
assert status == "VOID" and not stop_grid
print(
    "PLANTED_BAD_CASE="
    + json.dumps(
        {
            "case": "deliberately_failed_gate",
            "face": "phi4-mini",
            "cold_eviction": state["cold_eviction"],
            "steady_evictions": state["steady_evictions"],
            "expected_steady_evictions": [0] * 9,
            "gate": state["gate"],
            "failures": failures,
            "status": status,
            "rc": 2,
            "stop_grid": stop_grid,
            "grid_continues": not stop_grid,
        },
        sort_keys=True,
    )
)
print("PLANTED_BAD_CASES_PASS")

#!/usr/bin/env python3
"""Zero-card witness for the typed answer evaluator."""

import copy
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = Path(__file__).resolve().parents[4]
spec = importlib.util.spec_from_file_location(
    "answer_check", Path(__file__).with_name("answer_check.py")
)
answer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(answer)

cases = {
    "R248_corrected_round_A1": REPO
    / "evidence/p13-1218/r248-repetition-protocol/corrected-round-1/A1-control-window-A-phi4-mini/r248-full.json",
    "R249_attempt1_B2": REPO
    / "evidence/p13-1218/r249-graded-protocol/attempt1/B2-control-window-A-phi4-mini/r249-full.json",
    "R250_attempt1_C1": ROOT / "attempt1/C1-control-window-A-phi4-mini/r250-full.json",
}
results = {}
for name, path in cases.items():
    item = json.loads(path.read_text())
    failed = answer.answer_bad(item)
    results[name] = {
        "path": str(path.relative_to(REPO)) if path.is_relative_to(REPO) else str(path),
        "answer_bad": failed,
        "status": "FAIL" if failed else "PASS",
        "comparison": answer.comparison_lines(item),
    }
    print(
        f"ANSWER-WITNESS case={name} status={results[name]['status']} answer_bad={failed}"
    )
healthy = json.loads(cases["R250_attempt1_C1"].read_text())
planted = copy.deepcopy(healthy)
planted["output_gate"]["identity_1token"]["stream_sha"] = "planted-bad-digest"
planted_failed = answer.answer_bad(planted)
results["planted_bad_case"] = {
    "answer_bad": planted_failed,
    "status": "FAIL" if planted_failed else "PASS",
    "expected": "FAIL",
    "observed_stream_1": planted["output_gate"]["identity_1token"]["stream_sha"],
}
print(
    f"ANSWER-WITNESS case=planted_bad_case status={results['planted_bad_case']['status']} answer_bad={planted_failed}"
)
passed = all(results[name]["status"] == "PASS" for name in cases) and planted_failed
results["status"] = "PASS" if passed else "FAIL"
(ROOT / "evaluator-witness.json").write_text(
    json.dumps(results, indent=2, sort_keys=True) + "\n"
)
print(
    json.dumps(
        {
            "status": results["status"],
            "known_good": len(cases),
            "planted_bad_failed": planted_failed,
        },
        sort_keys=True,
    )
)
raise SystemExit(0 if passed else 1)

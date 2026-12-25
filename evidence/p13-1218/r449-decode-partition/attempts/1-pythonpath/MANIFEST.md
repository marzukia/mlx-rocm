# R449 attempt 1 - Python path defect

- Start: `2026-12-25T04:58:41Z`.
- Done: `2026-12-25T04:58:44Z`.
- Elapsed: 3 s; void attempt time counts as machine time spent.
- Result: stopped before a graded measurement; rc=1; per-run JSON files=0.
- Cause: the driver omitted `/python` from `PYTHONPATH`; the probe loaded library MD5 `7d405d81a21a00659cf1dc50689459d8` instead of the required `7561f76800808802b65e8e639e4d7b42`.
- Evidence: `SESSION.log` and `phi4-mini/rep00.log` are preserved in this directory.

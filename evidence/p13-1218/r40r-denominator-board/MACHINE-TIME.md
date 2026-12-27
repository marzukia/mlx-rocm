# Machine time

Preflight abort: START=2026-12-22T05:02:59Z DONE=2026-12-22T05:02:59Z ELAPSED_S=0 RC=1 CAP_STOPPED=0. Gate=EXPECTED_PINS_FILE_PRESENCE; instrument reason=REASON_NOT_PRINTED; Jimmy read=missing expected_pins.json caused FileNotFoundError.

Attempt 1: START=2026-12-22T05:03:08Z DONE=2026-12-22T05:03:14Z ELAPSED_S=6 RC=2 CAP_STOPPED=0. Gate=PROMPT_IDENTITY_AND_LOGITS_PINS; status=VOID; one cell ran and 55 cells were not run.

Attempt 2: START=2026-12-22T05:08:09Z DONE=2026-12-22T05:08:36Z ELAPSED_S=27 RC=2 CAP_STOPPED=0. Gate=EVICTIONS_ZERO; status=CHURNED; five cells ran, four PASS and one CHURNED; 51 cells were not run.

DIAGNOSTIC SMOKE TESTS: two manual llama32-3b arms verified the frozen prompt override on the PR and restored wheels. They are not part of the 56-cell grid and are not used as board walls.

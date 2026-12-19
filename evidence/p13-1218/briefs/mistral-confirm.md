# MISTRAL 20-REP CONFIRMATION pre-registration

Cloudy's 09:20Z ruling, fleet-say msgId=1583775609610571786, accepts the current-build board and amends the eviction rule: churn is a state label printed beside the wall, not a validity kill. The graded number remains the wall produced by the harness as configured. The earlier llama31 and mistral records stay banked with their labels and wider spreads.

This session runs only mistral-7b from `mlx-community/Mistral-7B-Instruct-v0.3-4bit`, one process, on wheel `7f741814096164ab1883328c11882965` in the current C++ venv. It performs 20 attempts with the frozen identity prompt. Rep 0 is cold and is excluded from the steady set. Died reps remain in the attempt log and are excluded from the steady set, but the probe continues through all 20 attempts so the steady count is measured rather than truncated at the first HBM failure. Evictions are labelled beside every wall. The per-face and session bound is 120 seconds; the no-work dry run prints the resolved command, weight-file bytes, and the 12 GB allocation budget before the START stamp.

The prior board's `malloc_async` failure for 117,440,512 bytes is a capability failure on the branch, not a hardware property or model behavior. This run does not change cache sizing, model weights, prompt, wheel, or engine settings to make the line pass.

Cloudy's fixed reads are: at least 12 steady reps and median at or above 80% of the frozen per-face reference clears the line; median below 80% is FAIL; fewer than 8 steady reps is unresolved and the reading-leg claim stays pre-boundary. Counts from 8 through 11 also remain unresolved because they do not meet the 12-rep acceptance threshold. Cloudy computes all percentages against the frozen denominator in `evidence/ebar-1218/mistral-7b.json`; this terminal carries walls, counters, digests, steady count, and rc only. A missing denominator is named in the terminal.

The runner writes raw logs and JSON on neon, then writes scrubbed copies, a terminal, and a manifest with tracked-copy and provenance digests. Both leak scopes must be zero. No PR, writing-leg battery, answer-key row, or anchor change is authorized.

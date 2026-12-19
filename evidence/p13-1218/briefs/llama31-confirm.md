# LLAMA31-8B 20-REP CONFIRMATION pre-registration

Cloudy's 10:35Z cope-check ruling orders llama31-8b as the first GPU job after the mistral confirmation. Run only `llama31-8b` from `mlx-community/Llama-3.1-8B-Instruct-4bit`, one process, on wheel `7f741814096164ab1883328c11882965` in the current C++ venv. Use the existing `reading_board.py` probe with `RB_REPS=20`, `RB_CONTINUE_ON_ERROR=1`, and `RB_CHURN_STATE_LABEL=1`.

The frozen identity prompt and all engine settings stay unchanged. Rep 0 is cold and excluded from the steady set. Died reps remain in the attempt log and are excluded from the steady set; the probe continues through all 20 attempts so the surviving-rep count is measured. Evictions and churn are labelled beside every wall. The per-face and session bound is 120 seconds. The no-work dry run prints the resolved command, weight-file bytes, and 12 GB allocation budget before START. Output and temporary files stay on the root filesystem, not the quota-limited tmpfs.

Cloudy's fixed reads are: at least 12 steady reps allows the face percentage to stand on that median; fewer than 12 steady reps leaves llama31 PASS-UNVERIFIED and the board reports four verified clears plus one unverified, not five. Any mid-run allocation death is recorded as a memory-defect datum. Cloudy computes the percentage against the frozen denominator in `harness/pins/llama-anchors-9070xt-1209.json`; this terminal carries walls, counters, digests, steady count, and rc only.

The runner writes raw logs and JSON, then scrubbed copies, a terminal, and a manifest with tracked-copy and provenance digests. Both leak scopes must be zero. No PR, writing-leg battery, answer-key row, or anchor change is authorized by this pre-registration.

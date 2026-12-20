# R97 matrix-parity corrections

STATUS: R97_FILE_ONLY_MATRIX_PARITY_CORRECTION. No card run, build, PR merge, decode, answer-key change, vLLM touch, or anchor change.

The former ours 67.72 versus reference 66.01 level line compared mixed populations. Reference = 60.7487212 ms prefill mul_mat_q + 5.2581838 ms one-token decode matvec = 66.006905 ms mixed. Like-for-like prefill matrix work is FIX ~6-7 ms slower, not level. The tracked FIX re-read is 67.722449417 ms versus reference prefill 60.748721200 ms.

UPDATED SURFACES: GATE-CHANGELOG.md, R87 terminal and derived JSON, R88 terminal and analysis JSON, and the PR body. Raw exact-kernel rows are unchanged. Prior derived cells are preserved in pre-r97/.

WRAP DETECTOR: scripts/line_wrap_check.py returned rc=0 with 0 hits in 222 changed documents. The intentional dry-case directory returned rc=1 with 1 expected hit. The machine record is wrap-result.json.

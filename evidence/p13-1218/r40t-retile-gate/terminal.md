# R40t bitwise-gate terminal

STATUS=R40T_BITWISE_DEAD; RE_TILE_FAMILY=EVIDENCED_DEAD_AT_MECHANISM_LEVEL; IDENTITY=NOT_RUN; WALL=NOT_RUN; PAIRED_ARMS=SKIPPED.
SESSION=start_iso=2026-12-21T22:53:00Z; done_iso=2026-12-21T22:56:14Z; elapsed_s=194; cap_s=420; cap_stopped=0; rc=1.
BUILD=candidate_wheel_md5=75c5f97be5303944e53c61ee4466d2cc; candidate_source_head=c3040280d6c9d5325f47ab558d53e17120428efc; pr_source_head=ff7bb2589018cc079e375d65d5d44e89dc19fffc; repair_source=be75e0a26fa0d036a5c188467ae22f17a36f58e7.
BITWISE_GATE=pass:3; fail:8; cases:11; same_wheel:True; all_input_digests_match:True.
PRE_REGISTERED_READ: bitwise failures again mean the re-tile family is evidenced-dead at the mechanism level; no identity or wall arm was allowed to start.
ENVIRONMENT_CONTROL: flag0 ASSERTION=FAIL_VOID because the driver set MLX_ROCM_RETILE_ATTENTION=0 while the expected environment was empty; flag1 ASSERTION=PASS. This failure is disclosed, not hidden.
PER_CASE_EVIDENCE: sweep/compare.log contains all 11 per-case results with input and output checksums; sweep/flag0.log and sweep/flag1.log contain the per-arm environment prints.
TERMINAL_CORRECTION: the driver wrote only an elapsed line to terminal.md; the original is preserved as terminal-driver.md. This terminal is generated from the banked gate and session artifacts, with no new measurement.
RAW_SESSION: results/session.env; RAW_GATE: results/bitwise-gate.json; RAW_SWEEP: sweep/analysis.json.

# R203(b) discriminator provenance

INVENTORY_COUNT=590; INVENTORY= r200-lib-inventory.md5 and r200-lib-inventory.paths; PIN_PATH=/home/operator/r72-pr-target-20261221/mlx/lib/libmlx.so; PIN_MD5=637ff91e27b1ed966bec41335bd6e674.
ATTEMPT_1=start_iso=2026-12-22T21:31:45Z; done_iso=2026-12-22T21:31:46Z; elapsed_s=1; rc=1; cause=wheel MD5 mismatch from venv library 7d405d81a21a00659cf1dc50689459d8; record=attempt-1-session.env and one-rep-failed-driver.log.
ATTEMPT_2=start_iso=2026-12-22T21:31:52Z; done_iso=2026-12-22T21:31:56Z; elapsed_s=4; driver_rc=0; probe_main_rc=2 because the one-rep wrapper does not satisfy the five-rep complete predicate; output values present; record=one-rep-session.env and one-rep-driver.log.
ATTEMPT_3=start_iso=2026-12-22T21:36:30Z; done_iso=2026-12-22T21:36:35Z; elapsed_s=5; rc=0; complete=true; run_form=FIVE_REPETITION_IDENTITY_PROBE; record=five-session.env, five-driver.log, and five-result.json.
FIVE_REP_RESULT=stream adc48af7fc0a03dc; tokens [976,88835,540,52186,382,261,9800,3675] matched; logits fa9481807e1b8f01502dd875cc315c7dffeb4a11b4226c46d9aacb1017494089 versus stored db90f0326f0b0c001bde9c943805ac8646ecc875015cd7b23486d16c145c2fc4; job_form=identity_run_gen_tokens_1; PIN_STATUS=RUNNER_MOVED.
RAW_SOURCES=inventory, pin logs, result JSON, session records, and wrapper copied from Neon; text files were sanitized for fleet identifiers before commit.
STOP=DISCRIMINATOR_BANKED; Decode=FROZEN; PR=NONE; MERGE=NONE; ANCHOR=UNCHANGED; BOARD_RELABEL=NONE; VLLM=UNTOUCHED. No speed sentence; Cloudy computes percentages.

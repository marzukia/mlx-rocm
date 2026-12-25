# RULING-4495 — COPES-CHECK 4441

The R442 ruling is banked on the record branch after R441. The R441 snapshot is `evidence/p13-1218/r441-dependency-state/SNAPSHOT.log`, timestamp `2026-12-25T04:03:17Z`, label `SNAPSHOT`. No card artifact, build, graded run, PR head move, percentage, gate, anchor, or verdict change was made.

## Accepted findings

- GDN census scope: the seven-face GDN count was published over a three-face census. The four uncensused faces were `phi4-mini`, `llama31-8b`, `llama32-3b`, and `mistral-7b`. The R442 four-face census is banked at `evidence/p13-1218/r442-four-face-census/CENSUS.json`; every row carries the registry module and the complete `layer_types` list as content, not a sha-only row.
- Dependency liveness: the merged-projection liveness was asserted from a post-run snapshot, not a graded stamp. The graded records do not stamp the model library; the R441 snapshot is evidence about the later card state, not a run stamp.
- Output parity: the PR body sentence `the pinned output streams and score digests match on every graded arm` is FALSE as written. The accepted per-face finding is that only `mistral-7b` and `phi4-mini` print `stream_bank_match=true`, with five faces printing `false`. Raw arm-level false values remain preserved in the graded banks. The probe validity expression `complete + stream_stable + counter_layout_valid + count==8` never compares to an external pin, so parity could not have been detected.
- Shape scope: the earlier `shape-generic in head counts` line came from a kernel header and is retracted as measurement. The Metal gate hard-codes six head pairs at `mlx/backend/metal/gated_delta_update.cpp:34-37`; the HIP's own `supports_gdn_fused()` is declared and defined at `mlx/backend/rocm/primitives.cpp:13` and `mlx/backend/rocm/gated_delta_update.hip:831`, with no call site found in the record-head search.

## R441 dependency-state read

- The R431, R433, R434, and R435 `DRY.log` files all name `<HOME>/.venvs/mlx-rocm-p13/bin/python`; the resolved interpreter target is `/usr/bin/python3.14`. `/var/tmp/r309-python` exists.
- With the graded `PYTHONPATH`, import specs resolve `mlx_lm.generate`, `mlx_lm.models.gated_delta`, and `mlx_lm.models.qwen3_5` under `/var/tmp/r309-python`. The graded dependency `generate.py` MD5 is `4ad7ae0aa223e98f799cccc0f0149a0f`; its marker count is 1, and lines 450-452 read `"MLX_ROCM_PREFILL_CACHE_RELEASE", "0"`.
- The venv site-packages `generate.py` is a separate file with MD5 `b6d0fc6763a7cabedff830e8ea7ab1e7`; its marker count is 1, and line 450 reads `"MLX_ROCM_PREFILL_CACHE_RELEASE", "1"`. The snapshot preserves both file sets and does not interpret them as one environment.
- `p7_overlay.py` MD5 `745e050b2a07dff029fee5ff31c57ece` carries `OLD_INJECT` at lines 44-54 with default `"1"` at line 52, and `INJECT` at lines 56-76 with default `"0"` at lines 64-65. The header at line 12 says default OFF. The marker in `/var/tmp/r309-python` matches `INJECT`; the venv marker matches `OLD_INJECT`. No overlay edit was made.

## PR body hold and draft

- PR #21 head `3bb833cbf45aa097a0c6d6849f821dfe6e28f4d2` is unchanged; its body was not edited this round.
- Draft only, not applied: `Answers: internal output stability is proven on every graded arm; stored-key agreement is observed on two of seven faces; the model library was not stamped in the graded records.`

## Next-round instrument control

- New probe: `evidence/p13-1218/r442-copes-check-4441/scripts/r442_probe.py`, MD5 `143d66b8f34858c279314cef388c74fc`. Historical graded probe files are unchanged.
- Every arm prints MD5s for the resolved `generate.py`, resolved model file, and available patched dependency files, and echoes the environment knobs. Required absent knobs are emitted as null; missing required knobs or library stamps make `instrument_provenance.status` `UNPROVEN`, and `valid` includes that status.
- Required knobs are `MLX_ROCM_PREFILL_CACHE_RELEASE`, `MLX_GDN_FUSE_MODEL`, `PYTHONPATH`, `R70_EXPECTED_SO_MD5`, and `R70_OUTPUT_GATE`.
- Syntax compilation and isolated complete/missing stamp tests passed; no graded run was performed.

## Source references

- `scripts/build.sh:40` calls `scripts/p7_overlay.py`; that file is absent at PR #21 head `3bb833cb`. The record branch's separate copy was not edited.
- `mlx/backend/rocm/primitives.cpp:78-80` contains the shape-generic header wording; `mlx/backend/metal/gated_delta_update.cpp:34-37` contains the six supported head pairs.

## RULING-4496 — COPES-CHECK 4443 addendum

- R441/R442 acceptance is verified at the artifact. The graded launchers explicitly export `MLX_ROCM_PREFILL_CACHE_RELEASE=0` at `r431_run.sh:80`, `r433_run.sh:78`, `r434_run.sh:75`, and `r435_run.sh:75`. The preserved graded outputs contain 360 `P7-PREFILL-CACHE-RELEASE resolved=OFF knob=0` lines and zero `resolved=ON` lines: R431 180 (48 attempt-1 + 24 preflight + 108 clean), R433 84, R434 48, R435 48. The shared memory-release patch was live as a file (marker count 1, default 0) but did not fire in the graded region; the six-faces claim holds on measurement, not on the two-file argument.
- Latent defect, with no edit this round and riding with the R432 decision: the graded copy MD5 `4ad7ae0a...` has default 0 (`INJECT`, lines 56-76), while the venv copy MD5 `b6d0fc67...` has default 1 (`OLD_INJECT`, lines 44-54). A fresh PR build applies the OFF variant while the box's other copy carries the ON variant; one script, two shipped behaviours, silent.
- Body edit applied as one REST PATCH: before 8891 bytes, after 9317 bytes, delta +426; PR head remains `3bb833cbf45aa097a0c6d6849f821dfe6e28f4d2`; exact body verification rc=0. The new body line-wrap detector rc=0. The leak detector at PR head `3bb833cb` reports tree 341 lines, diff 306 lines, and engine tree/diff 8; count-only results are in `evidence/p13-1218/r443-copes-check-4443/LEAK-COUNT.txt`, and the write metadata is in `BODY-EDIT.json`.
- No percentage, gate, anchor, or PR head move was made.

## RULING-4497 — COPES-CHECK 4445 addendum

- Stale proof bank: the R444 citation named `evidence/p13-1218/r72-g5-attempt2/`, whose `provenance.json` carries board digest `7f741814...` and candidate digest `6552c324...` from the 2026-12-20-era build. It is historical context only and is not proof for the current build.
- Current-build proof: library `30e465268d539206082cfb8a48d07702` is present in `r431-graded-region/attempt2-clean/` and `r433-reproducibility/attempt1-clean/`. The `mistral-7b` and `llama31-8b` arms each have 11 timed repetitions with `complete=True` and `valid=True`: four arms, 44 repetitions, zero mid-run allocation failures. Peak device memory is 14.36-14.53 GB on a 17.10 GB card. Raw counts and digests are banked at `evidence/p13-1218/r445-copes-check-4445/R445-EVIDENCE.log`.
- Control: a proof bank cited in a body sentence must carry the same library digest as the numbers in that sentence. `scripts/proof_bank_digest_check.py` checks the library-bearing citation against `DRY.log`, `provenance.json`, and result JSON rather than the folder name. The two current banks pass with rc=0; the stale `r72-g5-attempt2` negative case fails with rc=1. Control output is banked at `evidence/p13-1218/r445-copes-check-4445/PROOF-BANK-CONTROL.log`.
- Body edit: one REST PATCH replaced the crash bullet with the current-build evidence. Before 9576 bytes, after 9752 bytes, delta +176; exact body verification rc=0. PR #21 had already merged externally at `2026-12-25T04:16:47Z`; its closed/merged state and head `3bb833cb` were preserved. The new body line-wrap detector rc=0. PR-head leak counts are tree 341, diff 306, engine tree/diff 8, banked count-only at `evidence/p13-1218/r445-copes-check-4445/LEAK-COUNT.txt`.
- No verdict, percentage, gate, anchor, or PR head move was made.

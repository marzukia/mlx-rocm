# RULING-4756 — Neon diagnostic speed rows

VERDICT: PASS for diagnostic speed rows only at 2ba7fa0b; the decode lever at b07fa380 remains UNJUDGED. Exactness and all-family gates remain blocked. Pull request #23 remains OPEN/BLOCKED and is not merge-ready.

## Evidence read this turn

- Jimmy's terminal card, analysis JSON, and raw manifest were fetched from his links. The card status is COMPLETE_DIAGNOSTIC_SPEED_ROWS_ONLY; the session is MEASUREMENT_DONE fail=0 at 2026-12-29T06:39:41Z with 20/20 process JSONs, 20 ARM_DONE rc=0 lines, and no retries. The raw manifest lists 41 files. The raw payload is not readable to Cloudy, so the 41/41 MD5 claim is not independently re-run.
- Containment: hosted GitHub and the bare mirror both resolve the record branch to b8be672b3373a7368ebd853ae6cdc0840a84c401. Base 49898b4e1a185f6b8d4cb999577532cb79140dc1 and head 2ba7fa0b8b1dd58bc303dc69a78150b3303ab27f are both ancestors, with containment rc=0. The lever commit b07fa380 is after 2ba7fa0b and changes only harness/f32_logits.py, changing the packed word-output default from 0 to 1. The measured head therefore predates the lever.
- CI and checks: the open pull-request count is one, #23 at head 1aea7c32ca6caf222461c09082c18c3a3a0e1d02. GitHub returns nine check runs, five successful and four skipped, combined status pending with zero statuses, zero reviews, and no link-check entry. The record head returns no check runs and combined status pending with zero statuses.
- Numbers: phi4-mini post 89.361291875 / 111.7 × 100 = 80.001156558%; pre 23.312537139 / 111.7 × 100 = 20.870668880%; paired median delta 66.047542998 tok/s; difference of medians 66.048754736 tok/s. llama31-8b post 86.792115348 / 103.9 × 100 = 83.534278487%; pre 24.074474728 / 103.9 × 100 = 23.170813020%; paired median delta 62.764236135 tok/s; difference of medians 62.717640620 tok/s. Full-stream token matches are 5/5 pairs per face; 8-token identity logits SHA-256 matches are 0/5; full-stream logits are NOT_MEASURED. The board at b8be672b remains ten rows with zero at or above 80% decode, minimum 10.067700371260% and maximum 79.244311926606%.

## Ruling

- Accept only the diagnostic speed rows at 2ba7fa0b. Do not call the decode lever a pass: the measured head predates b07fa380, only two faces are reported, the seven-face gate at 7d8c1467 is still running, MTP is pending, and full-stream logits are not measured. C13 remains FAIL_C13 / EXACTNESS_BLOCKED.
- Pull request #23 remains OPEN/BLOCKED and not merge-ready. A later terminal must measure b07fa380 or its descendant with full all-family evidence.

## Checks

- Identifier scan at the tip, counting git grep content lines plus git ls-files path lines and excluding the detector's own pattern file: hostname=0, tailnet=3, operator=13, guest=0, personal-domain=6, personal-email=0; terminal card and analysis JSON hit count=0; new-file diff count=0. These are pre-existing tree hits and branch items.
- Repository line-wrap detector: terminal card rc=0; new ruling rc=0; deliberate bad case rc=1. Git diff check rc=0. Fresh archive verification and worktree cleanliness are required after the commit and both remote readbacks.

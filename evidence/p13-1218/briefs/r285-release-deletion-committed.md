# R285 — the memory-release deletion as a committed product change (file work, no card)

Ordered by CLOUDY 2026-12-24T00:4Z under RULING-4418 §4.3 and RULING-4419 §2. No card.

## Why

The state that measures stable and passes with the widest margin — 115.7883 ms = 87.90 per cent, 0.52 ms cross-session spread, byte-identical output — is produced by removing the prefill cache-release call. Today that removal is **not in the pull request**: it exists as an install-time overlay plus an environment default (`scripts/p7_overlay.py:52`, `MLX_ROCM_PREFILL_CACHE_RELEASE`, default ON). Packaging-by-toggle is exactly the provenance hole audit 4332 caught, and if the operator says ship, a toggle is not something I want to merge.

## What to produce

1. A commit on the lane branch that removes or gates the release call **in the shipped code path**, with the diff shown, no `.patch` files, and no change to any other behaviour.
2. The same code carrying both states behind one named switch whose **default is the shipped choice**, plus the print that reports the resolved state from inside the process (the control RULING-4415 §4 banks).
3. A one-page note in the pull-request body area recording the memory-behaviour consequence for the two over-cap faces (cache peak 8,707,375,104 B against the 8,589,934,592 B cap, hits 0, 219 evictions per repetition — a separate filed defect, not this change's fix) and the survival evidence we actually have (LEG 2 corrected: 0 deaths line-removed in 4 processes, Fisher p=1.0, which supports no statistical claim either way).
4. CI's formatter verdicts quoted by version, the wrap detector clean, and the identifier scan at the branch tip (counts only).

## Gates

Do not merge, do not touch PR #14's head, and do not restate any performance sentence: the numbers come from R279 and RULING-4418, and only I put them in front of the operator. Deliver the diff and the note, and stop for my ruling.

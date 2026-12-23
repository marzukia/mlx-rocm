# R245 graded-window result

Status: COMPLETE. Board complete: true. Executed arms: 12 of 12. Elapsed: 80.667871 seconds. Start: 2026-12-23T09:00:49Z; done: 2026-12-23T09:02:10Z.

No build and no reference-engine run occurred. Decode is frozen, anchors are unchanged, vLLM is untouched, and PR state is unchanged. The cause line is `CAUSE=UNNAMED`.

## Round results

- Round 1: control 141.866162 ms; candidate 129.645598 ms; delta -12.220564 ms; closing control 147.224496 ms; control SEM 0.971454 ms; graded false; wall quote UNQUOTED_INSTRUMENT_FINDING.
- Round 2: control 142.744726 ms; candidate 129.417977 ms; delta -13.326749 ms; closing control 146.307851 ms; control SEM 1.321470 ms; graded false; wall quote UNQUOTED_INSTRUMENT_FINDING.
- Round 3: control 145.260588 ms; candidate 130.595605 ms; delta -14.664983 ms; closing control 145.848631 ms; control SEM 0.936008 ms; graded false; wall quote UNQUOTED_INSTRUMENT_FINDING.

## Pre-registered reads

- (a) false; graded round: NONE.
- (b) false; all control slow: true; shifts overlap: false.
- (c) true; rounds disagree: true; instrument finding.
- (d) false; output move: false.
- (e) false; death or failure: false.
- Control-ratio corrected estimate: NOT_PRESENT because read (b) is not met.

## Executed order

EXECUTED_ARM_ORDER=["1:round-1-warmup-control-window-A-phi4-mini", "2:round-1-control-window-A-phi4-mini", "3:round-1-candidate-window-A-phi4-mini", "4:round-1-closing-control-window-A-phi4-mini", "5:round-2-warmup-control-window-A-phi4-mini", "6:round-2-candidate-window-A-phi4-mini", "7:round-2-control-window-A-phi4-mini", "8:round-2-closing-control-window-A-phi4-mini", "9:round-3-warmup-control-window-A-phi4-mini", "10:round-3-control-window-A-phi4-mini", "11:round-3-candidate-window-A-phi4-mini", "12:round-3-closing-control-window-A-phi4-mini"]

Raw per-repetition walls, cache counters, device snapshots, driver MD5s, identities, and enriched per-arm JSON are under `attempt1/`. Derived arm logs are under `arm-logs/`.

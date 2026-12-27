# R284 runner gate evidence

Dry mode only; no measurement process was launched.

The five planted cases are in `dry-cases.json`, with the actual finalizer terminal and finalize log beside each case.

Every case returned finalizer exit 2, published `UNRESOLVED`, named its failed branch, masked the numeric median, and left no numeric median in the terminal.

`replay-summary.json` records the successful replay of the banked R279 raw JSON. The phi4-mini aggregate medians are 121.88054446596652 ms for six PRESENT processes and 115.7882830593735 ms for three REMOVED processes.

`exit-path/` records a forced pre-measurement failure whose session contains `active_card_elapsed_s=0`.

`threshold-check.json` records a known-good synthetic case, the 1.5 ms yardstick failure, and the percentage failure.

`provenance.json` records before and after runner digests and the unchanged frozen probe digest.

`formatter.json` records the pinned Black 26.1.0 and isort 7.0.0 checks from clean worktree `2ea5761a`; both exited 0.

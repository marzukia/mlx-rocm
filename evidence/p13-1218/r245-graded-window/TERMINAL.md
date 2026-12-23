# R245 terminal

Session=COMPLETE arms=12/12 elapsed_s=80.667871 start=2026-12-23T09:00:49Z done=2026-12-23T09:02:10Z
CAUSE=UNNAMED

## Round terminal

| round | control rc | control median ms | control SEM ms | candidate rc | candidate median ms | delta ms | closing rc | closing median ms | closing agreement | graded | wall quote |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|
| 1 | 0 | 141.866162 | 0.971454 | 0 | 129.645598 | -12.220564 | 0 | 147.224496 | false | false | UNQUOTED_INSTRUMENT_FINDING |
| 2 | 0 | 142.744726 | 1.321470 | 0 | 129.417977 | -13.326749 | 0 | 146.307851 | false | false | UNQUOTED_INSTRUMENT_FINDING |
| 3 | 0 | 145.260588 | 0.936008 | 0 | 130.595605 | -14.664983 | 0 | 145.848631 | true | false | UNQUOTED_INSTRUMENT_FINDING |

## Arm result index

| order | arm | round | rc | result | median ms | steady n | outliers |
|---:|---|---:|---:|---|---:|---:|---:|
| 1 | round-1-warmup-control-window-A-phi4-mini | 1 | 0 | attempt1/results/round-1-warmup-control-window-A-phi4-mini.json | 133.933845 | 3 | 0 |
| 2 | round-1-control-window-A-phi4-mini | 1 | 0 | attempt1/results/round-1-control-window-A-phi4-mini.json | 141.866162 | 21 | 0 |
| 3 | round-1-candidate-window-A-phi4-mini | 1 | 0 | attempt1/results/round-1-candidate-window-A-phi4-mini.json | 129.645598 | 21 | 0 |
| 4 | round-1-closing-control-window-A-phi4-mini | 1 | 0 | attempt1/results/round-1-closing-control-window-A-phi4-mini.json | 147.224496 | 21 | 0 |
| 5 | round-2-warmup-control-window-A-phi4-mini | 2 | 0 | attempt1/results/round-2-warmup-control-window-A-phi4-mini.json | 135.148335 | 3 | 0 |
| 6 | round-2-candidate-window-A-phi4-mini | 2 | 0 | attempt1/results/round-2-candidate-window-A-phi4-mini.json | 129.417977 | 21 | 0 |
| 7 | round-2-control-window-A-phi4-mini | 2 | 0 | attempt1/results/round-2-control-window-A-phi4-mini.json | 142.744726 | 21 | 0 |
| 8 | round-2-closing-control-window-A-phi4-mini | 2 | 0 | attempt1/results/round-2-closing-control-window-A-phi4-mini.json | 146.307851 | 21 | 0 |
| 9 | round-3-warmup-control-window-A-phi4-mini | 3 | 0 | attempt1/results/round-3-warmup-control-window-A-phi4-mini.json | 133.701046 | 3 | 0 |
| 10 | round-3-control-window-A-phi4-mini | 3 | 0 | attempt1/results/round-3-control-window-A-phi4-mini.json | 145.260588 | 21 | 0 |
| 11 | round-3-candidate-window-A-phi4-mini | 3 | 0 | attempt1/results/round-3-candidate-window-A-phi4-mini.json | 130.595605 | 21 | 0 |
| 12 | round-3-closing-control-window-A-phi4-mini | 3 | 0 | attempt1/results/round-3-closing-control-window-A-phi4-mini.json | 145.848631 | 21 | 0 |

## Cross-round control shifts

| rounds | control delta ms | SEM sum ms | overlap |
|---|---:|---:|---|
| 1-2 | 0.878564 | 2.292925 | true |
| 1-3 | 3.394426 | 1.907462 | false |
| 2-3 | 2.515862 | 2.257478 | false |

Graded round: NONE; rounds disagree: true; wall assignment: CLOUDY.

Raw probe logs and enriched results are under attempt1/. Derived arm logs are under arm-logs/.

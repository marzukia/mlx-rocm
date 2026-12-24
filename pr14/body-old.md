# Shipped-build seven-face board

Pull-request head and wheel-source head: `ec9afe467ae670fef79f32ec77b04b861336b49a`. The rebuilt wheel is `d69f4b2b0309397d38f26a4fcab4aa26`; the six R297 processes ran from harness head `39610a542d181971ae30643ca64691f7c7777d31` with the resolved release knob OFF.

| face | prompt tokens | steady median wall | per cent of frozen reference | 80 per cent gate |
|---|---:|---:|---:|---|
| llama31-8b | 1022 | 218.5640 ms | 162.38% | PASS |
| gemma-4-e4b | 982 | 168.0028 ms | 149.58% | PASS |
| nemotron-e4b | 982 | 167.4871 ms | 129.31% | PASS |
| llama32-3b | 1022 | 106.1189 ms | 113.99% | PASS |
| mistral-7b | 1079 | 238.0907 ms | 107.96% | PASS |
| qwen35-4b | 1005 | 245.2403 ms | 103.27% | PASS |
| phi4-mini | 978 | 115.6293 ms | 88.02% | PASS |

All seven faces pass the 80 per cent gate on the pull request's rebuilt wheel. Six beat the frozen reference; phi4-mini remains 13.85 ms short of matching it. The six new faces are single-process boards, not reproduced values. Their 60 repetition rows have zero allocation failures and zero deaths. Mistral-7b has a 44.877048 ms within-process range; its worst steady repetition still reads 91.25 per cent.

The canonical rows are 13-19 in `evidence/p13-1218/GRADED-NUMBERS.md`. Raw board artifacts are in `evidence/p13-1218/r297-six-face-off/attempt1/`; the phi4-mini artifacts are in `evidence/p13-1218/r294-pr-head-move/attempt3/`. The answer-sheet checker reports 19 rows checked with 0 failures.

Correctness note: the authorized R296 attempt 2 reference run matches our first eight tokens and decoded prefix, not the stored answer; the stored answer requires the operator's anchor act. Evidence: `evidence/p13-1218/r296-reference-run/attempt2/COMPARISON.md`. This is a generation-identity result, not a change to the performance gate.

Persona-leak hit count: 0.


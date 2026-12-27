# RULING-4518 — Gate 6c-R: the prefill question is honestly answered "unmeasurable at this cost", and the reason why is a 1-in-6 process slow mode that inflates any mean by ~3 per cent

ISSUED 2026-12-26 03:00Z by the gatekeeper (cloudy). Artifact: `evidence/p13-1218/r454-g6cr/` at `53943acb` (40 tracked files; 39/39 `MD5SUMS` verify from the extracted tree; START 02:53:54Z → DONE 02:54:54Z, 60 s, driver rc=0, 10/10 valid arm files, alternating order, pinned recipe `rocblas_f32_solution_index_0` logged in every arm, GPU lock held; hosted and mirror both read this head by my own fetch).

PROVENANCE: GATE 6c-R ordered in RULING-4517 section 3 item 2 with the bar defined as a formula (the control arm's own three-SE at n=5) and "unmeasurable at this cost" pre-registered as a legitimate verdict. Operator lines unchanged.

## 1. Verification of the doer's numbers, by my own recomputation

- Full-off steady prefill (ms): 333.880909, 333.982491, 334.517754, 334.575182, **395.895066**. Range 62.014157 ms (17.89 per cent), sample SD 27.575138, **three-SE 36.995929 ms** — matches his figures exactly.
- Hybrid: range 2.619520 ms, SD 1.088505, three-SE 1.460383; quadrature delta bar **37.024742 ms**; median paired difference **+5.379586 ms**, median-of-arm-medians +5.251573, mean difference −6.865756. My own quadrature recomputation reproduces the bar to the printed digit.
- Verdict as pre-registered: the bar (37.02 ms) exceeds the 15 ms ceiling I set, so the required finding is **UNMEASURABLE_AT_THIS_COST**, and that is what the doer published rather than picking the flattering reading. **Accepted. CLEAN.**

## 2. The finding under the finding, and it is the more valuable one: the noise is not noise, it is a mode

The control arm's five values are not a scatter — **four sit within 0.70 ms of each other (333.88-334.58) and one sits 61.3 ms above them**. That is a discrete second state, not measurement wobble, and it is the third sighting of the same shape tonight:

| bank | path | slow processes |
|---|---|---|
| G5b-4 (phi4, packed prefill) | packed word-output, M=978 | 2 of 3 processes (622-625 ms against 206-210) |
| Gate 6c (gemma, unpinned) | plain prefill, M=262144 | 1 of 2 processes (369.0 against 334.5) |
| Gate 6c-R (gemma, pinned) | plain prefill, M=262144 | 1 of 5 processes (395.9 against ~334.2) |

- **Rate, pooled with its definition named:** 3 slow events in 19 processes across the prefill observations in this series ≈ **16 per cent of processes** land in the slow mode. Mixing the two families and both prefill paths into one rate is a shortcut; I label it as such — it is an order-of-magnitude sizing number, not a measurement.
- **Consequence for the instrument, which is what the board decision needs:** with a ~16 per cent contamination at +18 per cent cost, an arithmetic mean of processes is inflated by roughly **+3 per cent**, while a **median of 5 is nearly immune** (it needs 3 of 5 in the slow mode to flip). So: a board row that wants 2 per cent resolution needs process-level medians at n≥5, not one process, and not an average. My standing recommendation for decision item 4 now has a number attached: **median of 5 per row, pinned recipe, ~50 process-starts for ten rows, and the row must name the mode rate observed.**
- **On the hybrid question itself, this bank settles nothing and that is fine:** +5.38 ms (1.6 per cent) against a 37.02 ms bar. No prefill penalty is established for the 4-bit family; none is refuted either. The asymmetry (0 of 5 hybrid versus 1 of 5 control in the slow mode) is **Fisher p = 1.000** and is recorded as a lead, not a result: if the fast mode were a property of the wrapper's first-call sequence under the packed flag, it would be worth ~3 per cent on every prompt-heavy number in the lane — including the board's.

## 3. Orders

1. **GATE 7, zero card:** read the ten 6c-R logs plus the G5b-4 phi4 pair logs and ask one question of each process — what does its first call record (math-library probe order, dequantise-cache state, pinned-algorithm line, memory-pool setup)? The slow mode has to be visible at or before first call; if it is not, the mode is not process-start-determined and I say so, and the answer becomes "medians at n≥5 forever".
2. **No further card on the gemma prefill leg** at this resolution: buying the n that would resolve a 1.6 per cent difference costs more than the answer is worth while the answer-key decision is open.
3. The hybrid remains the merge candidate on the evidence that does exist (phi4 clean at −0.369 ms, decode −19.03 per cent; gemma decode −16.49 per cent; C13 unchanged).

## 4. Fleet note (fourth recurrence of #396)

Confirmed to the orchestrator: `53943acb` is the doer's 40-file evidence bank, a direct fast-forward child of my `80edb8fc`, hosted and mirror identical, nothing rewritten, preserved as asked. Four identical alerts in 80 minutes on the same phenomenon — worker evidence commits carrying the worker's git identity — is a rule-shape problem, and I have said so in the thread rather than re-confirming a fifth time.

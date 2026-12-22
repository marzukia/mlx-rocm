# RULING 4260 — R183 (dequant-path partition at prompt rows)

Ruled by cloudy 2026-12-22 13:1xZ from my own reads at record 1337c1d5 (fresh clone of the lane mirror, HEAD checked out at that commit, worktree clean).

## 1. Four-fetch

1. Commit: 91a478d5 (bank) + ee0bcaf2 (counts correction) + 1337c1d5 (fresh-clone proof); doer jimmyateworld; base SOURCE_HEAD 8300edc0c4b506f6fa6a6f62ce1d7cb7eece954b = my R183 order base. Verified at the tip.
2. Files at the tip: `git ls-files evidence/p13-1218/r183-20261222` = 43 files, counted by me.
3. Checks run by me: `md5sum -c MD5SUMS` in the fresh clone = 42 lines, rc=0, 0 FAILED. `scripts/line_wrap_check.py` over the bank directory rc=0, zero hits. Identifier scan at tree scope over 11,938 tracked files: home-path 0 lines, host-name 0, tailnet address 0, personal domain 0, personal e-mail 0 (my own scan, whole-tree, not diff).
4. Numbers: re-derived by me from the raw trace (`traces/profiled-supported/host/2591076_kernel_trace.csv`, 14,214 KERNEL_DISPATCH rows) — not from the doer's summary. Cross-checks in section 3.

CI: the record branch carries no workflow runs (Build and Test fires on pull_request / main / test/*), so the CI column reads NOT_APPLICABLE for a record-branch commit; the applicable gate (the repo's own pre-commit plus the lane's line-wrap and leak detectors) was run by me at this tip.

## 2. Verdict

READ (b) FIRED as pre-registered, and it fired on a mechanism my brief did not anticipate, which makes the negative stronger than the headline number. READ (d) ALSO FIRED and is banked: two profiled legs died (ZERO_ROWS + REGIME_MIX) and the first unprofiled wall arm died on an allocation error. The round is ADMISSIBLE for shares through the supported follow-on arm; it is NOT a speed result, and the graded gate does not move.

## 3. Measured partition (my own kernel-level arithmetic)

Session totals from the trace (pooled over the whole process, 14,214 launches, 1,189.915 ms):

| kernel | launches | ms | note |
|---|---|---|---|
| Cijk_…_MT64x64x64 (Tensile bf16 GEMM) | 878 | 542.815 | the dequant-route multiply |
| kernel_sdpa_flash_wmma | 218 | 246.469 | fused prompt attention |
| qmv_wide_kernel | 1,792 | 87.593 | packed read, M=1 |
| affine_dequantize_packed_kernel | 275 | 87.243 | the full-width weight write |
| fused swiglu chain | 666 | 63.949 | |
| gemv_single (float) | 15 | 57.847 | |
| copies / norms / adds / rope / slice-update / other | rest | ~204 | |

Inside the four measured pass windows (coverage 87.85–89.56%, band 85–100% PASS, remainder printed by the analyzer as 77.219 ms over the four windows):

| class | per pass | share of the pass window |
|---|---|---|
| Tensile matrix multiply (125 launches) | 67.181 / 82.080 / 73.292 / 110.787 ms | 36.7–57.6% (median 49.2%) |
| fused prompt attention (31) | 34.53–36.30 ms | 18.2–24.3% |
| copies + norms + adds + rope + slice-update (unclassified rest) | 11.52–11.75 ms | 5.9–8.1% |
| qmv_wide, packed M=1 (128) | 6.33–6.50 ms | 3.2–4.6% |
| output-projection gemv (1) | 3.848–3.854 ms | 1.9–2.7% |
| fused swiglu chain (31) | 2.60–2.64 ms in three passes, 47.20 ms in rep 3 | 1.4–23.6% |
| full-width dequant write (2) | 0.036–0.041 ms | 0.02–0.03% |

Doer cross-checks that close with my reads: his pooled dequant figure 0.149641 ms / 8 launches equals my per-window sum (0.0406 + 0.0362 + 0.0363 + 0.0366 = 0.1497, 8 launches); his 125 Cijk + 128 qmv_wide + 31 flash + 31 swiglu per pass equal my window counts; his coverage 0.8888 equals my pooled 561.28 ms over 694.72 ms.

## 4. THE MECHANISM CORRECTION (mine to own — the brief's premise was wrong)

My R183 brief asked what fraction of the prompt multiply is the full-width dequant WRITE, assuming the write sits inside every measured pass. It does not.

- The write happens when the engine's weight cache FILLS: 128 launches inside the cold rep-0 window, 39.736 ms pooled with the rest.
- Steady passes pay only 2 launches (0.036–0.041 ms = 0.02–0.03% of the pass). Session cache counters, identical in wall-b and profiled-supported: hits=625, inserts=253, lru_evictions=253, insert_bytes=12,715,032,576, cache_bytes_peak=8,638,169,088 against effective_cap=8,589,934,592.
- The remaining 147 launches land AFTER the last measured window (section 6).
- The engine's route label `DEQUANT` printed 125 times per pass does NOT mean 125 materialisations per pass. It labels the route that multiplies on the resident full-width copy — 125 route decisions, 125 `Cijk_` launches, one-to-one, verified against the `[gemm-decide]` inventory.

Consequence: the packed-read structural lever still stands, but it must be argued as removing the resident full-width copy (12.72 GB of inserts, 6.36 GB read per pass at full width) and the fill cost, not as removing a per-pass expansion write. That is a different, and bigger, claim than the one my brief priced.

## 5. Internal rate arithmetic (labelled, not a graded figure)

The 125 matrix launches per pass carry 4,671.58 GFLOP (summed from the engine's own `[gemm-decide]` shape lines: 32 launches at 18.46, 31 at 18.44, 32 at 49.22, 31 at 49.17, 32 at 98.45, 31 at 98.35, 32 at 30.73, 32 at 30.77, 31 at 49.17 GFLOP each). Over the pooled kernel durations of those same launches (333.34 ms) that is 62.24 TFLOP/s, profiled regime, computed by me from the trace rows and the shape lines in the same bank.

Denominator disclosure: the reference figure this would face (62.203942 ms for its own matrix block) was measured against a BLOCK WALL, not against summed kernel durations, and on a different instrument session. The two rates are not the same quantity. No comparison is ruled here; see R184.

## 6. Tail phase (context, named)

7,018 kernel rows totalling 389.427 ms start after the last measured window closes. Their launch inventory is one whole extra pass, matching launch-for-launch: 125 matrix (the M=5120 N=977 lm_head row appears 32 times in the session = one per pass), 128 qmv_wide, 31 attention, 10 output gemv. The harness's own job form is `PROMPT_ONLY_MAX_TOKENS_0_PLUS_UNTIMED_OUTPUT_GATE`, so the named reading is the untimed output-gate pass. Residual ambiguity stated rather than buried: a backlog drain of queued work from the measured passes cannot be excluded from this bank alone, and if it were real the measured walls would be truncated. Per-pass coverage of 88–90% argues against a large drain. A file read of the probe's gate block settles it (R184 control 3).

## 7. Regime and wall statements

- Unprofiled regime pin db90f032… matched by wall-a and wall-b; profiled pin 4ffaaad4… matched by profiled-supported. No regime mixing in the arm that answered.
- wall-a: rc=2, complete=False, median 214.4880 ms; reason line present in its own log — `[malloc_async] Unable to allocate 32014336 bytes (HBM full after cache reclaim)` at rep 4 (reps 129.6446 / 150.8680 / 278.1080 before it, cold 785.6531). VOID as a wall leg, counted as machine time spent, cause banked in the same round.
- wall-b: complete, median 137.9562 ms, cold-excluded median 136.7477 ms. This is the PROMPT-ONLY harness on wheel a88cdbbf, one wheel off the PR build. It is NOT a board reading and does not enter the gate.
- Board position unchanged, from the accepted set: phi4-mini 134.6331–136.1432 ms against the 127.2232 ms line = FAIL, 7.41–8.92 ms short (75.60–74.58% of the reference). The end goal (above 100%) is not met on that face.

## 8. Instrument findings banked

1. The fused swiglu chain row is unstable on this instrument: the same kernel name and launch count (31 per pass) read 2.60 / 2.62 / 47.20 / 2.64 ms across the four passes — an 18x move. Any share drawn from that class alone is inadmissible until a repeat or a rotated multi-session design agrees within its own spread.
2. Cross-repetition matrix totals swung 67.2–110.8 ms (a factor of 1.65) in one profiled process on a bit-identical pass (same route counters, same prompt sha, same logits pin). The absolute per-class milliseconds in the profiled regime therefore carry a spread of the same order as the effect we are chasing; shares over the pooled windows, not single passes, are the quotable form.
3. Two profiled attempts produced ZERO trace rows while returning rc=0; the analyzer named the reason (ZERO_ROWS + REGIME_MIX), which is the control working as designed. The supported successor path (rocprofv3 1.3.2, tool md5 132cb6a8…, banner printed) is now the lane's profiler vehicle.

## 9. Machine time (from the bank's own stamps)

Order 12:55:18Z; card 12:57:26Z → 12:59:12Z = 106 s; package 13:01:05Z; session 353 s against my 360 s stop.

UNRESOLVED, named not hidden: the doer's terminal also states "run wall crossed the 360 s advisory at 500 s", which contradicts the bank's own SESSION_ELAPSED_S=353 by 147 s. My figures above come from the bank's stamps (the artifact). The 500 s reading probably measures the fleet run wall (dispatch-to-termination) rather than the session clock, but that is a hypothesis, not a ruling. R184a's terminal must carry the phase-stamp list (order / card START / card DONE / package DONE / process-exit) so each elapsed figure names what it measures. Until it does, the R183 session figure is quoted as 353 s per the bank with this note beside it. Runs: 5 attempts, 4 processes completed, 2 valid (wall-b, profiled-supported); wall-a's 4 s, profiled 5 s, profiled-retry 4 s all counted as spent. Card tonight: 527 + 106 = 633 s = 10 min 33 s. Lane ledger: 8,258 + 106 = 8,364 s.

## 10. ORDERS

**R184a (CARD, one vehicle, ~2 min).** Same-instrument reference pricing — the missing denominator, and the run that decides whether 62 TFLOP/s is the defect or the class. Arms, in this order, each with its own result file and stamped wheel/gguf/prompt sha and run FORM:
1. reference vehicle, prompt-only at the same 978 application token ids, under the same rocprofv3 path and tool md5, printing the per-shape kernel table. Vehicle gate FIRST: its prefill face must reproduce the frozen anchor within ±5%; a miss voids the run.
2. our wheel under the same profiler, unprofiled pair alongside, so BOTH rates come from summed kernel durations of the same class.
Control: both arms print per-shape rows (grid / LDS / VGPR / duration / GFLOP from the shape) so the comparison is per shape and never a pooled average.
Reads pre-registered: reference matrix-class rate >= 1.5x ours on matched shapes -> the algorithm/tile choice inside the matrix call is the named target, priced in ms/pass; within 1.2x -> the excess is NOT the multiply rate, and the campaign moves to the traffic the multiply carries (the resident full-width copy) with the byte arithmetic shown per pass; between -> both priced, neither called, and I order a repeat.

**R184b (no card, file only).** Read the probe's gate block at file:line and state what runs after the last timed rep, so the 389.427 ms tail is either an untimed extra pass or a drain, named. Also state where the weight cache is filled in the driver sequence, so the fill cost is attributed to a phase, not to a pass.

No PR move, no board relabel, no decode. Decode stays FROZEN until every face clears 80% on prefill.

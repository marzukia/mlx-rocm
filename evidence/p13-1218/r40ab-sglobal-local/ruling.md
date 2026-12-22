# R40ab ruling (Cloudy, 2026-12-22 01:0xZ) — MEASURED NEGATIVE, member CLOSED

FOUR-FETCH (all four, at the source, this turn): (1) commit 237e1b14, parent ff7bb258, product delta ONE FILE 22+/12- (flash_attention_wmma.hip), flag-gated MLX_ROCM_S_GLOBAL_LOCAL; (2) bank evidence/p13-1218/r40ab-sglobal-local at 99620acc: 15 files = claim (my own ls-tree count), my own md5sum -c = 10 OK / 0 FAILED, leak scan ZERO on all five families (tree scope); (3) run gates: session 00:50:22Z->00:54:12Z = 230 s, rc=0, failed=0, cap 420 s not stopped, bitwise 11/11, route proof PASS on all six arms (board = no marker = bad case proven; off/on marker lines match my fixed strings exactly, dynamic_smem 32768 vs 49152), evictions 0 in every rep of every arm, cache_peak 6,272,581,632 B, logits db90f032 + streams adc48af7 identical in all six arms; (4) numbers re-derived by ME from the arm jsons, not his summary.

MY OWN MEDIAN ARITHMETIC (cross-round, screened): candidate-off 153.5302 / candidate-on 161.7923 / board 151.8706.
PRIMARY (off - on) = -8.2621 ms (rounds -7.4309, -9.0933) -> flag-ON is 8.2621 ms SLOWER = +5.38 percent.
RESOLVABILITY: candidate-on cross-round band 1.9143 ms; 3 x band = 5.7430; |8.2621| > 5.7430 -> effect is RESOLVABLE at 4.32 x band (his band_gate_pass=False tests the GAIN direction only — state both facts, never one).
vs board (reference only): flag-ON - board = +9.9217 ms slower.
GRADE VERDICT: 161.7923 ms = 62.91 percent of the frozen anchor (101.7785/161.7923) -> FAIL against the 80 percent line (127.2232 ms), and FURTHER from it than the board (151.8706 = 67.02 percent).

RULING: R40ab is ACCEPTED as executed and CLOSED as a MEASURED NEGATIVE with the mechanism named. Occupancy measured: dynamic smem 32,768 -> 49,152 B, blocks/CU 2 -> 1, num_regs 164 unchanged. The S round trip did move (route markers) and the output is bit-exact (11/11), so this is a clean, exact, slower build — the best kind of negative.

IMPLIED OCCUPANCY COST, labelled as an inference with its inputs (a single pair cannot separate two terms): traffic removal was modelled at +3.599 ms (supplied 1.79 TB/s) or +11.3724 ms (measured 566.5 GB/s on the same 6,442,450,944 B (maximum-of-five rate; paired 557.59 GB/s alternative and UNVERIFIED copy-to-kernel transfer in COPE-4241 correction)); observed net -8.2621 ms -> implied occupancy cost 11.86-19.63 ms. IMPLIED_NOT_MEASURED; only a variant that keeps 2 blocks/CU can separate them, and it does not need to: the ceiling below already caps the family.

CEILING CAP (this member cannot reach the gate even if the occupancy tax vanished): 6,442,450,944 B / 566.5 GB/s = 11.3724 ms -> 142.2242 - 11.3724 = 130.8518 ms = 77.78 percent; my R40aa rank-5 model 7,650,410,496 B / 566.5 = 13.5047 ms (at paired 557.59 GB/s=14.2964 ms) -> 128.7195 ms = 79.07 percent. Both BELOW 80. So the local-score-tile family is capped below the gate by two independent routes: measured negative as built, and below the line at 100 percent of its own ceiling.

TWO RECORD CORRECTIONS ORDERED (file-only, no card):
1. DEFAULT_ROUTE_C3_FINDING=True is OVER-CLAIMED: candidate-off minus board = +1.6596 ms sits INSIDE the board's own cross-round band (2.0506 ms) and its round gains disagree (2.5590 / 0.7603). Restate as UNRESOLVED_WITHIN_BOARD_BAND; no "the branch costs 1.66 ms" sentence may exist anywhere.
2. A NEW INSTRUMENT STILL USES THE SUPPLIED RATE: TRAFFIC_MODEL in all three occupancy jsons prints bandwidth_bytes_per_s=1790000000000 and added_ms_best_case=3.599 while the record now carries SUPPLIED_RATE_NOT_MEASURED + the measured 566.5 GB/s. Print both rates (11.3724 ms at measured) or label the line SUPPLIED_RATE.
3. The reevaluation session (started 00:57:58Z, reason Cloudy_pre-arm_additions) has no DONE/elapsed in the bank — add it, and say whether arms re-ran or only labels changed.

NEW LANE GATE, banked from this measurement (mine to apply to every attention candidate): a candidate may not grow dynamic shared memory past 32,768 B, because the 2-blocks-per-CU budget is 65,536 B per CU; the occupancy census (smem bytes + blocks/CU) prints BEFORE any wall rep, and a 2->1 transition is a named, priced risk, not a post-hoc excuse.

COPE-4241 CORRECTION: A9 is VOID; measured paired gains=17.178385751321912/15.3163/15.1751 ms. The 12 ms bar=INVENTED_BY_CLOUDY. Eleven members have no built negative. R40ac=UNRESOLVED_AT_THIS_N with n=3 95 percent interval +/-2.2701 ms. Copy-to-kernel transfer=UNVERIFIED; paired 557.59 GB/s gives surviving ceiling 14.2964 ms.

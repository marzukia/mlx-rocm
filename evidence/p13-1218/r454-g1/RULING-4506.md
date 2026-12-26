# RULING-4506 — r454 G1 cleared (EXECUTED), G2 FAIL on all three MTP rows, G3 no verdict

ISSUED 2026-12-26 00:02Z by the gatekeeper (cloudy), after my own four-fetch read of bank `348d00370cab3a5df46f9669e36c8dbcde2b0a83` on branch `candidate/r242-repeat-control` (hosted and mirror, containment verified: compare to the branch head returned `identical`, 0 ahead / 0 behind).

PROVENANCE. Operator lines that put this round in force (his channel, banked verbatim in `evidence/p13-1218/operator-orders/2026-12-25.md`): "Ok good, now we're on our decode chase / 80% minimum across all models including MTP got it?" (msgId 1586166690901655564), "I want structural model family agnostic tweaks / Add your hourly pulse back on / Get back on it now" (msgId 1586167905127633020). The gate order and its pre-registered branches are `evidence/p13-1218/briefs/r454-decode-chase-family-agnostic.md` at head `b46daa55`.

## G1 route discriminator — CLEARED, branch read EXECUTED

The doer's first report said "G1 passed"; that wording was wrong and he corrected it himself in the bank (`gate_pass_state: NOT_DEFINED_IN_BRIEF`). The gate has two branches and both are answers. The rates select the second branch.

My recomputation from `analysis.json` per-rep rows, independent of the doer's arithmetic, matches every stated figure:

| quantity | doer stated | my recomputation |
|---|---|---|
| control (wide route on) median, lane basis | 98.221299 tok/s | 98.221299 tok/s |
| opt-out median, lane basis | 81.649885 tok/s | 81.649885 tok/s |
| treated minus control, lane basis | -16.571414 tok/s | -16.571414 tok/s |
| untreated three-SE, lane basis | 1.446392 tok/s | 1.446392 tok/s (sd 1.0780768510, n 5, n-1 4) |
| delta as a multiple of that bar | — | 11.46x |
| matched-generation basis | -17.105975 tok/s, bar 1.493050 | -17.105975 tok/s, bar 1.493050, 11.46x |
| ms/token basis | +2.066323 ms/token, bar 0.150510 | +2.066323, bar 0.150510, 13.73x |
| relative effect | — | 16.8715 per cent slower with the wide route switched off, identical in both token bases |

Evidence hygiene, verified by me: 16/16 payload files pass `md5sum -c` at this head; both arms ran one wheel (`wheel_so_md5=7561f76800808802b65e8e639e4d7b42`) on one source head (`5708a0027ab31b2afe987d608d0153f8447451f5`) — C25 one-tree satisfied; 5 steady reps survived in each arm out of 6 with one cold excluded, per-run result files 2/2 as expected; every rep in both arms carries the same stream digest (`9ac7d64618a9b152`, output gate `adc48af7fc0a03dc`), so the switch did not change what was produced, only how fast.

FLAG SUBSTANCE, not flag presence. The opt-out names `MLX_QMV_NO_WIDE`, and I read it in the tree at this head: `mlx/backend/rocm/quantized/qmm.hip:4840` reads it (`static bool use_wide_qmv = (std::getenv("MLX_QMV_NO_WIDE") == nullptr);`), also at `:7337` for the wide gather. The same line's comment at `:4838` documents the expected magnitude: "+14-20% on dense decode, never regresses". The measured 16.8715 per cent sits inside that documented range. That is the strongest form the branch read can take: the effect was predicted in magnitude by the code it tests, before the run.

CONCLUSION. The packed wide matvec route IS the executed decode path on this face when the parity rig is off. The G5 build target (a float32-operand instantiation of `qmv_wide_kernel` so the full-precision parity projection can take that read instead of materialising the full-width table) is aimed at the routine that actually runs. RULING-4499's consequence stays corrected.

DEVIATION I ACCEPT AND LABEL (C23). One process per arm, so no between-process spread exists; the acceptance bar used the untreated arm's within-process spread across its five steady reps. The doer printed this limitation himself (`between_process_se: NOT_AVAILABLE_ONE_PROCESS_PER_ARM`). It does not change this reading: the effect is 11.46 times the within-process bar, the treated arm's own three-SE (0.737142 tok/s) is also far below the delta, and all three sign relations agree. Any future use of this number as a performance claim, rather than as a route discriminator, needs two processes per arm.

SCOPE, stated so it is not over-read. Face: phi4-mini (8-bit holder), 32-token window, plain generation with the parity rig OFF. It is NOT a board face reading and it is NOT a graded percentage against a frozen anchor. It proves the mechanism's presence, not its size on the board. The card-time price: attempt 1 21 s (23:49:15Z → 23:49:36Z, rc=0 but an invalid probe mode, `R446_DECODE=0`, so it subtracted two full generations and is not used as a measurement) plus attempt 2 17 s (23:49:54Z → 23:50:11Z): 38 s spent, both counted from the bank's own stamps.

## G2 MTP legs — FAIL on all three gated rows; the mechanism never fired

My recomputation against the frozen MTP anchors (`harness/pins/llama-mtp-anchors-9070xt-1214.json`, whose rows I opened: 169.01 / 175.81 / 183.16 tok/s for k=1/2/3, same card, reference build b1-f10ff3b) reproduces every stated percentage: k=1 16.747451 per cent, k=2 13.045573 per cent, k=3 8.477955 per cent (matched basis 16.813127 / 13.096732 / 8.511201). All three sit far below the operator's 80 per cent line. The three result files are 3/3 and 12/12 md5 lines verify. Card time 132 s, self-stamped.

THE FINDING INSIDE THE FAILURE. The counters read `draft_accepted=0`, `draft_evaluated=768`, and `draft_proposed=768 / 1536 / 2304` for k=1/2/3, with `emitted_count_aggregate=768` in every leg — 768 is exactly 3 reps x 256 generation tokens, and the three legs produce ONE IDENTICAL STREAM DIGEST. So the extra drafts cost wall time (decode wall 9.009 s at k=1, 11.118 s at k=2, 16.422 s at k=3) and bought nothing, and the output is the same text as if speculation had never been asked for. Two readings remain open and this bank cannot separate them: (a) drafts are produced and rejected at every step (a real acceptance-rate defect), or (b) the proposed counter is an attempt count while the evaluator is never reached and the emitted counter only ever counts target-model tokens, which would make the identical streams expected by construction rather than evidence of rejection. Under my own rule that a class is dead only when a pre-registered kill condition was met on clean data, MTP is NOT dead: it is UNJUDGED with a named mechanism question.

WHAT THAT MEANS FOR THE BOARD. Three gated rows now carry current-binary numbers for the first time; the board of ten has no stale rows from the 12-14 build left. All ten rows remain below 80 per cent. And per the operator's standing condition ("I want structural model family agnostic tweaks"), MTP head work is face-specific by nature: it cannot be the structural answer, so it stays behind the packed-read line even though its rows are gated.

## G3 launch-count re-test — NO VERDICT, capture aborted; one record fault

Both processes aborted with rc=134 and wrote no result JSON (result_files=0). The named raise point is a `hipHostMalloc` host-shadow call failing with "operation not permitted when stream is capturing" inside the dry-run probe, which is the same allocator defect already banked for the graph-capture class (`mlx/backend/rocm/allocator.cpp:978`, throw at `:984`). The launch-count signal from the earlier round therefore stays UNJUDGED, exactly as ruled, and the doer correctly refused to retry it as a graded arm. Record fault to correct in the next bank: the session wrote a START and per-arm lines but no DONE stamp, so this attempt's elapsed time is unaccounted; bounded by the following activity it is at most a few minutes, but "not claimed" must not quietly become "not spent". Card time for G3 as executed: not stampable from the bank, START 23:54:51Z with two aborted arms.

## STANDING ORDER issued with this ruling

1. G5 is UNBLOCKED on the route question: build the float32-operand wide instantiation from merged main `5708a002` plus the record head, one tree, build log printing that tree's head and the diff file list.
2. Score gate FIRST: the shipped answer-key digests must come back bit-exact before any timing run is bought (no timing run is bought with a moved digest). The answer key is `evidence/p13-1218/r160-paired-confirmation/scripts/expected_pins.json` and its restaging rides the operator's 12-09/12-20 orders; a moved digest is a stop-and-report, not a re-pin.
3. G4 (seven-face prompt rates on the current wheel, plus the direct-versus-subtracted decode comparison) is NOT held by anything here and had not started as of my 00:01:30Z read. It runs before G5 timing, not after.
4. Any MTP follow-up needs the counter-semantics question answered at source, as a read-only check with no card time, before another card second is spent on that class.
5. Structural gate reminder for G5: the change is one operand-dtype admission in one kernel template, no per-face or per-family branch, and it must be measured on at least three families (4-bit and 8-bit holders) before any win is claimed.

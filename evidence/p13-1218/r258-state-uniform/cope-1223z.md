# COPE-1223Z — R263v3 release-off reading board: does it prove (a) 7-face memory safety and (b) the size on the graded ruler?

Read-only judgement audit. Nothing compiled, nothing run on the card, no `nm`/`objdump`.
Bank read at `a0ca46148906d410c27435f433e7aba03f941ef8`; the ruling under audit (`RULING-4395`) and the `r264.md` brief read from `57704f7619d0cf3b86ef218be77cf11e0d159665` by `git show` (neither file exists in the bank commit).

VERDICT: BROKEN

(a) is not proven and (b) is not measured. `RULING-4395` §2 "the deletion is proven SAFE" is a 2-face observation promoted to a 7-face property, and it contradicts §4 of the same file which rules the memory question UNMEASURED on three faces. (b) is correctly labelled UNRESOLVED by the ruling, but for two stated reasons that do not survive recomputation, while the one reason that does (a different wheel under the graded ON figure, plus a banked 6.31 ms between-process span on this face) is not stated.

## PER ASSERTION

### A1 — attempt 1 produced no measurement. Source: `evidence/p13-1218/r263v3-reading-board-off/attempt1/session.log`, the seven `attempt1/*.json`.
Read: `RB-START 19:11:53`, `RB-FACES-DONE 19:12:16 rc=1`, seven `RB-FACE-DONE ... rc=1` lines (19:11:55, 19:12:00, 19:12:03/04, 19:12:08, 19:12:10/11, 19:12:13, 19:12:16). Each json holds exactly five keys: `face`, `valid=false`, `status=ERROR`, `error="'function' object has no attribute '__file__'"`; no `reps`, no `steady`, no wall.
Follows: **yes**, with one correction to the stated stamps: the first face-done line is 19:11:55, the 19:11:53 stamp is `RB-START`/`RB-FACE-START`. "No wall from attempt 1 exists and none may be quoted" is correct.

### A2 — the two over-cap faces completed. Source: `attempt2/llama31-8b.json`, `attempt2/mistral-7b.json`, `attempt2/session.log`, `attempt2/terminal.md`.
Read, both faces: `n_reps=10`, `complete=true`, `valid=false`, `stream_stable=true`, `counter_layout_valid=true`, `churned=true`, `evictions=[219]×10`, every rep `inserts=219`, `hits=0`, `cache_peak=8707375104`, `effective_cap=8589934592`, `cap=3012558848` (llama31-8b) / `3125280768` (mistral-7b); `B-RB-FACE-DONE ... run_rc=2 valid=False`, terminal `rc=2 elapsed_s=6`, session `RB-FACE-DONE 19:13:19 face=llama31-8b rc=2`.
"No allocation death" verified independently of the jsons: `attempt2/llama31-8b.log:2222` and `attempt2/mistral-7b.log:2222` both print `[rocm-alloc-stats] malloc_failures=0`.
`effective_cap` is below the peak: 8,707,375,104 − 8,589,934,592 = **117,440,512 B** over an 8 GiB cap (8 × 1024³ = 8,589,934,592). Recomputed by me.
Follows: **yes** as read. But see REFUTED BY EXAMPLE: that 117,440,512 B is byte-for-byte the allocation size the register banks as the *failing* allocation in this face class with the release ENABLED, so "completed, still 117.44 MB over cap" is a hazard still present, not a hazard cleared.

### A3 — "completed ten reps in the off state" ⇒ safe on all faces ⇒ plain deletion, not a conditional.
Follows: **no**. What the bank supports is narrower: *on the two faces that were over cap and actually exercised the eviction path, one session of ten repetitions in the off state did not die, and its counter signature is identical to the banked on-state signature.* Four separate refuters, each from a source I read this run:
1. **Three faces are unmeasured**, and the ruling says so itself: `attempt2/{gemma-4-e4b,nemotron-e4b,qwen35-4b}.json` print `cache_peak=0`, `cap=0`, `effective_cap=0`, `hits=0`, `inserts=0` for all ten reps. `RULING-4395` §4 rules these "UNMEASURED on three of seven faces, not answered with zero". A 7-face safety verdict cannot be built on 4 faces that were never measured, one of which (phi4-mini) is the blocked face. §2 and §4 contradict each other in the same document.
2. **The other two faces sit exactly at the cap**: phi4-mini `cache_peak=6272581632 = effective_cap=6272581632`, llama32-3b `cache_peak=5448400896 = effective_cap=5448400896`, with `hits=125` / `hits=191` (the prefill cache is retained across reps when the release is deleted). Measured state = peak pinned at cap with zero headroom, which is a different sentence from "safe".
3. **Survival has no power in this class.** `<HOME>/AGENTS.md` (the lane register) 12-20 04:53Z item (1) banks board-arm deaths at **11 of 17 (64.7%)** in this signature family, and 12-19 09:2xZ item (3) banks the same two faces dying *inside ten reps with the release ON*: "llama31-8b died on rep 9 and mistral-7b on rep 5, both 'malloc_async unable to allocate 117,440,512 bytes (HBM full after cache reclaim)'". Two survivals against a 64.7% per-session death rate is p = 0.353² = **0.125** — a coin that landed well, not a proof. The register's own standing control for exactly this: "any death-rate or regression claim requires a same-session control arm with both rates printed" (12-20 04:53Z item (1)). No same-session ON arm exists in this bank.
4. **The "the knob moved nothing" finding cuts against the safety claim, not for it.** Identical `hits=0 / inserts=219 / evictions=219 / cache_peak=8,707,375,104` in both states (register 12-20 04:53Z item (4) banks that exact on-state triple "on every wheel") means the deletion does not change the memory state of the faces that were measured over cap. A change that provably does not move the measured memory state cannot be declared safe *because of* that measurement; the only honest reading is "inert on 2 faces, unmeasured on 3, cap-pinned on 2".
So the fix-shape conclusion inherits the failure of the safety premise: the evidence supports a plain deletion **only as an inert change on the over-cap class**, and does not license dropping the conditional on the faces whose counters are zero.

### A4 — graded board figures. Source: seven `attempt2/*.json` `steady.median_ms` + `prompt_tokens`; denominators from `harness/pins/llama-anchors-9070xt-1209.json`.
Recomputed by me (rate = board `prompt_tokens` ÷ median seconds; per cent = that rate ÷ the pinned `prefill_tok_s` for the paired model):

| face | board prompt_tokens | pinned prompt_n | median ms | rate tok/s | anchor tok/s | per cent | verdict vs 80% | face `valid` |
|---|---|---|---|---|---|---|---|---|
| phi4-mini | 978 | 978 | 132.9263 | 7,357.5 | 9,609.1 | 76.57 | FAIL | true |
| mistral-7b | 1079 | 1077 | 291.1680 | 3,705.8 | 4,197.9 | 88.28 | pass-bar | **false** |
| qwen35-4b | 1005 | 1005 | 245.9521 | 4,086.2 | 3,968.2 | 102.97 | pass | true |
| llama32-3b | 1022 | 1021 | 115.8554 | 8,821.3 | 8,448.6 | 104.41 | pass | true |
| nemotron-e4b | 982 | 982 | 164.5486 | 5,967.8 | 4,534.2 | 131.62 | pass | true |
| llama31-8b | 1022 | 1021 | 259.6314 | 3,936.3 | 2,879.7 | 136.69 | pass-bar | **false** |
| gemma-4-e4b | 982 | 982 | 163.7307 | 5,997.7 | 3,907.8 | 153.48 | pass | true |

The 80 per cent line for phi4-mini: 978 ÷ (0.8 × 9,609.1) = **127.2232 ms**; the median sits 132.9263 − 127.2232 = **5.7031 ms** above it (A4 said 5.7032; my recomputation is 5.7031, a rounding difference of 0.1 µs). Anchor absolutes reproduce from the pins file itself: 978 ÷ 0.101778 = 9,609.1 tok/s; 1079-token board ÷ 0.2911680 vs 1077 ÷ 0.256557 = 4,197.9 tok/s ✓.
Three defects in "six faces clear and one fails":
- **Two of the six clears are on faces the bank itself marks `valid=false`.** The bank's own terminal prints `BOARD PASS_FACES=5/7 run_rc=1`; the ruling prints six PASS. The ruling's count is the one that flatters, and it is computed on rows the instrument declared invalid.
- The token counts do not pair on three faces (1022 vs 1021, 1022 vs 1021, 1079 vs 1077 — different tokenizers, the pins carry one shared `prompt_sha` and per-model `prompt_n`). Rebasing my rate to the anchor's own token count moves llama31-8b to 136.56, llama32-3b to 104.31, mistral-7b to 88.11 per cent — ≤ 0.17 pp, no verdict flips. Named so the next reader does not re-litigate it.
- Against the operator's parity standard ("PARITY IS 100% decode and prefill", "±5% is considered a pass"), the same table is **5 clear / 2 FAIL** (mistral-7b 88.28 and phi4-mini 76.57), and 2 of those 5 clears are `valid=false`. The ruling's headline uses the lowest bar in the record and does not say so in the sentence that carries the count.
Follows: the arithmetic **yes**; the count "six clear, one fails" **no** (it is 4 valid clear, 1 valid FAIL, 2 not gradable on the bank's own `valid` flag, and the bank's terminal says 5/7).

### A5 — "the off reading is 4.02 ms SLOWER than the accepted on-state figure; this contrast is NOT attributable". Sources: `attempt2/phi4-mini.json`; `evidence/p13-1218/r251-pair-repeats/RESULT.md` + `TERMINAL.md`; `r252-env-state-control/{RESULT.md,TERMINAL.md}`; `r253-drift-structure/RULING-4370.md` (also `r254-asymmetry-read/RULING-4370.md`); `r258-state-uniform/RULING-4391.md`.
Recomputations, all mine:
- Off median 132.9263357911259 ms minus the graded ON 128.90901393257082 ms = **4.0173 ms = 3.116 per cent** of the ON figure (that is the denominator I name; against the off figure it is 3.022 per cent).
- The nine off walls: sample sd (ddof=1) **16.6504 ms**, sem **5.5501 ms** — A5's 16.65 / 5.55 reproduce.
- The 183.2 ms outlier does **not** carry the contrast: dropping it leaves 8 walls with median **132.8213 ms**, i.e. **+3.9123 ms** over ON. The median is robust to it, so the outlier explains the *spread*, not the *level*.
- The outlier is what inflates the ruler used to dismiss the contrast: outlier-free sd 2.0978, sem 0.7417; combined with the ON sem 0.31804755 that is **0.8070 ms**, three-SE bar **2.4209 ms**. The 3.91 ms level difference **exceeds** that bar. The stated reason "a 4.02 ms contrast sits inside a single standard error of the arm being compared" is only true because the SE was computed on a set containing an outlier that the median had already discarded — that is the footnote doing the void's job.
- The citation is also wrong on location and date: `RULING-4369.md` / `RULING-4370.md` are **not** under `r258-state-uniform/` (that directory starts at 4378); they sit in `r252-env-state-control/`, `r253-drift-structure/` and `r254-asymmetry-read/`. And the three controls 140.9151 / 144.0345 / 143.9653 ms are `r252-env-state-control` arms stamped **11:45:45Z–11:46:24Z**, i.e. ~7.5 h before this board session (19:13:01–19:13:41Z), on wheel `637ff91e27b1ed966bec41335bd6e674`, in the region-decomposition harness (`prompt_build_ms` / `http_wall_ms` / `stream_sha=NOT_AVAILABLE`). They cannot gate the 19:13Z board session; the in-band control gate they belong to was pre-registered for that round.
- The reason that does hold, and which the ruling does not put in the sentence: the graded ON figure was taken on a **different wheel** — `r251-pair-repeats/TERMINAL.md:137 candidate_wheel_md5=2c9dfd4e5611b5defd39e3d745d4c95d` against this board's `wheel_so_md5=7f741814096164ab1883328c11882965` — in a different session, on a different harness. The lane's own register banks the size of that regime term: 12-18 13:4xZ "cross-session on that face the same wheel moves 8%"; and `RULING-4370` banks the unchanged build's between-process medians on this very face as mean 140.2629, **sd 1.8110, sem 0.6403, span 6.3120 ms** at n=8. A 3.116 per cent cross-wheel, cross-session, cross-harness contrast sits inside both of those known spreads.
Direction settled? **No — UNRESOLVED is right, but not for either stated reason, and the label must carry the cross-wheel fact.** Note also the asymmetry of treatment: the ruling bars the probe-minus-board subtraction under C17 (right call) and then itself reports a board-minus-graded-figure subtraction to the operator line as "THE INVERSION … 4.02 ms SLOWER", a millisecond figure that its own R264 acceptance rule would forbid below the bar.
A5's own claim that "UNRESOLVED is the only defensible word" → **yes for the size; no for the stated reasoning** (both stated reasons fail recomputation; a third, unstated, reason supports the label).

### A6 — the identity gate is vacuous. Source: `evidence/p13-1218/reading_board.py:5,56,183,211`; 70 rep records in the seven `attempt2/*.json`; my own `hashlib` run.
Read: `sha_stream` = `hashlib.sha256((" ".join(map(str, tokens)).encode())).hexdigest()[:16]`; `gen_tokens=0` ⇒ `tokens` empty ⇒ digest of the empty string. All 70 rep records in attempt 2 carry `stream_sha=e3b0c44298fc1c14`; `stream_stable` is `len({stream_sha}) == 1`, which is an identity on an empty input.
- The digest identity as stated is **wrong**: `hashlib.md5(b'').hexdigest()` = `d41d8cd98f00b204e9800998ecf8427e`, so the first sixteen hex of MD5-of-empty is `d41d8cd98f00b204`, not `e3b0c44298fc1c14`. `e3b0c44298fc1c14` is the first sixteen hex of **SHA-256** of the empty input (`e3b0c44298fc1c149afbf4c8996fb924…`). The ruling prints the SHA-256 hex prefix and calls it MD5, and A6 repeats it. Substance survives; the stated verification does not, and no one had actually run the check.
- "Every face in both attempts prints stream_sha=…" is **false for attempt 1**: it printed no `stream_sha` at all (0 hits across `attempt1/`), because it aborted at import. True for attempt 2 only.
- "Prefill-only board admits no correctness gate" → **yes**, and the bank is worse than stated: `counter_layout_valid` only tests *key presence*, so `valid=true` on phi4-mini/qwen/llama32/gemma/nemotron certifies nothing about whether a counter was read.
Follows: **yes** on the conclusion (vacuous identity gate, self-certifying validity label), **no** on the two supporting facts.

### A7 — three faces are UNMEASURED, not zero. Source: `attempt2/{gemma-4-e4b,nemotron-e4b,qwen35-4b}.json`, `attempt2/terminal.md`, `reading_board.py:29-35,211-229`.
Read: all three print `hits=0 inserts=0 evictions=0 cache_peak=0 cap=0 effective_cap=0` for all ten reps while `weight_file_bytes` 5,146,800,534 / 4,198,926,611 / 3,034,300,695 load and a 163–246 ms prefill runs; `terminal.md` prints `cache_peak=0` for exactly these three faces. The counters are read from six fixed offsets in the wheel (`COUNTER_OFFSETS`, `0x7D769F8…0x7D76B98`, labelled `counter_layout=post-6312ad6`).
Follows: **yes as a label, cannot tell as a cause.** The column cannot support any memory sentence, which is all A7 claims. The cause is not settled in the bank: the probe source carries the comment "Zero cap counters are valid for models that do not use the dequant cache", which if true makes these genuinely-zero rather than absent-symbol — and that in turn would be a *source-level* argument for the deletion being inert on those faces. That argument must come from the dependency read (`RULING-4392`/`4393`), never from a zero. As banked, it is a mechanism story doing the work of a measurement.

### A8 — R264's acceptance bar against the lane's own measurement rules. Source: `git show 57704f76:evidence/p13-1218/briefs/r264.md`; `<HOME>/AGENTS.md:224-225` (the lane register).
Read, the bar verbatim: "A release-off gain may be CLAIMED only when |median(ON) − median(OFF)| exceeds three times the combined standard error of the two steady medians AND the sign agrees across all six steady processes", with p1/p3/p5 ON and p2/p4/p6 OFF (n=3 per arm) plus p7/p8 at `gen_tokens=8`.
Read, the rules verbatim: "Any perf claim under 2% requires rotated arm order across rounds (ABC / BCA / CAB), n>=5 per arm, and a threshold derived from that rotation's own spread - never from the battery floor" (line 224); "a paired round at n=1 per arm may size an effect >= 3x the floor and nothing else" and "(c) THE POSITION TERM MUST BE MEASURED: P = the difference of within-arm position means, never assumed zero because the schedule alternates - a zero-by-construction P makes any 2xP condition vacuous" (line 225).
Design defects found, in severity order:
1. **Position is not measured, it is aliased.** ON occupies odd process indices, OFF even. Setting and index parity are perfectly confounded, so no within-arm position mean difference exists to compute; the brief's clause "rotate the setting by process index so position is measured, never assumed zero" is false as designed, and this is the exact failure clause (c) was written against.
2. **n=3 per arm against n>=5 required for a sub-2 per cent verdict.** The effect the round exists to settle is 11.1050 ms = **8.615 per cent** of 128.9090 ms (my recomputation), so the n>=5 clause is not strictly triggered for that headline; but the observed inversion is 3.116 per cent and any landed |Δ| under 0.02 × 128.909 = **2.578 ms** is a sub-2 per cent outcome that this design cannot rule on compliantly. Three medians also give 2 df for the SE that sets the bar, so the threshold is not "derived from that rotation's own spread" in any stable sense. One round, no rotation across rounds.
3. **The round does not test the claim that is load-bearing.** §2 of the ruling declares the deletion SAFE on seven faces; R264 runs `phi4-mini` only, so the memory-safety sentence leaves the round with no test attached to it, and the two over-cap faces stay at n=1 session.
Does it satisfy the rules: **no**.
Cheapest fix, priced from the bank's own stamps (phi4-mini ten-rep process `19:13:01.428 → 19:13:05.637` = 4.2 s active; llama31-8b `19:13:13.437 → 19:13:19.395` = 6.0 s): 10 steady processes (5 per arm) assigned over three positions in ABC/BCA/CAB order so parity is broken, threshold taken from that rotation's own spread; +4 processes ≈ **+17 s of active card** inside the 300 s stop, no new code, no compile. Add the two over-cap faces for the safety leg (4 more processes ≈ 24 s) or state plainly that safety remains unproven.

## COPES FOUND

- **The footnote that does the void's job** — `RULING-4395` §3: "phi4-mini's own steady set this session contains a 183.2 ms outlier (spread 52.376 ms, sd 16.65 ms, sem 5.55 ms), so a 4.02 ms contrast sits inside a single standard error of the arm being compared." The SE is inflated by the very point the median already discarded; outlier-free the 3-SE bar is 2.4209 ms and the contrast is 3.9123 ms.
- **The stale number** — §3: "Today's control readings 140.9151 / 144.0345 / 143.9653 all sat above the 138.8661 ms ceiling, the board is unsettled". Those are `r252-env-state-control` arms stamped 11:45:45Z–11:46:24Z on wheel `637ff91e27b1ed966bec41335bd6e674`, 7.5 hours earlier, in the region harness. They do not gate the 19:13Z board session.
- **The label that clears a failure** — §2/§3: llama31-8b and mistral-7b are printed `PASS (churn-labelled)` at 136.69 and 88.28 per cent while the bank's own jsons read `valid=false` and `attempt2/terminal.md` reads `DIFFERENT_STATE ... rc=2`.
- **The self-graded pass** — "Board against the operator's gate: six of seven clear, phi4-mini FAILS" against the bank's terminal `BOARD PASS_FACES=5/7 run_rc=1`; the grader's count is one higher than the instrument's, and it counts the two `valid=false` rows.
- **The wrong denominator** — percentages divide a board rate built on `prompt_tokens` 1022/1079 by an anchor rate built on the pinned `prompt_n` 1021/1077, and the pass bar quoted (80 per cent) is the lowest of three bars in the record; the operator's words in play are "PARITY IS 100% decode and prefill" and "you need to beat the reference".
- **The mechanism story told as a measurement** — §2 "the knob moved nothing … so the extra pre-boundary release neither prevents their churn nor prevents their eviction" (true of two faces) used to license "the deletion is proven SAFE" (seven faces); and `reading_board.py:216` "Zero cap counters are valid for models that do not use the dequant cache", which converts an uninformative zero into a mechanism.
- **The invented gate** — §4 "any identity or stream digest equal to the empty-input digest is a hard abort for an identity claim", banked on a constant the file never verified: `e3b0c44298fc1c14` is SHA-256-of-empty (`reading_board.py:56`), not MD5-of-empty. Also `counter_layout_valid`, which tests key presence only and is cited as the reason `valid=true`.
- **The regression named as a follow-up** — the seven-face safety sentence is banked as settled; the only ordered round (R264) runs `phi4-mini` and cannot touch it, and the three zero-counter faces get a label but no test.
- **The unsourced status** — `evidence/p13-1218/briefs/r264.md` (cited as the follow-on) and `RULING-4395.md` do not exist in the bank commit `a0ca4614`; they exist only at `57704f76`. A5's `RULING-4369/4370` were cited under `r258-state-uniform/`, where they are not.
- **The favourable cross-harness subtraction smuggled** — C17 is invoked to bar probe − board, and in the same section board − graded-ON is reported to the operator line as a millisecond figure ("THE INVERSION … 4.02 ms SLOWER") across a wheel change (`2c9dfd4e` → `7f741814`) and two harnesses; that is the same move, in the direction that makes the follow-on round look necessary, feeding the fix-shape verdict.

## REFUTED BY EXAMPLE

1. `r251-pair-repeats/TERMINAL.md:137` `candidate_wheel_md5=2c9dfd4e5611b5defd39e3d745d4c95d` vs `attempt2/*.json` `wheel_so_md5=7f741814096164ab1883328c11882965`: the "graded ruler" the off board is compared against is a different binary on a different harness. The 4.02 ms is not a same-ruler contrast at all.
2. Register 12-19 09:2xZ item (3): with the release ON these same two faces "died on rep 9" and "died on rep 5" at `malloc_async unable to allocate 117,440,512 bytes`; 12-20 04:53Z item (1) banks board-arm deaths at 11/17 = 64.7 per cent. Two survivals = p 0.125 under an unchanged hazard. "Proven SAFE" refuted by the class rate the same register carries.
3. Byte arithmetic from the jsons: 8,707,375,104 − 8,589,934,592 = **117,440,512 B**, exactly the allocation size that failed in the on state. The off state still runs 117.44 MB over `effective_cap`; nothing about the hazard was removed.
4. `attempt2/phi4-mini.json` walls with the 183.2099 ms outlier dropped: median 132.8213 ms, still +3.9123 ms over 128.9090 ms. The outlier does not explain the level, so it cannot be the reason the level is dismissed.
5. `attempt2/terminal.md`: `BOARD PASS_FACES=5/7 run_rc=1`. The bank does not agree with "six of seven clear".
6. My own `hashlib`: `md5(b'')[:16]` = `d41d8cd98f00b204`; `sha256(b'')[:16]` = `e3b0c44298fc1c14`. The §4 gate constant is misidentified in the ruling and in A6.
7. `grep -c stream_sha attempt1/` = 0 hits. Attempt 1 never printed a stream digest, so "every face in both attempts prints stream_sha=…" is false as written.
8. `git show 57704f76:evidence/p13-1218/briefs/r264.md`: `p1 ON, p2 OFF, p3 ON, p4 OFF, p5 ON, p6 OFF` — setting is perfectly confounded with index parity, so the brief's own promise that "position is measured, never assumed zero" is unsatisfiable in that schedule.

## THE GAP (asserted with no evidence in hand)

- **Seven-face memory safety.** Measured on 2 faces (inert), cap-pinned on 2 faces (peak == `effective_cap`), zero-counter on 3 faces (no information). No same-session ON control arm anywhere in the bank; the register's own clause requires one for any death-rate or safety statement.
- **The size of the line's cost on the graded ruler.** The board has no ON arm at all: the off reading is compared against a figure from another wheel, another harness, another session. The board alone sizes nothing.
- **Allocation-failure stress.** Ten repetitions, one session, against banked deaths at rep 5 and rep 9 in this class; no arm was run long or often enough to bound the failure rate.
- **Correctness of the deletion.** `gen_tokens=0` by configuration, so the board carries no output-equality evidence either; `stream_stable=true` is an equality of empty-input digests.
- **The wheel/harness identity of the comparator.** Nowhere printed next to the 4.02 ms sentence; I recovered it from `r251-pair-repeats/TERMINAL.md`.

## CHEAPEST NEXT TEST

One command, on the board wheel, one session, the two over-cap faces, ON and OFF both printed (this is the leg the ruling declared proven and R264 does not run):

```
for f in llama31-8b mistral-7b; do for k in 1 0 1 0; do
  MLX_ROCM_PREFILL_CACHE_RELEASE=$k RB_REPS=10 RB_CHURN_STATE_LABEL=1 \
    bash evidence/p13-1218/reading_board_run.sh $f | grep -E "RB-FACE-DONE|malloc|unable to allocate|rocm-alloc-stats"; done; done
```

Price from this bank's own stamps: llama31-8b `19:13:13.437 → 19:13:19.395` = 6.0 s, mistral-7b ≈ 6.0 s, four processes each ≈ **48 s active card**, one compile zero.
Expected results, each outcome pre-named:
- **ON arms die (`malloc_async … 117,440,512 bytes`), OFF arms complete both sessions** → the deletion is measurably *safer* on the over-cap class, `RULING-4395` §2 survives but must be re-worded to 2 faces measured + 3 UNMEASURED + 2 cap-pinned; the plain-deletion fix shape is then supported by measurement.
- **Both arms complete** → the class is banked at 64.7 per cent deaths per session, so 2-of-2 versus 2-of-2 still has no power; safety stays UNPROVEN and needs ≥5 processes per arm on this face class before any operator sentence.
- **An OFF arm dies** → §2 is struck, the deletion is not safe, and the per-face conditional returns (Monky's superseded finding is reinstated).

## GATES

`ruff check .` (ruff 0.17.1 at `/srv/fleetwork/maincheck/.venv/bin/ruff`; no `ruff` on PATH in this container): **5715 errors** — pre-existing tree, byte-identical before and after this card (the card is one markdown file, which ruff does not lint).
`ruff format --check .`: **546 files would be reformatted, 2098 already formatted** — pre-existing, same set before and after.
Targeted tests: the record hygiene validators the bank itself carries (line-wrap, path/persona scan) run against the new card file — see the run record; the mlx GPU suites are out of scope for an evidence-only card under a read-only audit.

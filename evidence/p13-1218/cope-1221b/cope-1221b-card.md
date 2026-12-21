# cope-1221b - adversarial audit of the gatekeeper's R40o/R40p ruling

Auditor: fresh xhigh reviewer (this card). Read-only: no build, no GPU run, no model load, no nm/objdump. Tip read this run: `candidate/r116-retile` = `7cc3d4d1448bf8352643959df37acc206daa9dec` (record), shipping PR #14 head `ff7bb2589018cc079e375d65d5d44e89dc19fffc`. Every figure below is my own arithmetic from absolutes in files I opened this run, with the denominator named. Exclusions honoured: frozen anchors, vLLM, decode leg, pin-vintage mismatches, unread operator Discord.

VERDICT: BROKEN - the operator-facing necessity claim ("nothing in the tree reaches the floor, so ship as-is or fund new design") does not survive its own banked numbers: the funding table used our attention MEAN (55.309909) against reference MEDIANS (9.444851) while the same bank prints our attention MEDIAN 34.041868, and it ranked a 4-commit-old derived model ceiling (19.071114) as the "best measured route" while the one route in the lane's own record with a real measured wall bound (-14.528370 ms, R40i R159 cell) was censused as `PORT_ABSENT / UNPRICED`.

## PER ASSERTION

### A1 - "No route present in the shipping tree has a measured point bound reaching 24.595 ms" - NO (does not follow)

Source read: `evidence/p13-1218/r40p-attention-routes/inventory.md` (record `24db07d8`, corrected `7cc3d4d1`).

Census contents, counted by me: 5 dispatch routes + 6 named candidate families = 11 candidates. Bound fields: 9 print `UNPRICED`; 2 print `0 ms` on the argument of symbol absence / profiler gating (a source read, not a measurement); 1 route row prints the whole-class aggregate 45.865058 and says "neither is a candidate saving". Measured route-level savings in the census: **zero**. The bank states it itself: "Candidate-specific routes have `UNPRICED` bounds because the measured table has no per-route attention breakdown."

The stop section ranks exactly two entries: 19.071 ms (derived, see A2) and 45.865058 ms, which clears 24.595 and is dismissed in the same line ("This is the whole-class hypothetical, not ... a measured saving"). So `OPERATOR_ANSWER=NO_INDEPENDENT_PR_TREE_ROUTE_HAS_A_MEASURED_POINT_BOUND_REACHING_24.595_MS` is an argument from absence: the census priced nothing and reported the absence as a negative. It is also falsified as a fact about the tree by `evidence/p13-1218/r40i-c9-restore/combined-terminal.md:9` (see REFUTED BY EXAMPLE) - a measured route-level wall bound exists and the census does not list it.

### A2 - "The best measured attention route buys 19.071 ms -> 133.7925 ms = 76.07 percent, FAIL" - NO

Origin traced: `evidence/p13-1218/r22-fragment-read/read.md:13` and `price.json:derived.reference_rate_ceiling_saving_ms = 19.071113799999992`.

What it is: `28.500003799999995 - 9.428890000000003 = 19.071113799999992`. Our numerator 28.5000038 is the phi4 attention class at **banked kernel head `4b779271`**, built from "R6 attention-class rows" (`read.md:5,7`); the denominator is the R22 profiled-a reference rollup. So 19.071 is a **whole-class parity bound** ("what we would save if our attention class ran at the reference's FLOP rate"), not the measured saving of one named route. Its own banks refuse the measurement label twice: `price.json:caveats[0]` "Launch-count and reference-rate values are **model ceilings, not measured candidate results**"; `price.json:conservative_price.measured_candidate = null`; `r30-unbuilt-member-read/read.md:11` "Neither value is a measured candidate saving."

Two further defects, both mine-computed:
- The numerator is stale against the pinned control. Live control attention median (same bank the funding table cites) = 34.041868 ms; 34.041868 - 28.5000038 = **5.541864 ms** of staleness. My shortfall-versus-floor figure was 5.524 ms. The gap I reported between the ceiling and the floor is inside the age of the input.
- The denominator moved. The funding table uses reference attention 9.444851; 19.071 uses 9.428890. Third value in-tree: `r87-attempt1/kernel-table.json` `reference_attention_ms_per_pass = 3.5688` (prefill-only, its audit note calls the ~9.45 figure a superseded **prefill+decode mixture**).
Using a class ceiling as the class limit is only legitimate if the ceiling is current and is a ceiling. It is neither: recomputed on same-statistic absolutes the attention parity bound is **24.597017 ms** (34.041868 - 9.444851, denominators: our median-of-passes, reference median-of-runs), which is 0.0025 ms **above** the floor's low end, not 5.5 ms below it.

### A3 - the class partition - the arithmetic YES, the like-for-like claim NO

Source read: `evidence/p13-1218/r40o-measured-funding-basis/inventory.md`, `r153-attention/r153-analysis.json`, `r146-reference/analysis.json`, `r146-reference/attempt3/provenance.env`, `r146-reference/attempt1/raw/anchor-form/result.json`.

Recomputed from absolutes (all reproduce to the last printed digit): our class sum 133.586323; reference 86.592270; total excess 46.994053; attention ratio 55.309909/9.444851 = 585.6091 percent; excess share 45.865058/46.994053 = 97.5976 percent; matrix 66.142203/62.094784 = 106.5181 percent; other 5.724740/15.052635 = 38.0315 percent; wall gap 152.8635 - 101.779 = 51.0845 ms. Shapes match: `prompt_tokens = 978` in the reference anchor and profiled rows and in both R40i arms; one kernel, 31 attention launches/pass in both arms.

It does **not** follow that the two tables are like-for-like:
1. **Statistic mismatch, on the class that carries 97.6 percent of the claim.** `r153-analysis.json:clean_trace.control-prefill.classes[0]` prints `gpu_ms_per_pass = 55.309909` **and** `median_gpu_ms_per_pass = 34.041868` (total 165.929727 over 3 passes - one pass is ~2.9x the median). The funding table took the mean. Every other control class is mean/median-clean: matrix 66.142203 vs 66.398974, copies 6.376390 vs 6.319390, other 5.724740 vs 5.683222, unpack 0.033080 vs 0.033280 - all inside 1 percent (worst 0.903 percent, copies_staging). The candidate arm in the same session is clean (32.060429 mean vs 31.973427 median). So the outlier penalises only the control's attention class. Median-vs-median table (my sums): our sum 112.476734, reference 86.592270, total excess **25.8844645** ms, attention excess **24.597017** (95.0262 percent of it), matrix excess **4.304190**, other-family (12.035892 vs 15.052635) we are **better** by 3.016743.
2. **Vehicle/form mismatch on the reference wall.** `r146/attempt3/provenance.env`: `profiled_form=prompt_only_max_tokens_1`, `anchor_form=generation_attached_cli_n512_threads8`. `r146/attempt1/raw/anchor-form/result.json`: `prompt_ms = 101.53` (the 101.779 face is the cli anchor form). The reference class table's own wall is printed in `r146/attempt3/raw/reference-profiled-a.json` / `analysis.json` as `wall_ms_per_pass = 92.8684629034251` and `prompt_ms ~92.1`. So the reference class sum is 86.592270/92.868463 = **93.2418 percent** of its own same-form wall, not 85.1 percent - 85.0787 percent is that profiled class sum divided by the cli anchor face. Our side is the mirror error: a profiled class sum divided by the unprofiled graded face (87.3893 percent; on our profiled control wall 160.320415 it is 83.3246 percent; median basis 70/73 percent). The "87.4 versus 85.1 therefore like-for-like" sentence pairs two cross-form quotients that happen to look alike. The 97.6 percent share is arithmetically right and its stated justification is unsupported.

### A4 - "Matrix is at parity: 106.5 percent against 62.094784, 100.2 percent against 66.01" - NO

Sources read: `r146-reference/analysis.json` (62.09478400000002, median of runs 60.728844/61.431608/62.098399/62.079199/62.099251 at `wall_ms_per_pass` ~92.9), `r87-attempt1/kernel-table.json` (`reference_matrix_ms_per_pass = 66.01`, `fix_matrix_ms_per_pass = 67.72`, `reference_attention_ms_per_pass = 3.5688` prefill / `5.8305` decode).

The 6.3 percent difference is only half-reconciled: r87's `audit_notes[1]` says "Cloudy's grouped reference matrix figure includes mul_mat_vec_q rows" - that explains population, not the 62.09/66.01 vehicle gap, and nothing converts one into the other. Quoting the excess as a range across two unreconciled vehicles (R40L, `GATE-CHANGELOG.md:611`) and then labelling matrix "AT PARITY" at the flattering end (`GATE-CHANGELOG.md:610`, "0.132203 ms (100.20 percent of reference, AT PARITY)") keeps the conclusion alive by choosing the denominator: on my median recompute the matrix gap is **+4.304190 ms = 16.79 percent of the 25.63977 ms need** against the 62.09 vehicle, and 0.13 ms against the 66.01 vehicle. Honest form: matrix is not established at parity; it is unresolved between +0.2 percent and +6.9 percent, and the difference is worth 4.17 ms of the ask.

### A5 - "The three typed constants are retired" - YES for the constants, NO for what replaced them

Source read: `r40n-projection-carriers/inventory.md`, `r40o` inventory, `GATE-CHANGELOG.md:610-613`, live scan of the record branch for `84.45|33.24|19.45`.

Findings: the constants still print in live banks (`r146-reference/analysis.json:5239-5241`, `r152-reference/scripts/r152_analyze.py:11`, `r40l-reference-excess/analysis.json:8,19,37`) and in `GATE-CHANGELOG.md:610-611`, all rows marked `PROJECTION_DERIVED_SUPERSEDED`. `r40o`/`r40p` are clean of them. But `r40o` claims "This table uses measured class tables only" while its headline lever, 19.071, is a derived cross-implementation rate ceiling with `measured_candidate: null` on a 4-commit-old numerator - so the retirement was formal, not real. Also live in the changelog: `FUNDING_NUMBER=23.795149 ms`, which is `33.24 - 9.444851` - a constant-derived number still visible in a row whose ruling text quotes it as the rank-1 excess.

### A6 - the operator's exemplar (a faster route exists, killed on correctness) - YES, and I mis-attributed which half is fast

Sources read: `VOID-OUTPUT-DEFECT-RULING.md`; `r40i-c9-restore/analysis.json` (`acceptance`, `void_output_defect`); `r40i-c9-restore/combined-terminal.md:9` (the full 2x2); `r40i-c9-restore/top10/analysis.json`, `top10/restored-flag.json`, `top10/pr-flag.json`.

The 2x2 as banked (mean of two round medians, `steady_n = 9` each, `churn_free = true`, prompt 978 tokens):
- `pr-noflag` (PR head `ff7bb258`, shipping default) **153.058859** ms - its round-1 median 152.863520 is the graded face;
- `pr-flag` (`ff7bb258` + `MLX_ROCM_R159=1`) 153.705628 ms (+0.647, no route present at PR tip);
- `restored-noflag` (`573233c9`, old `flash_attention_wmma.hip`) 153.846807 ms (**+0.787948 slower** than shipping);
- `restored-flag` (`573233c9` + `MLX_ROCM_R159=1`) **138.530489** ms, `pins_pass = false`.

So the exemplar is real but the fast half is the **R159 register-resident route**, not the restored attention file: the bank's own per-round decomposition prints `r159_effect_on_restored_ms = -15.120572 / -15.512064` (mean -15.316318) against `r159_effect_on_pr_ms = +0.648076 / +0.645461`. Measured route bound: 153.058859 - 138.530489 = **14.528370 ms = 56.6634 percent of the 25.63977 ms need** (denominator: graded face 101.779/0.80 = 127.22375 wall). Landing alone 152.8635 - 14.528370 = 138.335130 ms = **73.5742 percent** of the face - FAIL by itself.

Defect, measured this run: `restored-flag` logits differ at **all 200064 positions**, `mean_abs_logit_delta = 15.525927`, `max_abs = 41.062904`; top-10 values collapse 41.258446 -> 11.465701 and the generated stream becomes the 4-token cycle [705, 5130, 258, 279]. `restored-noflag` logits are **bitwise identical** to `pr-flag` (0 differing values, same top-10 order), which isolates the fault in the R159 kernel path, not in the restored file. The `VOID_OUTPUT_DEFECT` ruling voids the wall *as a performance claim* - it does not refute the device time; it says the fast route is wrong.

Judgement: for this face, **repairing the R159 route is the cheaper measured path** and it was not put in front of the operator. It is the only attention lever in the record with a measured wall bound (14.528370 ms), its failure is a correctness defect isolated to our own code path, and the census that produced the "fund new design" answer lists that same family as `R159 ... disposition=PORT_ABSENT ... port price=UNPRICED` with `Bound=0 ms`. Caveat I will not paper over: 14.528370 ms alone does not clear 25.63977 ms, and the lane has measured negatives on register-resident members (R94/R106/R111, R37 `NUMERICS_BLOCKED_OPERATOR`, `CLOSED_NOT_DELIVERABLE` at three data points). The claim "no route has a measured chance" is still false as wording; the defensible claim is "the one measured route gets 56.66 percent of the ask and is broken".

### A7 - did I run the cope scan before accepting the census at 21:25Z - NO

Evidence: `git log --format=%cI`: R40o measured basis `29bd852a 2026-12-22T08:18:18+11:00` = 21:18:18Z; arm provenance `cd4f3d7b 08:22:11+11:00` = 21:22:11Z; R40p census bank `24db07d8 08:24:07+11:00` = 21:24:07Z; R40p ruling + scope correction `7cc3d4d1 08:27:40+11:00` = 21:27:40Z - **3 minutes 33 seconds** from doer's bank to my funding answer. Record-scan for a cope card covering this ruling: `git grep -l -E 'R40p|R40o' evidence/p13-1218/cope*` returns **no file**, although the lane banks cope cards for lesser steps (`cope-1218z`, `cope-1220b/g/i/j/z`, `cope-1221a-adopted`, `cope-1221c`). Conclusion: the stop condition was adopted uncritically; the census itself says it priced nothing, and I recorded its `OPERATOR_ANSWER` as a funding result.

## COPES FOUND

- **The wrong denominator (statistic mix)** - `r40o-measured-funding-basis/inventory.md`: "Our R153 control-prefill classes ... attention=55.309909000000005" against "the R146 reference medians ... attention=9.444851000000002". Same bank omits the `median_gpu_ms_per_pass = 34.041868` sitting beside it. Effect: attention excess inflated from 24.597017 to 45.865058 (+86.5 percent on the 24.597017 like-for-like figure), and the 97.6 percent share and the ~95 percent hypothetical with it.
- **The stale number** - `r22-fragment-read/read.md:7` "banked kernel head `4b779271` ... R6 attention-class rows" supplies the numerator 28.5000038 still used, at `r40o`, as "best measured attention route" against a wall measured at `ff7bb258`.
- **The mechanism story told as a measurement** - `r40o` "Best measured attention route: saving=19.071 ms" vs `r22/price.json` `measured_candidate: null` + caveat "model ceilings, not measured candidate results" + `r30/read.md:11` "Neither value is a measured candidate saving".
- **The footnote that does the void's job** - `r40p` stop section 2: "Aggregate pinned attention excess upper bound=45.865058000000003 ms, which exceeds 24.595 ms; STOP." The single measured number in the census that clears the bar is cleared away by the word "hypothetical" in the same sentence, and the sentence is then used as the necessity proof.
- **The label that clears a failure** - `GATE-CHANGELOG.md:610` "matrix 0.132203 ms (100.20 percent of reference, AT PARITY)" - parity declared on the more flattering of two unreconciled reference vehicles; the other vehicle carries 4.304190 ms of the ask.
- **The regression named as a follow-up / skipped rollback** - `r40p` "R159 register-resident ... disposition=`PORT_ABSENT` ... Bound=`0 ms` ... port price=`UNPRICED`", while `r40i/combined-terminal.md:9` already measured that exact route at -14.528370 ms with `churn_free: true`. A known-good comparison existed and was not carried into the funding table.
- **The self-graded pass** - `GATE-CHANGELOG.md:613` "Measured ranking is unchanged: best route=19.071 ms below floor ... no independent shipping-tree route has a measured point bound reaching the floor" - graded by me, on my ceiling, with no independent recompute (this card is the recompute; the median row was in the same JSON I credited for provenance).
- **The invented gate (partial)** - the need window 24.595-25.836 ms is not the operator's bar restated: 101.779/0.80 = 127.22375 ms wall, so the ask against the graded face 152.8635 is **25.63977** ms; 24.594484 comes from the faster control wall 151.818234 (`r40h_pristine_pr_mean_ms`, from a bank the void ruling touches) and 25.835109 from `pr-noflag` 153.058859. Using the window's low end flatters every "below floor" verdict by up to 1.245 ms.

## REFUTED BY EXAMPLE

1. `evidence/p13-1218/r40i-c9-restore/combined-terminal.md:9`, cell `restored-flag` 138.530489 vs `pr-noflag` 153.058859 - refutes A1's "no candidate-specific measured bound exists": one exists, 14.528370 ms, at the graded shape, churn-free, rejected on logits not speed.
2. `evidence/p13-1218/r153-attention/r153-analysis.json`, `control-prefill.classes[0].median_gpu_ms_per_pass = 34.041868` - refutes 19.071114 as an attention-class ceiling: same-statistic parity bound is 24.597017 ms, 5.525903 ms higher, and the floor's low end is 24.594484 ms.
3. My own sum on medians: attention parity 24.597017 + matrix parity 4.304190 = 28.901207 ms -> landing 123.962313 ms = **82.1048 percent** of the face - refutes "76.07 percent is the best available case" as an upper bound (it is one stale route-ceiling point, not a maximum).
4. `evidence/p13-1218/r87-attempt1/kernel-table.json:audit_notes[3]` - "the pre-4171 9.45 ms REFERENCE attention figure is retained only as superseded **mixture** context; current PREFILL uses 3.5688 ms/pass" - the lane's own note disqualifies the ~9.45 denominator that r40o used for the 585.6 percent and 97.6 percent figures.
5. The operator's own line, checked rather than trusted: reference class sum 86.592270 against its own same-form profiled wall 92.868463 = 93.2418 percent, i.e. llama.cpp achieves 101.779 ms with ~9.2 ms of non-kernel overhead in the anchor form - nothing in the reference bank is internally impossible, so "the reference is achievable" is not refuted by any figure in the record.

## THE GAP (asserted with no evidence at all)

- That 87.4 percent and 85.1 percent make the two tables like-for-like: no file pairs the reference class sum with a same-form wall, and the quotients are each cross-form (93.2418 and 83.3246 on same-form walls).
- That 19.071114 is a "measured route" saving: no measurement produces it; the derived value is `28.500003800 - 9.428890000` and three of its own banks call it a model ceiling.
- That the attention class in the pinned control is 55.309909 ms/pass for funding purposes: the mean/median spread of 21.268041 ms is in the bank and unmentioned, and the outlier pass is not characterised anywhere I could find (no cause, no screen, no paired median).
- That no *stack* of measured levers reaches the floor: the census stopped at the single-best-route framing and never summed the matched class excesses on one statistic (my median-basis sum is 25.8844645 ms, above the window's high end 25.835109 ms).
- That the R159 family's measured -15.316318 ms mean effect and its `CLOSED_NOT_DELIVERABLE` ruling are the same statement: the closure was ruled on numerics at earlier heads; no file prices the defect repair.
- My A6 phrasing ("that route" = the restored attention route) was itself under-evidenced: the restore cell alone is 0.787948 ms *slower*; only the flag is fast. Had the operator accepted my wording they would have been chasing the wrong half.

## CHEAPEST NEXT TEST

One file-only command, **0 GPU seconds**:

```
git show candidate/r116-retile:evidence/p13-1218/r153-attention/r153-analysis.json | python3 -c "import json,sys; d=json.load(sys.stdin)['clean_trace']['control-prefill']['classes']; print({c['class']:(round(c['gpu_ms_per_pass'],6),round(c['median_gpu_ms_per_pass'],6)) for c in d})"
```

Reads the attention row's two statistics side by side (expected print: `attention (55.309909, 34.041868)`; the other four classes inside 1 percent, worst 0.903 percent).

- If the lane accepts median-vs-median: the funding basis flips - attention parity bound 24.597017 ms and total matched excess 25.8844645 ms both sit **at or above** the need window (24.594484-25.835109 ms), matrix parity adds 4.304190 ms, so "fund new design" loses its necessity and the ruling becomes "price the R159 correctness repair plus the matrix gap".
- If the lane defends the mean: it must first explain the 97.846 ms outlier pass (165.929727 - 2x34.041868) in the control's attention class, which the candidate arm of the same session does not show (96.181286, clean) - until then the 97.6 percent share and the ~95 percent hypothetical are unpriced.

GPU-priced follow-up (the one that actually answers the operator), card cost ~300 s: rebuild the R159 route on the PR tip (head `ff7bb258`, source at `573233c9`) with the defect isolated - the top-10 evidence already proves the restored file alone is bitwise-correct and the flag alone is not - one paired 2x2 at the graded shape, 978 tokens, output-quality gate in the same log. Expected: if the repaired route holds >= 12 ms of the measured 14.528370 ms with pins passing, landing <= 140.86 ms = 72.25 percent (still FAIL alone) - so the decision item for the operator is the **stack** (R159 repair + matrix 4.304190 ms), not a new design; if the repair eats the gain, the fund branch is finally evidenced instead of merely asserted.

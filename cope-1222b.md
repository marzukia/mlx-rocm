# COPE-CHECK 1222b - R177/R178 ruling set (mlx-rocm, gatekeeper=cloudy)

Base audited: a1e9c45afabc10e9ba74c6a832e0447c2ef4f75a (candidate/r116-retile), read-only, this run.
Auditor read every source named below in this run; no figure below is copied from the brief.

VERDICT: BROKEN

Direction survives (the pull-request build still misses the 80 percent line on phi4-mini, and neither bank
makes a win claim), but three load-bearing clauses are contradicted by the artifacts they cite:
(1) A3's "prompt-time" 89.821974 ms block is 23.1 percent decode-phase rows, and 70.96 percent of the
volume priced into its 22.14 ms bound is decode work that already runs at that very rate;
(2) A9's "cannot be funded through any existing packed kernel" is contradicted by r178 DISPATCH-LIST.csv
itself, which records two packed QMV kernels as SOURCE_CAPABLE_NOT_SELECTED at M=977/978;
(3) A9's percentages (74.58) and shortfall (9.24 ms) do not come from its own quoted faces
(134.6331/136.1432 -> 75.60/74.76 percent, 7.4099/8.9200 ms) but from 136.4644, an earlier build's value.

## PER ASSERTION

A1. shape predicates cap the aligned packed QMV routes at M<=4 and M<=8 -> YES (source read).
mlx/backend/rocm/quantized/qmm.hip:699-721 `should_use_tiny_k_qmv_path`, cap line 719
`bool decode_like = (M <= 4);`; :747-786 `should_use_alignment_qmv_noshared_path`, cap line 774
`(M <= 8)` plus `width_enough = (N >= 1024)` and 16 B pointer alignment; :4103-4110
`wide_qmv_eligible` carries `(M >= 1) && (M <= 8)`. Both cited ranges in r178/NOT-AVAILABLE.md contain
the cap lines. So at M=512/977/978 those three routes are not selected - proven.
What is NOT proven is the generalization to "any existing packed kernel" (see A9).

A2. prompt-row selector: DEQUANT at 977/978, WMMA at 512 -> YES for 977/978 (observed, not just table),
YES-with-correction for 512, and the map provenance hole is HALF-OPEN.
The nearest-M map is a table written into the branch, not a runtime bank: `kQmmPrefillChoiceMap`
declared at qmm.hip:3733 (rows 3734-3980, closing `};` at :3981); selector `qmm_prefill_use_wmma` at
:3987-4022 with `const int T = 128;` (:4000) and `return true; // the 2.1 static policy (the WMMA arm)`
on a miss (:4022).
Rows for the tracked shapes: {977, 5120, 3072, 8, ... false} (:3831), {978, 5120, 3072, 8, ... false}
(:3880), plus 3072/3072, 16384/3072, 3072/8192, 200064/3072 at 977 and 978 - all wmma=false.
Map is NOT empty, so A2's DEQUANT leg does not collapse. It is additionally OBSERVED: the r168 trace
carries 1,125 `Cijk_Alik_Bljk...` prompt launches inside the nine steady windows with M=977 (r178
analysis.json `rows.cijk=1125`; per-shape 288/279/279/279).
512 leg: for (5120,3072,8) the map M values are 127, 710, 715, 977, 978, 1022, 1079 - nearest to 512 is
710, distance 198 > T=128, so the verdict is a MAP MISS falling back to the static WMMA policy, not an
M=710 entry voting WMMA (the entry says DEQUANT). r178/DISPATCH-LIST.csv labels exactly that
(`COUNTERFACTUAL_MAP_MISS`), and M=512 never occurs in the trace - it is a counterfactual row, so it
carries no graded weight either way.
Open hole, answered: no artifact in either bank ties a map row to a measured run; the only provenance
in the file is the comment at :3957-3963 ("static precomputed choice map (round 5, 12-11)").
Row-level provenance = UNSUPPORTED; outcome = confirmed by the observed trace.
New defect (not in the brief): r178_analysis.py:223-224 re-derives the map with the regex
`\{(\d+),...,\s*(true|false)\}`, which cannot match a row written `false }` (space before the brace) -
69 such rows in :3734-3972 alone. My own parse: 167 matches, all inside 3734-3901, against a 236+-row
table, so the derived `choice_map` rests on roughly two thirds of the entries. The 512/977/978 results are unaffected (dropped rows are M=1022/1079), but the
bank presents the derivation as complete.

A3. 89.821974 ms block, 22.14 ms and 57.15 ms projections -> arithmetic YES (all three recomputed,
decimal GB = 1e9 B); the "prompt-time" label and the bound's numerator are WRONG.
Recomputed: 10,810,942,464 B / 488.20722497296583 GB/s / 1e9 * 1000 = 22.144167 ms;
27,900,987,994 / 488.20722497296583 = 57.149888 ms; 27,900,987,994 / 1,495.4028067180352 = 18.657841 ms.
The rate itself checks out from the per-group absolutes in analysis.json: qmv weight bytes 9,059,696,640
+ 5,435,817,984 + 28,991,029,248 + 14,495,514,624 = 57,982,058,496 B over 19.3769 + 13.9851 + 55.2486 +
30.1546 = 118.7652 ms = 488.21 GB/s, and r178_analysis.py:169-170 sets both numerator and denominator to
qmv rows only - so the rate has a clean denominator (this part of A3 holds, including the
`assert len(qmv) == 256` per rep at :46 and the decimal-GB basis).
What breaks: `baseline` in analysis.json splits 89.821974 into cijk 69.032962 + dequant 0.036720
(prompt, M=977) and qmv 13.053002 + gemv 7.699290 (M=1 decode; the gemv key is (1, 200064, 3072)).
20.752292 / 89.821974 = 23.1 percent of the block is decode work. Same for the priced volume: qmv
6,442,450,944 + gemv 1,229,193,216 = 7,671,644,160 of 10,810,942,464 = 70.96 percent decode rows that
already run at 488 GB/s. Prompt-only, re-derived: 3,136,290,816 B / 488.2072 = 6.4241 ms against
69.0697 ms measured = 10.75x, not the 4.06x the published pair implies (89.821974/22.144167).
Also unread in the brief: the same kernel family measured AT the prompt row count runs packed weights at
37.07-49.88 GB/s (analysis.json cijk per-shape GB_per_s). So "the bound" prices the prompt pass at a rate
no prompt-row kernel in this bank has ever achieved - admissible as an assumption, not as a bound.

A4. layer 31 records zero prompt launches in all 9 reps, others one, decode 2 each -> YES as a file fact,
CANNOT TELL as a layer identity.
Parsed ATTENTION-CENSUS.csv myself: 288 rows, 32 distinct layer_zero_based (0..31), reps 1-9;
prefill_launches==0 exactly 9 rows, all layer_zero_based=31; ==1 exactly 279; no other value;
decode_launches==2 for all 288; status 279 FUSED_PREFILL_AND_VECTOR_DECODE + 9 NOT_RUN_CACHE_ONLY_PRUNED.
The identity, however, is the script's ordering: r177_analyze.py:268 raises unless a rep holds exactly
31 fused + 64 vector rows, :276 assigns `row["layer"] = index` (so layers 0..30 are filled in launch
order and 31 is the leftover slot). No layer tag exists in the trace. Independent corroboration that the
pruned block sits at the END of the pass (found by me, not in the brief): the prompt (M=977) launch counts
per pass are 32 for the qkv shape (5120,977,3072 = 288 rows/9) and 31 for o, gate_up and down (279/9) -
all 32 layers compute qkv, one layer's attention + o + MLP are absent.

A5. the doer's cited file:line cannot single out layer 31 -> YES.
/tmp/r177-model/mlx_lm_generate.py is readable in this host and md5 = b6d0fc6763a7cabedff830e8ea7ab1e7,
matching r177/PACKAGE-PROVENANCE.json read_generate_md5 and installed_generate_md5 (so the equality
claim checks out). Its :445-470 is the chunked-prefill loop: MLX_ROCM_PREFILL_CACHE_RELEASE guard +
mx.clear_cache() (449-450), _model_call (452-458), quantize_cache_fn (459), mx.eval of cache states
(460). The only `len(model.layers)` uses in the file are :550-551, a model/draft cache split in another
function. No per-layer branch exists anywhere in the cited range, so terminal.md:12's
`file_line=/tmp/r177-model/mlx_lm_generate.py:452-461` cannot be the cause.

A6. not a name-mapping artifact -> YES, and the window attack resolves against the artifact reading.
My own parse of the ours-side trace (26,847 rows): kernel_sdpav_1pass 928, kernel_sdpa_flash_wmma 373,
no softmax-family kernel (0 rows), no other attention-family name; slice_update_op_kernel 2613,
rope_freqs 2613, sigmoid-broadcast chain 928+373 = 1,301, binary_vv 2,762 (the bank's "2602 Add" and
"96 Multiply" are arg-signature splits inside binary_vv, not separate names - cannot tell from names
alone). Window-vs-pass attack, resolved by measurement: inside each of the nine steady windows
(profiled.json start_ns/end_ns) I count 31 fused + 64 vector launches; between the last fused launch of
a rep and the first fused launch of the next rep there are 1,257-1,263 kernel rows including all 64
vector rows and ZERO fused rows. So the 32nd prompt launch is not sitting outside the window - the
whole inter-rep region is decode work. The work does not run.

A7. rc=2 as an instrument finding, empty log as a record defect -> ruling HELD for the finding,
REFUTED for the log.
The analyzer's own source at the base gives the mechanism:
`git show a0bdc99d:evidence/p13-1218/r173-reference-partition/scripts/r173_analyze.py` :346
`return 0 if status == "PARTITION" else 2` and :266 `status = "PARTITION" if not errors and not
instrument_finding else "INSTRUMENT_FINDING"`. errors=[] and instrument_finding=true, so rc=2 is the
designed exit, not a crash. The reason is recorded, not a label: reference-analyzer-rerun.json
reads/read_c lists FIRED with different_fields per family (mlx_quantised_path and other: family_share,
kernel_ms_per_pass, launches_per_pass, wall_ms_per_pass, coverage_ratio, kernel_name, grid_shape) and
share_ratio 7.4749743 (60.933095 reference vs 13.089162 ours) - a named field. Coverage pooled
0.9264394 in band 0.85-1.00 (per-rep min 0.8938063, max 0.9331982). Anchor sanity PASS:
9592.937714565964 / 9609.1 = 0.998318 -> 0.168 percent deviation, inside tolerance 0.05.
The original R173 run also ended rc=2 with STATUS=INSTRUMENT_FINDING (r173-reference-partition/
terminal.md:22), so the rerun reproduces rather than introduces it.
The discriminator for "crash vs designed exit", read this run: that analyzer returns 2 on two paths -
:346 on normal completion, and the main() exception handler :358-363, which writes a five-key
analysis.json carrying `errors=["ANALYZER_EXCEPTION=..."]` and is the only place in the file that prints
(to stderr, :360). The banked rerun json has errors=[] plus the full family/kernel/per_rep rollup, so the
exit came from :346, not from an exception.
Against the ruling: logs/reference-analyzer-rerun.log is 0 bytes because r177_launcher.sh:18-19 redirects
stdout+stderr of a script whose only print sits on the exception path, and whose report is written to
analysis.json and terminal.md by write_text -
an empty log is the designed outcome, so calling it a record defect buys a fix for nothing. Separate
naming defect I did find: logs/reference-analyzer.rc is written by the RERUN (launcher :20), yet AUDIT-
CARD.md:7 says the original analyzer's status and rc are preserved - they are preserved, but in the r173
bank, not in that file.

A8. re-cut table before/after with launch pairs, graded-ruler = symmetric excess x 0.6536 -> arithmetic
YES, admissibility NO.
Recomputed every multiplication: 27.617472 x 0.6536 = 18.050780; 25.438449 x 0.6536 = 16.626570;
0.016612 x 0.6536 = 0.010858; 53.072533 x 0.6536 = 34.688208 (all within the printed rounding).
Launch pairs sum: 255+64+836 = 1,155; 386+97+1,411 = 1,894; win_claim=NONE on all four rows.
The buckets also sum internally: 62.203942+9.433537+15.020248 = 86.657727 (reference) and
89.821414+34.871986+15.036860 = 139.730260 (ours) - so the symmetric re-cut is consistent, and the
reference total 1,155 matches the exemplar's 1,155 launches per steady pass.
But 0.6536 is a hardcoded constant (r177_analyze.py:12 `RESCALE = 0.6536`) and the derivation recorded
for it (GATE-CHANGELOG.md:701, "the two same-session wall gaps are 66.2673 ms (profiled) and 34.6859 ms
(graded), so the rescale factor to the graded ruler is 0.6536") yields 34.6859/66.2673 = 0.523408, not
0.6536. The value actually equals 34.6859/53.0725 = 0.653556 - graded wall gap divided by the
instrumented TOTAL excess. That makes the total row circular: 53.072533 x 0.6536 = 34.6882 is the input
gap (34.6859) restated to within 0.0023 ms, and the matrix/attention/small-op graded figures are a
proportional ALLOCATION of one measured wall gap by instrumented shares - shares that carry A3's phase
mix. On the operator's ruler (uninstrumented wall) the only measured quantity in the row is the total.
Admissible as a ranking of where to look; not admissible as four graded-ruler measurements.

A9. operator-facing consequence -> gate reading YES, three wordings NO.
Recomputed from absolutes: parity = 978 / 9609.1 = 101.778521 ms; 80 percent line = 101.778521 / 0.8 =
127.223151 ms (the pin stores prefill_ms "101.778" and prefill_tok_s 9609.1 for the Phi-4-mini row at
prompt_n 978 - the line is derived, it is not printed in the file). Faces: 134.6331 -> 75.5969 percent,
7.4099 ms short; 136.1432 -> 74.7584 percent, 8.9200 ms short. Every value in the record for this build
(134.6331, 135.8587, 136.1432, 136.2922, 136.4644) exceeds 127.223151, so FAIL stands either way - but
the quoted 74.58 percent and 9.24 ms come from 136.464419 (the earlier R169 value: 74.5824 percent,
9.2412 ms), not from the quoted face range, and the lane's own previous audit card
(evidence/p13-1218/cope-1222za/card.md:24) already printed 75.60 / 74.76 for this same pair.
"31 of 32 layers plus one unresolved anomaly" - consistent with A4/A6.
"neither bank uses the card or makes a win claim" - YES: r178 verification.json card=NONE,
win_claim=NONE; r177 verification.json card=FROZEN, card_run=NOT_RUN, win_claim=NONE (the accurate
wording for r177 is "card frozen/not run", which is what AUDIT-CARD.md:3 states).
"the matrix route cannot be funded through any existing packed kernel" - NO, see REFUTED BY EXAMPLE.

A10. both banks verify in a fresh clone at a1e9c45 -> YES (my own run).
`md5sum -c` over the tracked banks at a1e9c45: r177 24 lines, 24 OK, 0 FAILED; r178 19 lines, 19 OK,
0 FAILED - matching the doer's and the gatekeeper's counts. At cdd4f9d7 the digest lists are 21 and 7
lines, as claimed. Two nuances: MD5SUMS covers payload only, five meta files per bank carry no digest
(disclosed on each MANIFEST.md META_FILES line); and each bank's own FRESH-CLONE.md/verification.json
name proof commit dc7755be, two commits behind the tip, with the re-check-after-push step unrecorded in
the bank - the tip is verified by this audit, not by the doer's clone proof.

A11. record branch published to GitHub at 11:57:07Z 2026-12-22 -> CANNOT TELL (no artifact read this
run). This worktree's origin/candidate/r116-retile is b693dc58, which is an ancestor of a1e9c45
(`git log a1e9c45a..b693dc58` is empty), so the last fetch predates the push, and neither bank carries a
push record. The lane memory names a prior occurrence of exactly this shape (mirror holds the head,
GitHub branch absent), so "published" needs the ref fetched before it counts.

A12. 4254 died of context exhaustion, not the 8G cap -> CANNOT TELL for BOTH sides.
The only artifact in these banks is one line in PROVENANCE.md ("Salvage: fleetwork-salvage/4254 at
788151fd...; its archive contains no R177 result files"). No handoff-trigger record, no memory-cap event,
no OOM line is banked in r177 or r178. The doer's own fleet line says memory_max=12G was requested "with
cause unverified", which is the honest version; the gatekeeper's context-threshold attribution is equally
unsourced at artifact level.

## COPES FOUND (class + the line)

1. Wrong denominator (phase mix), load-bearing: r178/BOUND-ARITHMETIC.md BASELINE + analysis.json
   baseline - 89.821974 ms billed as the prompt-time matrix block is 69.069682 prompt (cijk 69.032962 +
   dequant 0.036720) + 20.752292 decode (qmv 13.053002 + gemv 7.699290, both M=1) = 23.1 percent decode;
   and 7,671,644,160 of the 10,810,942,464 B priced into the 22.144167 ms bound = 70.96 percent decode
   volume already running at that rate. The prompt-only pair is 69.0697 ms against a 6.4241 ms
   weight-streaming floor (3,136,290,816 B / 488.2072 GB/s) = 10.75x, not the published 4.06x.
2. Mechanism story told as a measurement: the 488.20722497296583 GB/s is a decode-regime (M=1) rate
   carried to M=977; the same bank measures the prompt kernel at packed-weight rates of 37.0717-49.8775
   GB/s (analysis.json cijk), so the "bound" is an assumption about an unbuilt kernel, not a limit.
3. Stale number: A9's 74.58 percent and 9.24 ms belong to 136.464419, while the same sentence quotes
   faces 134.6331/136.1432 whose recompute is 74.7584-75.5969 percent and 8.9200/7.4099 ms.
4. The label that clears a failure (benign direction): "the empty log a record defect" -
   r177_launcher.sh:18-20 redirects stdout+stderr of an analyzer that writes its report to files, so a
   0-byte log is designed behaviour; the real naming defect is that logs/reference-analyzer.rc holds the
   RERUN's rc.
5. Capped / can't-be-done overreach (the operator's refused class): "cannot be funded through any
   existing packed kernel" while r178/DISPATCH-LIST.csv:28-29 records two packed routes as
   SOURCE_CAPABLE_NOT_SELECTED at M=977/978 with observed=NONE - i.e. not built, not disproved.
6. Self-graded count: the 31-launch census is witnessed by the analyzer's own hard assert
   (r177_analyze.py:268 `expected 31 fused and 64 vector rows`) and its layer slot comes from
   `row["layer"] = index` (:276); the trace has no layer tag, so "layer 31" is an ordering inference.
7. Unsourced constant + stated-vs-actual derivation mismatch: r177_analyze.py:12 `RESCALE = 0.6536`;
   the changelog's stated basis 34.6859/66.2673 = 0.523408; the value equals 34.6859/53.0725 = 0.653556,
   which makes the total graded-ruler row a restatement of its own input.
8. Partial parse presented as complete: r178_analysis.py:223 map regex matches 167 rows of a 236+-row
   table (69 rows written `false }` are invisible to it).
9. Skipped rollback not applicable, but a skipped control is: neither bank compares against the last
   known-good head a0bdc99d for the matrix question, and the two packed routes named in 5 have never had
   one paired wall taken.

## REFUTED BY EXAMPLE

- The bank refutes the impossibility clause: r178/DISPATCH-LIST.csv:28 `qmv_tiled_kernel,
  SOURCE_CAPABLE_NOT_SELECTED ... grid_y is M` and :29 `qmv_warp_shared_kernel,
  SOURCE_CAPABLE_NOT_SELECTED ... fast_grid=(ceil(N/cols),M)` - both packed, both shape-reachable at the
  graded rows, both never run (observed=NONE). NOT-AVAILABLE.md's own SCOPE line says it does not assert
  those routes are unavailable; A9 promoted that scope note into a can't-be-done.
- Exemplar (1), llama.cpp on the same card at the anchored rate (pin: Phi-4-mini Q8_0, prompt_n 978,
  9609.1 tok/s, prefill_ms 101.778) with 1,155 launches per steady pass: the reference does the same job
  at the graded rate with fewer launches than ours (1,155 vs 1,894, r177/BEFORE-AFTER.csv total row),
  so the matrix/attention gaps are unfunded work, not a physical ceiling; A3's 22.14 ms projection sits
  below the reference's whole matrix block (62.203942 ms instrumented), which is itself the evidence that
  the target rate is reachable in practice, not a cap.
- Exemplar (2), the pin's own arithmetic: the line is derived (978/9609.1/0.8 = 127.223151 ms); A9 cited
  the pin file as if it contained the line.

## THE GAP (asserted, no evidence in either bank)

- Any measurement of qmv_tiled_kernel or qmv_warp_shared_kernel at M=977/978 (the matrix lever is parked
  on a dispatch read, not on a run).
- Which sweep set the 977/978 DEQUANT rows in kQmmPrefillChoiceMap (no banked sweep cited in the source).
- The push landing of the record branch (A11) - no artifact, and the local remote ref predates it.
- The 4254 cause, both candidate attributions (A12) - no trigger record banked.
- The layer identity behind A4 (no per-layer tag in the trace).
- The 0.6536 basis as stated in the changelog (the printed pair does not produce it).

## CHEAPEST NEXT TEST

One read, no card:
`grep -n "use_fast_qmv" mlx/backend/rocm/quantized/qmm.hip | head` then
`sed -n '4884,4931p' mlx/backend/rocm/quantized/qmm.hip`.
Question it settles: is qmv_tiled_kernel (packed, grid_y = M, so M-unbounded) reachable at the graded rows
behind a switch, or dead in the selector?
- If env/flag-reachable at M>=64: A9's "cannot be funded through any existing packed kernel" is void, and
  the matrix lever becomes one small build + one paired arm (machine time), not a ruling.
- If hard-capped or gated off before M>=64: the clause stands for the current source, and the matrix
  saving requires new code - state it that way, with the line.
Cheapest zero-machine corrections, both independent of that test: restate A9 as 75.5969-74.7584 percent
and 7.4099-8.9200 ms short; restate A3 as the prompt-only pair 69.069682 ms block against a 6.4241 ms
floor, with the decode rows (20.752292 ms / 7,671,644,160 B) shown beside it.

## Items attacked that the brief did not list

- The trace provenance chain: profiled.json wheel_so_md5 637ff91e27b1ed966bec41335bd6e674 at repo_head
  ff7bb258, face phi4-mini, prompt_tokens 978, steady n=9 median 159.42679601721466 ms, stream
  adc48af7fc0a03dc - the traced build is the pull-request build, so A2/A3 are reading the graded engine
  state. The same median (159.43 ms) is a profiled-regime wall, not the graded 134-136 ms; every bucket
  figure in r177/r178 is in that regime, which is why A8's factor matters at all.
- The graded row count: the trace's Cijk_ M is 977 while the pin's prompt_n is 978 (the battery's timed
  region is the 977-row chunk plus the 1-token step). A2's "M=977 and 978" is harmless because both rows
  exist in the map with wmma=false, but the graded face's prefill chunk is 977 - worth stating once so
  the 978 counterfactual is not read as measured.
- STREAM-AUDIT.json `expected_launches_per_rep` already carries fused_attention=31, so the "31" is both
  the pre-registered expectation and the observed value: the expectation is not an independent witness,
  though my own window count above is.

## Post-card verification (this run, after the sections above were written)

`git ls-remote origin` after pushing this card: refs/heads/candidate/r116-retile =
a1e9c45afabc10e9ba74c6a832e0447c2ef4f75a, i.e. GitHub holds the audited tip. A11 upgrades from
CANNOT TELL to YES on the landing (the commit is on GitHub); the clock time 11:57:07Z is still
unsourced in any banked artifact. This card's own branch cope/1222b = d673e69c is a new branch, no pull
request opened, worktree left with zero untracked files.

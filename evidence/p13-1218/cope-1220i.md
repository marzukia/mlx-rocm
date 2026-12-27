# cope-1220i - adversarial audit of cloudy's 12-20 05:00Z-06:05Z gdn-fused rulings

Auditor: fresh xhigh reviewer (this card). Read-only: no build, no GPU, no model load, no write to the lane box. Repo read at the branch tip d250ba7, and GitHub and the bare mirror were equal at that tip before this card. Every figure below was recomputed by me from the banked raws, and the deciding artifact path or command output is named on each line.

## VERDICT

VERDICT: WEAK. Seven assertions re-derive exactly from artifacts (A3, A5, A6, A7, A8, A10, A12); four carry citation defects that do not move a measurement verdict (A1, A2, A4, A9); one cannot be re-derived at all because the record lacks the ruling artifact (A11). No published measurement was falsified, and no wall was scored on a dead arm, but two rulings exist only as relayed speech, and one of them re-cites a bar the record says is dead.

Per-assertion, one line each: A1 WEAK, A2 WEAK, A3 SOUND, A4 WEAK, A5 SOUND, A6 SOUND, A7 SOUND, A8 SOUND, A9 WEAK, A10 SOUND, A11 BROKEN, A12 SOUND.

## A1 - R73c paired session. WEAK.

Reproduced exactly (my own recompute, not the analyzer's): phi4-mini matched-position median over 2 processes and 9 matched positions is board 153.794767 ms and rollback 152.460798 ms; llama32-3b is board 127.456312 ms and rollback 127.393539 ms; both agree to the last printed digit with `evidence/p13-1218/r73c-paired-session/attempt1/analysis.json`.

The 16 per-arm rc files give mistral 2 deaths of 2 on each wheel and llama31 1 death of 2 on each wheel, and mistral has no steady rep anywhere (every mistral arm records an error at rep 1 only), so UNGRADEABLE-on-mistral and the death-rate claims are exact.

The defect is the llama31 leg. `analysis.json` and `attempt1/terminal.md` both print, for that face, board `matched_positions=[]` with `median_over_positions_ms=None` and rollback `matched_positions=[1, 2]` with `median_over_positions_ms=283.7163467775099`, and the face line reads `WALL_VERDICT UN_GRADED`. The published pair 287.0211 and 278.4793 is instead the single surviving process per arm (`steady.median_ms` in `attempt1/llama31-8b-board-process1-raw/llama31-8b-unprofiled.json` and in `attempt1/llama31-8b-rollback-process2-raw/llama31-8b-unprofiled.json`), so it is a cross-process, unpaired comparison taken from the 1st and 4th arms of the interleaving, and the analyzer refused to grade it.

The ruling card at `evidence/p13-1218/r73c-paired-session/cloudy-ruling.md` opens "per-face, per-wheel, matched-position medians over 2 processes", which is true for phi4 and llama32 and false for llama31; it also quotes an 8.54 ms spread for that face, while the analyzer's own paired figure for the surviving side is 283.7163 ms and the paired delta is not computable at all.

The conclusion nevertheless holds on a stronger footing than the wall numbers: `git diff 6312ad6 bda8aaf -- mlx/ python/` prints 0 bytes, so the two wheels carry byte-identical product source and can differ only in build metadata, which makes any speed or death difference on that pair non-attributable to the build by construction.

Build-independence is also corroborated outside R73c on two board-source builds and one current-tree build: the same rep-1 117,440,512 B allocation death on mistral is banked with the board wheel 7f741814 in `r63-cope-4157/attempt1,2,4`, with the detached board-source wheel adecf60f at head 6312ad6 in `r73b-board-equivalent/attempt1` (both processes), and with the current-tree wheel 713b00eb at head 3aa55be in `r70-board-battery/attempt1`.

Ruling A1: the verdict no-measured-win plus build-independent deaths is right and the voiding of the earlier regression claim is right; the published llama31 figure set is mislabelled as a paired matched-position read and should be re-stamped as a single-process median from an unpaired arm, or withdrawn to UN_GRADED.

## A2 - phi4 grading arithmetic. WEAK.

All five figures re-derive from `harness/pins/llama-anchors-9070xt-1209.json` (Phi-4-mini row: `prefill_tok_s` 9609.1, `prompt_n` 978, `prefill_ms` 101.778) and from the R73c raws: parity wall 978 / 9609.1 * 1000 = 101.77852 ms; 80% minimum 101.77852 / 0.8 = 127.22315 ms; board 101.77852 / 153.794767 = 66.178% and rollback 101.77852 / 152.460798 = 66.757%.

The arm attribution is the defect. The two quoted gaps, 25.24 ms and 50.68 ms, are the ROLLBACK arm's `gap_to_80_percent_ms` and `gap_to_100_percent_ms` fields; the board arm's gaps are 26.57 ms and 52.02 ms, and the percentage quoted first (66.18%) is the board's. Mixing one arm's percentage with the other arm's gaps is cosmetic for the verdict (both arms are far from both bars, and the two arms are the same source per A1) but it is a citation error in a graded figure.

For a single same-source statement the paired-arm mean median is 153.1278 ms, which gives 66.47% with gaps 25.90 ms and 51.35 ms.

## A3 - R75 peak attribution. SOUND.

The arithmetic closes: 8,707,375,104 / 15,412,675,584 = 56.49%, printed as 56.5%. Both values are in the raw `r75-confirmation/attempt1/mistral-7b-board-process1-raw/mistral-7b-unprofiled.json` (rep 1 `peak_after_bytes` and `cache_peak`) and in the process line `[rocm-alloc-stats] ... active_cache_peak=15412675584` at `attempt1/mistral-7b-board-process1-run.log:902`.

I verified the whole table rather than the one row: in `r75-confirmation/peak-table.md` all 32 rows satisfy residual = peak - noncache - dequant exactly, the dequant term is the largest single component in 32 of 32 rows, and its share of the process peak ranges 51.93% to 56.49% with median 54.02%. Dominant-as-largest-term is true; "most of the peak" is true but only just (a bare majority in every row), and the packed weight set sits inside the non-cache term on top of it, so the weight class in total is about 83% of the peak.

The confirmation arm is exactly as described: `attempt1/mistral-7b-board-process1-run.rc` is 0, the session ran 05:17:16Z to 05:17:21Z, and the raw carries 2 reps (rep 0 cold, rep 1 steady) with no error record, so there was no failure-time inventory to print.

The byte-inventory-not-rate label is banked, not just spoken: `evidence/p13-1218/r72-reauthor-spec/spec.md:7` and `r72-reauthor-spec-v2/spec.md:7` both read "The confirmation arm completed rc=0 with no death; it is a byte inventory, not a death-rate measurement."

The honest limit, and the record already states it: in `r75-confirmation/zero-card-table.md` all 25 failing reps carry `NOT_RECORDED` for device-free, active-after, peak-after and cache-peak at the failure instant, so the dominant-term finding rests on exit-time peaks from failing processes and on one surviving non-failing process, not on a death-instant inventory.

## A4 - scrub wave. WEAK.

The four named families are zero at the tip, verified over all 4932 tracked files: home-path literal 0 lines, personal-domain literal 0 lines, tailnet 100.64/10 range 0 lines, personal email 0 lines (the only email hits are upstream product addresses). The scrub wave's own pre-counts also reproduce at its parent commit: home-path family 37 files and 65 lines, personal-domain family 7 files and 7 lines, and exactly 44 non-manifest content files touched, all matching `GATE-CHANGELOG.md:432`.

Two defects. First, the manifest count: at 6869668 the root manifest has 2671 digest lines, which is the published figure, but at the tip it has 2789, and my own run `md5sum -c EVIDENCE-MANIFEST.md` from `evidence/` returns rc=0 with 2789 OK, 0 FAILED and no error lines. The published number is the scrub-wave stamp, not the tip state; the verification claim itself holds.

Second, the word ZERO is not true under the lane's own rule. The broad home family, which the lane's own finalizers gate ("the leak scan reports both the operator-family count and the broad `/home/<user>` count; either nonzero count fails finalization", `evidence/p13-1218/briefs/r26.md:15`), is nonzero at the tip: 14 lines in `evidence/p13-1218/r70-board-battery/attempt1/analysis.json` carry an absolute box path naming an account name and the project directory. That file is inside the bank the wave scrubbed (its sibling run logs and raws were rewritten in 6869668) and it is listed unchanged in both digest regimes of that bank's `MANIFEST.md`, so the survivor is deliberate-but-unnamed rather than absent from the manifest.

Counted-not-actionable items, recorded as counts: one org-handle line in `.github/CODEOWNERS` (authored by 5668c99, a repo-rule row, not a leak), 14 broad-home lines in one file, 7 files carrying the domain-redaction placeholder, and 18 of the 21 files that contain any `/home/` text carry the home-path family in split-concatenation form, so the literal identifier string occurs in 0 tracked files at the tip.

The post-scrub digest sections verify: extracting only the `# POST-SCRUB digests:` block and running `md5sum -c` gives r70-board-battery 54/54 and 55/55 rc=0 and r71-compact-lds 15/15 and 16/16 rc=0, 0 FAILED. Coverage context the claim does not state: 1002 of 3791 tracked files under `evidence/` carry no root-manifest digest line at all; the root manifest is a top-level register, not the whole-tree digest.

## A5 - round-3 fence falsification. SOUND.

The 12-line window is byte-identical: `diff <(sed -n '415,426p' board@6312ad6) <(sed -n '397,408p' 854b80b)` on `mlx/backend/rocm/flash_attention_wmma.hip` prints nothing, and both halves contain the plain `__syncthreads()` barrier at board line 422 and candidate line 404.

The b2631f8 diff is exactly one line: `git diff 854b80b b2631f8` reports `1 file changed, 1 insertion(+), 1 deletion(-)`, the whole-tree diff names only the flash file, and the changed line replaces `__syncthreads()` at line 404 with `__threadfence(); rocwmma::synchronize_workgroup()`.

Deterministic-zero holds across four banks, and stronger than claimed: r74, r74b, round-4 and round-5 candidates all print tokens `[0,0,0,0,0,0,0,0]` with full stream `4683c7ec07d165c4`, one-token `5feceb66ffc86f38` and logits `a98347c4d4be5f0c...`, while each same-session board printed `adc48af7fc0a03dc` / `3cb65cad26f0a517` / `db90f0326f0b0c00...`.

The falsification is valid but must be read narrowly: the identical window shows only that the barrier line is not a candidate-introduced deviation, and r74b shows that upgrading that barrier to a global fence plus workgroup sync changes nothing. What the window does not settle is the flag's storage class, which is the actual hypothesis: the board keeps `flag_sh` in LDS (board file lines 191-192 and the `+ 4; // flag_sh` term in its layout formula) while the candidate derives it from the host global scratch. Both facts are consistent with a real fence need, and r74b is the artifact that kills it.

## A6 - overlap audit. SOUND, and understated.

The structural overlap is confirmed at file level. `git show 0416c5a:mlx/backend/rocm/flash_attention_wmma.hip` and `git show 854b80b:...` carry the identical pad-removed layout: `sdpa_flash_wmma_smem` returns `(BM + BN) * DW * sizeof(uint16_t)` in both (32,768 B at D=128), both comment "Q and K/P use unpadded LDS tiles", and both keep "Scores, V, and softmax state ... in the temporary global scratch buffer allocated by the host".

The only differences between the two files are the R68 block-M environment knob and its launch plumbing (the `sdpa_flash_wmma_block_m()` reader, the two-argument layout signature, and the tile-selecting launch lambda), four hunks total. R71's own commit is `1 file changed, 57 insertions(+), 97 deletions(-)` against its parent, the same counts as `git diff --stat 6312ad6 854b80b -- mlx/`.

The consequence the claim does not spell out: R71 already ran this structure on the card. `r71-compact-lds/attempt1/candidate-output-run.log:11` prints `[wmma-layout] dynamic_smem=32768 scratch_bytes=17156`, the identical proof line r74 and r74b print, and `r71-compact-lds/attempt1/candidate-output-raw/phi4-mini-unprofiled.json` carries tokens `[0,0,0,0,0,0,0,0]` with stream `4683c7ec07d165c4` and logits `a98347c4...` - byte-identical to all four R74 rounds. The post-rollback re-author therefore re-tested, not a new variable, but a layout and an output signature the record already held, and the R71 label DEAD_ARITHMETIC_REORDER was never re-examined after the identical signature came back under four different layouts.

## A7 - R72 v2 arithmetic. SOUND.

Every byte equality closes: 15,412,675,584 - 8,707,375,104 = 6,705,300,480; 6,705,300,480 + 10,240 = 6,705,310,720; 17,095,983,104 - 6,705,310,720 = 10,390,672,384 against the 117,440,512 B request; and the independent-maxima walk 4,834,620,256 + 2,004,951,272 + 10,240 = 6,839,581,768. The 10,240 B transient is the spec's own tile proof (2,048 B packed input plus 8,192 B F16 output).

The packed-in-active premise is true in the r75 raws, not assumed: the dry-run line at `r75-confirmation/attempt1/mistral-7b-board-process1-run.log:5` prints `active_bytes=4077395976`, `cache_bytes=7816`, `peak_bytes=4077395976` and `packed_model_file_bytes=4077395968`, so at load time the whole active set is the packed weight set, and rep 0's `non_cache_active_bytes=4700349208` exceeds the packed 4,077,395,968 B, so the packed data is a subset of the non-cache term and adding it again is a double count.

The v1 double count is banked and the correction is banked: `r72-reauthor-spec/spec.md` (commit 220e2db) predicts `15,412,675,584 - 8,707,375,104 + 4,077,395,968 + 10,240 = 10,782,706,688`, and `r72-reauthor-spec-v2/spec.md` (commit 00f9272) carries the corrected conditional 6,705,310,720 and the corrected upper 6,839,581,768 with the explicit instruction "Do not add 4,077,395,968 B again".

One method note the spec does not flag: the upper walk takes rep 1's non-cache value and rep 0's residual value from two different reps, which over-counts the measured peak-minus-cache remainder (6,705,300,480 in both reps) by 134,271,048 B; it is labelled an independent-maxima upper, so it is conservative rather than wrong.

## A8 - R72 G1+G2 acceptance. SOUND as a judgement, with a record gap.

The phi4 legs are all satisfied same-session and I verified both raws, not just the proof file: `r72-proof-attempt2/phi4-mini-board-process1-raw/phi4-mini-unprofiled.json` and `phi4-mini-candidate-process1-raw/phi4-mini-unprofiled.json` both carry tokens `[976, 88835, 540, 52186, 382, 261, 9800, 3675]`, full stream `adc48af7fc0a03dc`, one-token `3cb65cad26f0a517` and logits `db90f0326f0b0c001bde9c943805ac8646ecc875015cd7b23486d16c145c2fc4`, 11 digest occurrences per file (10 reps plus the output gate), rc=0 both arms, and the steady counters exactly as claimed: 9 steady reps at hits=125, inserts=0, evictions=0, `cache_peak`=6,272,581,632, plus a cold rep at hits=0 and inserts=125, on both arms.

The mistral legs are stronger than the claim admits, and that is the answer to the self-accusation. The same-session board printed one-token `48af26beb80f0b14` at rep 0 before dying at rep 1 with the 117,440,512 B allocation failure (board rc=2), and the candidate reproduces the full identity triple on all three legs against banked BOARD records: `r75-confirmation/attempt1/mistral-7b-board-process1-raw/mistral-7b-unprofiled.json` (board wheel 7f741814 at head 6312ad6) and both `r73b-board-equivalent/attempt1/mistral-7b-process*-raw/*.json` (board-source wheel adecf60f at head 6312ad6) carry the same one-token `48af26beb80f0b14`, the same 8-token stream `1f9c64a3064d39df` and the same logits `99f46d9930f80cc168fcdec84eb3962f009c46943a231435cd5d9a5e8fb01a64` as the candidate.

Bank-history counts, from my own scan of the tree and counted before this card existed: the one-token digest occurs in 117 bank files across 71 directories (399 occurrences); the 8-token stream and the logits digest each occur in 4 banks, and the two carriers that are BOARD records are `r75-confirmation` (wheel 7f741814 at head 6312ad6) and both processes of `r73b-board-equivalent` (wheel adecf60f at head 6312ad6), the other two being candidate banks (r65 attempt 3 and this r72 proof). So the identity class is not a one-off and the strong legs are matched on two different board builds at the board head, not merely asserted.

The gate letter is genuinely unmet: `r72-reauthor-spec-v2/spec.md` G1 requires "bit-exact token stream and logits against the same-session board", and the doer's own status stays `R72_G1_G2_FAIL` in `proof-mistral-7b.json`, whose error list reads `board_rc=2`, `board_valid=false`, `board_complete=false`, `output_mismatch_tokens`, `output_mismatch_stream`, `output_mismatch_logits`, `output_mismatch_one_stream` (the four mismatch entries are against a null board value, not against a differing one), with `R72_G1_G2_PARTIAL_BOARD_DEATH` in `provenance.json` and `terminal.md`.

Ruling A8: ADMISSIBLE, not a bend. The substance of the gate (token stream plus logits per leg) is satisfied on artifacts, and the only thing the dead same-session board blocked is session adjacency, which the record can and should carry into the G3 identity-first re-run. The register wording is what needs fixing, in both directions: it under-describes its own evidence by framing the acceptance as a one-token provisional, and it should have named the board-build cross-session matches and the 71-directory history as the grounds.

Record gap: no artifact at the tip banks this acceptance. `GATE-CHANGELOG.md:436` states only the doer's PARTIAL_BOARD_DEATH status, and no card or ruling file for the override exists in `evidence/p13-1218/r72-proof-attempt1/` or `r72-proof-attempt2/` (each holds only driver, probe, provenance, proof, terminal and manifest files), so the override and its deferral clause survive only as relayed speech.

## A9 - round-5 stop rule. WEAK on the byte algebra, SOUND on the conclusion.

Reproduced from the bank: `r74-round5-candidate-build/phi4-mini-candidate-process1-run.log:10` prints `[wmma-layout] dynamic_smem=51200 scratch_bytes=17668`, the candidate emitted eight zero tokens, the same-session board printed the healthy phi4 class, both arms rc=0, and the bank's `MANIFEST.md` verifies 22 of 22 OK with 0 FAILED (`EVIDENCE-MANIFEST.md` 23 of 23).

The layout algebra reproduces from the sources: round-4 at c82716d2 computes `(BM+BN)*DW*2 + BM*BN*4` = 32,768 + 16,384 = 49,152 B and prints it; round-5 at 9d7c19ed computes `BM*(DW+4)*2 + BN*(DW+4)*2 + BM*(BN+4)*4` = 16,896 + 16,896 + 17,408 = 51,200 B and prints it; padded Q/KV alone = 16,896 + 16,896 = 33,792 B; two workgroups of the dead global-S layout = 2 * 32,768 = 65,536 B, exactly the capacity the record banks.

The claimed floor does not reproduce. The board's own state term is `m_arr` 256 + `l_arr` 256 + `wave_scale` 256 + `flag_sh` 4 = 772 B, and `evidence/p13-1218/r69-occupancy-read/terminal.md` banks the same number in words ("relocate the 772 B of m/l, wave-scale, and flag state out of LDS", with the walk 60,420 - 8,448 - 17,408 - 1,024 - 772 = 32,768). Adding 772 B to the round-5 layout gives 51,972 B, not 51,988 B, and the figure 51,988 and the increment 788 occur nowhere in the repo (I grepped both forms).

The floor is also over-stated as a class. Under the same reasoning the surviving configurations include the round-4 lineage plus LDS state at 49,924 B, and the unpadded layout plus LDS state at 33,540 B, so the minimum surviving footprint is 33,540 B rather than 51,988 B. Every one of them still exceeds 32,768 B, so 2 workgroups per compute unit is unreachable and the prize conclusion is unaffected.

The one configuration family that could still reach the two-workgroup goal is an LDS layout that stays at or below 32,768 B by keeping the softmax state in registers rather than in LDS or the global scratch, and nothing in the record tests or excludes it. The banked stop rule already covers that case in words ("No further attention build is made unless the operator orders one or a <=32 KB correct configuration is evidenced", `r74-round5-candidate-build/terminal.md`), so the gate as written is correct even though the arithmetic that justified it is off.

The elimination logic is valid over the three variables actually varied: the fence (r74b, one line), the S destination (round-4, S back in LDS) and the four PAD values (round-5), each dead with byte-identical output. It is narrower than the word "only" implies: what is constant in all four dead builds is not merely state placement but the whole host global-scratch data path, and the round-4 audit itself lists five objects still global there (`V_global`, `m_arr`, `l_arr`, `wave_scale`, `flag_sh` in `r74-round4-candidate-build/pad-state-audit.md`). A candidate whose scratch buffer lifetime, sizing or argument plumbing is wrong would produce the same byte-identical zeros at every LDS geometry, so the surviving suspect should be named as the global-scratch data path, of which placement is one member.

Two capacities in the argument are budget models, and the record says so: the 65,536 B figure is taken from a device line reported in `r67-headroom/attempt2/candidate-build.log` and `r69-occupancy-read/terminal.md` states "These are budget calculations, not measured occupancy", so no blocks-per-CU claim may ride the stop rule.

Context the class should not lose: in all four dead banks the candidate's own wall median was 138.52 to 144.28 ms against a same-session board of 151.38 to 154.21 ms, and none of it was scored, which is why a parked class with an operator-gated reopening beats a declared-dead one.

## A10 - product hygiene. SOUND.

`git diff 6312ad6 HEAD -- mlx/ python/` prints nothing (0 bytes of diff) at the tip, while the whole-tree diff for the same range names 2553 files, all of them evidence, harness, scripts, docs or changelog. The four candidate commits 854b80b, b2631f8, c82716d2 and 9d7c19ed are not ancestors of HEAD (`git merge-base --is-ancestor` fails for each; they live on `candidate/r73-compact-scratchpad`, `candidate/r74-round4-lds-s` and `candidate/r74-round5-pads`).

One scope note: the pre-rollback R71 commit 0416c5a IS an ancestor of HEAD, and its product change was removed by the R73 rollback bda8aaf, which is exactly why the tip diff is empty; the board-clean claim is about the tip state and it holds.

## A11 - goal-ruling reading. BROKEN as a record.

The assertion cannot be re-derived: the record lacks the artifact. There is no register entry in the repo at 12-20 05:2xZ that quotes the operator's beat-the-reference line, no row anywhere that contains the words of that line, and no row that establishes a TIE class or a plus-or-minus-5-percent band as a grading class (I grepped the changelog and every card in `evidence/p13-1218/` for the quote, for the class name and for the band in both spellings).

The verbatim-operator-order mechanism exists and was used for the rollback order in the same window (`GATE-CHANGELOG.md:424` carries the quoted line plus its message id), so a goal redefinition arriving without that row is a record defect, not a formatting quibble.

What is banked points the other way for one of the three clauses. `GATE-CHANGELOG.md:22` records the operator's 12-17 bar ruling verbatim as ">=100%" for all faces and both legs, states that it replaces the 80 working-bar line, and closes with "The 80 line is dead in every report and chart." So goal=above-100-percent agrees with the banked operator line, while "the 80-minimum stands as minimum" re-adopts, by speech, a bar the record declares dead.

The reconciliation the record can support is the cope-4159 adoption wording, which is banked at `GATE-CHANGELOG.md:418` ("both bars printed with both deficits: the 80% minimum and 100% parity"): the 80% line is a printed context denominator, not a pass bar, and only the 100% parity line is the bar. That reading needs the operator's own line banked before any arm is graded as a TIE, because the two artifacts currently in the record disagree about the status of the 80 line and no band of any kind is banked as a tie class.

## A12 - machine ledger. SOUND.

Every claimed figure reproduces from the bank's own START and DONE stamps: r73c 04:59:56Z to 05:01:21Z with 16 `ARM-START` lines and 16 `ARM-DONE` lines and `elapsed_s=85`; r74 attempt 1 05:04:40Z to 05:07:10Z rc=124 = 150 s (the timeout, correctly VOID and counted), attempt 2 05:08:43Z to 05:09:58Z rc=0 = 75 s, GPU 05:13:57Z to 05:14:09Z = 12 s; r74b 35 s + 12 s with a contiguous 05:31:06Z to 05:31:53Z = 47 s; round-4 62 s + 13 s = 75 s; round-5 35 s + 11 s = 46 s; R72 proof attempt 1 05:51:06Z to 05:51:13Z = 7 s and attempt 2 05:53:49Z to 05:54:10Z = 21 s.

No DONE line is missing anywhere I checked: all ten session logs in the window balance START and DONE pairs (16/16 for r73c, 2/2 for every GPU bank, 4/4 for the R72 proof attempt 2), and every build log carries its DONE with an rc.

The no-wall-on-a-dead-arm claim holds in the artifacts: `r74-candidate-build/gpu-attempt1/terminal.md` "No wall scored", `r74b-candidate-build/terminal.md`, round-4 and round-5 terminals each "no wall was scored", `r72-proof-attempt1/terminal.md` "no wall was scored", `r72-proof-attempt2/terminal.md` "No wall and no G3 run" with `wall_scored: false` in both provenance files, and `R74-GATE-STOP rc=1 no wall scored` printed in the session logs themselves.

Two honest exceptions to flag rather than hide. First, the r73c ruling published medians and anchor percentages for llama31-8b, a face the analyzer graded UN_GRADED because each arm had one dead process; the numbers come from surviving processes, so no wall was scored ON a dead arm, but a wall was published for a face whose pairing was already dead, which is the A1 defect. Second, "active" totals exclude the idle gap between a build and its GPU session (r74 239 s, round-4 356 s, round-5 148 s of uncounted wall), and each terminal states the exclusion in words, so the ledger is narrow but not misleading; the R72 proof attempt 1 is labelled INSTRUMENT_FAIL_PROBE_COUNTER_MAP rather than VOID, which is a word choice and the artifact supports the more precise label.

## Findings that stand on their own

1. The r73c ruling's own wording ("matched-position medians over 2 processes") must be corrected at the bank for the llama31 face, and the paired figure for that face should be either the analyzer's UN_GRADED or a re-stamped single-process pair.

2. The graded gaps for phi4 must name their arm; 25.2 and 50.7 ms belong to the rollback arm, 26.6 and 52.0 ms to the board arm, and the same-source pair mean is 25.9 and 51.3 ms.

3. The scrub wave left 14 absolute box paths (14 lines, 1 file) inside a bank it visited, and the lane's own broad-home rule makes a nonzero broad count a failed finalization; the root manifest is 2789 OK at the tip, not 2671, and 1002 tracked evidence files carry no root digest line.

4. Two rulings in the window have no artifact at the tip: the R72 G1+G2 acceptance over PARTIAL_BOARD_DEATH, and the goal/TIE-class ruling. Both must be banked as cards or changelog rows with the operator's line quoted verbatim, per the pattern already used for the rollback order.

5. The R71-versus-R74 overlap means the compact-scratchpad class has been killed twice, once pre-rollback and four times post-rollback, always with the same output signature; the surviving suspect should be renamed from state placement to the global-scratch data path, and the R71 label DEAD_ARITHMETIC_REORDER was never re-tested against that signature.

6. The stop-rule floor should read 51,972 B for the round-5 lineage and 33,540 B for the minimum surviving configuration, with the 772 B state term as the artifact-backed increment; the two-workgroup conclusion is unchanged.

7. The tip moved after my read point: at the time this card was filed, `gdn-fused` on both remotes had advanced to 7752c2db with five banks (R72 G3 attempts 1-3, an analyzer null-handling fix and a G4 wall terminal) committed 06:08Z to 06:31Z, all outside this audit window, so every figure above is stated for the tip d250ba7. One of those post-window banks is worth naming because it is the mechanism this card asked for: `evidence/p13-1218/r72-g3-analyzer-fix/ruling-note.md` banks a Cloudy correction in the record itself and rules "A dead arm is an abstention, not a value mismatch", which is the same treatment of a dead board arm that A8 turned on, now written down instead of relayed.

## Scope of this card

No GPU command, no build, no model load, no write to the lane box, no pull request, no answer-key change, no anchor change, no hardware reframing and no vLLM touch. Identifier families are reported as counts only in this document, because naming the pattern is the leak. This card is cut from the gdn-fused tip d250ba7, the tip at read time, and is not covered by the root evidence manifest until the next doer manifest refresh.

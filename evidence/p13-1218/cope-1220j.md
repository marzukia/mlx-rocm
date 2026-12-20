VERDICT: BROKEN

# COPE card 1220j - gatekeeper audit of the R72 PR packet claims

The 80 percent reading (A2, A3, A8) re-derives exactly and holds. Two load-bearing claims are contradicted by files I read this run: the identifier-scan zero (A6) and the status block (A12), and the memory sentence (A7) is arithmetically right only as a max-to-max comparison. The pinned head named in the question is now seven commits behind the live branch head; it moved twice while I audited it (46aeadc at 07:51:39Z, then 7b6cf73). Most of the content I called missing (A11) landed at 07:49:56Z, one commit before a CI formatter round.

## Anchors I read this run

- Pinned head ac10e73 ("apply operator 80 percent PR gate"), stamped 2026-12-20 07:11:41Z; base 3b87648974d5249758e069150c09447ae70ef8b0 confirmed as the worktree head and as an ancestor of the PR branch.
- Live PR branch head moved under me: eba2e2d (07:21:37Z) then 2ba33d6 (07:45:34Z), a8689f2 (07:49:56Z, R78 packet rebuild), 0fd014e (07:51:03Z, formatter fixes), 46aeadc (07:51:39Z, restamp).
- Product-code diff 8f686719..46aeadc for mlx/ and python/ prints nothing (my own `git diff --stat`), so the measured-wheel identity still holds at the live head, not only at the pinned head.

## PER ASSERTION

### A1 provenance - YES

- `git diff 8f686719..ac10e73 -- mlx/ python/` prints nothing (823 files changed in total, all under evidence/ and GATE-CHANGELOG.md).
- Wheel and version stamps re-read from the banked session log, not the box: evidence/p13-1218/r77-attempt1/session.log line 2 carries control md5 7f741814096164ab1883328c11882965 version 0.32.3.dev20261219+6312ad6c and candidate md5 6552c32444b5a7a4edced958511af1e9 version 0.32.3.dev20261220+8f686719.
- Caveat: that session log is banked only from 8310caf (07:19:44Z). At the pinned head ac10e73 the R77 raws were box-only, so A1's pointer ("read-only ssh") was the only route at the pinned SHA. Both arms also stamp repo_head 8f686719 (fix) and 6312ad6 (control) per arm line, lines 4-21 of the same file.

### A2 the 80 percent reading - YES (all seven re-derived)

Denominator named once: harness/pins/llama-anchors-9070xt-1209.json per-face prefill_tok_s; numerator is each run's own printed prompt_tokens divided by my own median of the banked steady walls. R77 rows from evidence/p13-1218/r77-attempt1/r77-results.json and the per-process raws; G5 rows from evidence/p13-1218/r72-g5-attempt2/ g5-results.json.

| face | ptok (pin n) | pooled ms | pct | matched ms | pct | 80 line ms |
|---|---|---|---|---|---|---|
| gemma-4-e4b | 982 (982) | 183.8218 | 136.704 | 183.5072 | 136.939 | 314.11536 |
| nemotron-e4b | 982 (982) | 183.8761 | 117.784 | 184.0818 | 117.652 | 270.72030 |
| qwen35-4b | 1005 (1005) | 262.7835 | 96.377 | 262.5385 | 96.467 | 316.57931 |
| llama32-3b | 1022 (1021) | 127.2556 | 95.058 | 127.4285 | 94.929 | 151.20848 |
| llama31-8b | 1022 (1021) | 253.9664 | 139.742 | 255.0065 | 139.171 | 443.62260 |
| mistral-7b | 1079 (1077) | 272.8041 | 94.219 | 272.2390 | 94.414 | 321.29160 |
| phi4-mini | 978 (978) | 154.7809 | 65.757 | 156.0452 | 65.223 | 127.22315 |

- Every quoted wall and every quoted percent reproduces to the fourth decimal. Nothing in A2's figure set is wrong by more than 0.01 point.
- The two statistics differ by at most 0.571 points (llama31-8b) and 0.534 points (phi4-mini); the fits faces move by 0.235, 0.132, 0.090 and 0.129 points. No verdict changes under either statistic.
- Token-count basis: three runs print more prompt tokens than the pin's prompt_n (1022 vs 1021, 1079 vs 1077). Recomputed on the pin's own token counts the same walls give llama32 94.965 (down 0.093), llama31 139.607 (down 0.135), mistral 94.044 (down 0.175). Six of seven still clear the line. The rate ratio is the defensible basis; the packet's column label is not (see the new packet label finding below).
- Denominator drift in the reading itself: llama31 and mistral come from the G5 battery (07:16Z era, wheel 6552c324) while the four fits faces come from R77; only R77 carries a shape control. Six-of-seven is therefore a cross-session board, not one session.

### A3 the failing face - YES, with the pair A3 omits

- 154.780886 ms re-derived from g5-results.json (candidate arm, pooled).
- 80 line 127.22315 ms = 978 / (0.8 x 9609.1) x 1000; gap 27.55773 ms (A3's 27.5577); percent 65.757 (A3's 65.8).
- Omitted: the same-bank known-good arm is 154.565674 ms, so the fix made phi4-mini 0.215212 ms SLOWER and its own gap is 27.34252 ms. The face never cleared the line on any wheel in the record.

### A4 cross-session legality - NO as stated (band YES)

- Band is quotable: r72-g5-attempt2/driver.log line 3 stamps shape_gate=phi4_board_152.4-157.8_ms_scatter_le_5.5 and r72-g4-correction/provenance.json line 10 repeats it. Root origin: GATE-CHANGELOG.md line 341 - the band is the span of six banked default-state medians (152.378, 154.119, 154.631, 155.810, 156.367, 157.832), scatter 5.454 ms, and that row says plainly "it is a derived set median, not a fresh-run measurement".
- Control re-derived from the R77 raws by me: phi4 board pooled median 153.424325 ms (18 steady reps) and median-of-matched-position-means 153.554177 ms, both inside the band; mean-of-means 159.436 ms sits outside it. So the 153.5542 figure is real and the shape gate passes.
- What the control does NOT buy: session.log lines 4-21 show board arms for phi4-mini only; the four fits faces ran candidate arms only, so R77 has no known-good row for them at any statistic. A same-face control on the other wheel certifies box health for an absolute rate-versus-frozen-pin comparison; it cannot make millisecond rows from different sessions interchangeable, and it cannot support the packet's "no face is below the pre-work baseline" for those four. The fits-face rows are legal against the pin and illegal against each other.

### A5 scope claim - YES, but by a different route than the packet says

- Counter readings I re-read per rep: phi4-mini fixed build resident_entries 125, resident_bytes 6272581632, scratch_pool_bytes 0, scratch_uses 0, cache_peak 6272581632 (r72-g5-attempt2/ phi4-mini-candidate-process1-run.log lines 137-1271), identical cache_peak to the control arm lines 137-1271 of the board file; llama32-3b fixed build cold inserts 191, steady hits 191, cache_peak 5448400896, scratch_uses 0 (r77-attempt1/ llama32-3b-candidate-process1-run.log lines 202-1932).
- Mechanism in product code at the head: qmm.hip lines 4390-4394 set scratch_mode only when packed_read_eligible and dequant_cache_scratch_needed(projected_bytes); the predicate sits at line 1109 and the pool at lines 1085-1107. A face that fits under the effective cap never takes the branch, so its scratch counters read zero by construction.
- The three all-zero faces are a different condition, not that one: gemma, nemotron and qwen print hits 0, inserts 0 and cache_peak 0 on every rep, meaning the dequant cache never engages for their weight format at all - so zero scratch counters say nothing about the fix being off. Inertness for them is evidenced by the known-good side printing the same zeros, which I verified myself: r73b-board-equivalent/attempt1 and r70-board-battery/attempt1, per-face process1 raws, steady reps: gemma hits 0 / inserts 0 / cache_peak 0 on both banks; nemotron and qwen identical; llama32-3b hits 191 and cache_peak 5448400896 identical on both banks and to the fix build.
- Label that must be fixed: those two banks run wheels adecf60f and 713b00eb, not the control wheel 7f741814. The inertness evidence is same-source different-build, and the packet calls it "inert on the R70 head run" without naming a file list.

### A6 identifier scan - NO (the spoken sentence is refuted)

Tracked file count at the pinned head: 5,364 (my own `git ls-tree -r --name-only ac10e73 | wc -l`) - that figure is right. Counts only, per family, at the pinned head (my own `git grep`):

| family | hits |
|---|---|
| guest account name | 0 |
| personal home path | 0 |
| tailnet address range | 0 |
| personal domain and mail domain | 0 |
| model mount path | 0 |
| box-name word, bare | 64 occurrences in 40 lines across 36 files |
| private address block (192.168/16) | 7 lines, all upstream code and docs |
| operator handle | 1 line, .github/CODEOWNERS line 1 |

- So "ZERO personal identifiers across all 5,364 tracked files" is false as spoken: at least two families are non-zero and the bare box-name family is 40 lines deep.
- My own re-check of the doer's re-check: the file count 36 is right; 64 is the occurrence count, the line count is 40; and one of the 36 files is upstream code (an ARM ISA name in mlx/backend/cpu/simd/type.h), 39 lines in 35 files are lane-authored evidence. The re-check is closer to the truth than the sentence but still mixes occurrences with lines.
- Classification: every non-evidence hit is upstream or repo config; nothing lane-authored sits in product code. The correction owed to the operator is a count, not a scrub.

### A7 memory proof - figures YES, the sentence NO

Field names: peak_after_bytes is a per-rep field in the *-unprofiled.json raws; active_cache_peak is the run-log tail line. They are not the same number. My maxima from the G5 raws:

| face | known-good p1 / p2 | fixed p1 / p2 |
|---|---|---|
| llama31-8b | 16539620352 / 16290059200 | 14520094208 / 14520094208 |
| mistral-7b | 15412675584 / 15287845880 | 15277097984 / 15138948096 |

- Rep coverage: every llama31 process ran 10 reps with rc=0; the process that died after 2 reps is mistral board process 2 (rc=2, malloc_failures=6), not a llama31 process. The llama31 board process at the top of the range printed malloc_failures=1 with rc=0.
- cache_peak 8707375104 to 8489271296 = -218103808 B verified; resident_entries 0, resident_bytes 0, scratch_pool_bytes 117440512, scratch_uses 81 cold then 219 steady per rep verified; card total 17095983104 B verified.
- (i) Floor-to-floor reduction is 16290059200 - 14520094208 = 1769964992 B; the extra 16539620352 - 16290059200 = 249561152 B is the known-good arm's own process-to-process spread. So the top of the range is an excursion on top of a real flat reduction, and the two effects must be quoted separately.
- (ii) Max-to-max on llama31 IS admissible (10 vs 10 reps, both rc=0); it is not admissible on mistral, where the known-good side lost a process at rep 2.
- (iii) peak_after_bytes is the right family for a headroom claim (per-rep allocator high-water, printed with card_total_bytes in the same row): 16539620352 B is 96.75 percent of the card, 14520094208 B is 84.93 percent. It is not proof of the crash cause: the recorded death is a 117440512 B request and the top-peak process still had 556362752 B of printed headroom, so "card full" as a mechanism is a story, not a measurement. The measured crash signal is malloc_failures (board 1 and 6; fixed 0 in all four processes).
- Sentence that IS supported: "on llama31-8b the fixed build prints peak_after_bytes 14520094208 B in both processes; the known-good build prints 16290059200 B and 16539620352 B, so the floor-to-floor drop is 1769964992 B and the largest single-process peak drops 2019526144 B; the known-good process at that peak printed malloc_failures=1 and both fixed processes printed 0."
- "Drops a measured 2.0 gigabytes" survives only as decimal GB on the max-to-max basis; in GiB it is 1.88.

### A8 the corrected number - YES

- 272.804053 ms at the run's 1079 tokens = 3954.86 tok/s; against the frozen 4197.9 = 94.219 percent; parity wall at that token count = 1079 / 4197.9 x 1000 = 257.0334 ms; shortfall 15.7706 ms.
- Distance from parity in points = 100 - 94.219 = 5.781, so 5.8 is right and the packet's printed 4.95 at the pinned head is not reproducible from any banked number I read. 4.95 would need a 95.05 percent reading, i.e. a 270.42 ms wall that appears in no G5 or R77 row. The live head prints 5.8, so the correction is already applied.

### A9 the next-move ruling - prices YES, stacking NO

All four figures re-read from evidence/p13-1218/r76-zero-card/terminal.md at the head: fix wall 154.7809, 80 line 127.22315305283531, gap 27.557746947164688; candidate 1 conditional 19.176551 ms with residual 8.381195947164688; candidate 2 12.189263662805203-21.337363759034474; candidate 3 upper bound 13.949319718982522.
- Additivity is not measured anywhere: that file states "Fix-wall equivalents are scaled shares, not new measurements" and "ranges and upper bounds are not win claims", and it does no stacking arithmetic. The 31.4-40.5 ms range is my own sum (19.176551 + 12.189264 = 31.365815; 19.176551 + 21.337364 = 40.513915; margins over the gap 3.808068 and 12.956168). Calling it a route was an inference.
- Candidate 1's "conditional" qualifier is now resolved by a bank: r79-attempt1/terminal.md LAYOUT lines print dynamic_smem 32768, local_shared_bytes 32768, state_lds_bytes 0 for both processes, so the pre-registered condition fired.
- And the same bank measures the price: candidate pooled 149.169200 ms against the known-good pooled 155.357972 ms and the G5 fix-build 154.780886 ms. Measured saving 5.611686 ms, which is 29.3 percent of the 19.176551 ms price. Percent of reference 68.226; gap to the line is still 21.946050 ms.
- Consequence for the ruling: with the measured 5.611686 in place of the predicted 19.176551, the 1+2 stack prices at 17.801 to 26.949 ms, which no longer reaches the 27.557747 ms gap. Stacking is no longer a route on the evidence; the ranking needs re-pricing before a second build.
- Cheapest route never compared: no wheel in the record puts phi4-mini under the line (known-good 154.565674 ms, fix 154.780886 ms, R79 149.169200 ms), so a known-good-versus-candidate read could never have cleared this gate; that fact was not put in front of the operator with the gate.
- New cope in the R79 bank itself: the board arm's matched statistic is 199.166644 ms, outside the 152.4-157.8 band, spread 120.365667 ms; the gate passed on the pooled statistic 155.357972 ms only.

### A10 format checks - NO

- The repo does carry a reviewable format gate at the pinned head: .pre-commit-config.yaml (check-yaml, clang-format, black, isort, cmake-format) and .github/workflows/build_and_test.yml line 25 runs pre-commit/action, so the gate fires at PR open.
- scripts/ at the pinned head holds only build.sh, p7_overlay.py and pr_evidence.sh. There is no line-wrap detector in the repo, and pre-commit does not cover prose wrapping in markdown.
- So an ad-hoc detector in /tmp satisfied neither requirement: it is not reviewable and it was not the gate the repo defines. The live head's check-lines section now reports a `pre-commit run --all-files` PASS with named hook lines, which is the right instrument; the wrap claim still has no repo-carried tool behind it, only a dry case in evidence/p13-1218/r78-addendum/.

### A11 completeness verdict - YES at the pinned head; superseded at the live head

Files read at the pinned head: r72-pr/pr-body.md, r72-pr/cloudy-verdict-card.md, r72-pr/evidence-manifest-comment.md, r72-pr/EVIDENCE-MANIFEST.md, MANIFEST.md.
- Improvement table: absent at the pinned head (three prose gate rows, no reference column, four fits faces absent) - CONFIRMED.
- Artefact summaries: evidence-manifest-comment.md is 24 bare paths with no statement of what each bank proves - CONFIRMED.
- The four R77 rows: the body lists them as an OPEN-HOLD item "must be inserted when banked" - CONFIRMED absent.
- Route-proof section: absent (only a "Post-PR scope note" sentence) - CONFIRMED.
- Plain-English description: the body's only description is the line "R72 packed-read scratch staging for over-cap dequant sets", a label not a description - CONFIRMED.
- Check lines and CI position: absent - CONFIRMED. CI does fire at PR open (build_and_test.yml lines 3-10: pull_request, plus push to main and test/*), so "CI runs only at pull-request open" is nearly right but not exact: a push to test/* also runs it without a PR.
- Memory section predicting instead of measuring: "Predicted peak 6.71 GB conditional; this is not a measured peak" while the raws carry measured peak_after_bytes - CONFIRMED.
- Items the operator's ask needs that I did not list, all verified: 1. per-row build provenance (wheel md5 and repo head) in the body; the pinned body has none, so a reviewer cannot bind a row to the PR head (r77-attempt1 session.log lines 1-21 carry it). 2. a decode scope line: the standing rule is parity on decode and prefill; the pinned body says nothing about decode, and banked decode rows exist only for older builds. 3. a file list behind the crash-rate sentence: "board 10/20 over-cap processes" is not reproducible - across the three graded batteries (r72-g3-attempt3, r72-g4-attempt1, r72-g5-attempt2) my count is 8 board processes with allocation failures out of 20 over-cap board processes (8+8+4). Candidate side: no file in any of the five G attempts carries malloc_failures>0, so 0 is right; the 40 denominator I did not verify. 4. the sign of the phi4 delta (+0.215212 ms slower than known-good), printed as NEUTRAL under a Cloudy band rather than the operator's. 5. the PR link the operator asked for: open PR count is 0 (my own GitHub API read).
- Status at the live head: sections 1-9 now exist (what the change does, improvement table, per-face rows with provenance, route proof, memory proof, artefact summaries with file counts and manifest md5s, check lines). New label error introduced there: the table column "reference wall ms (frozen pin)" prints run-token parity walls (mistral 257.0333, llama31 354.8981, qwen 253.2634, llama32 120.9668) which are not the pin's printed prefill_ms (256.557, 354.556, 253.261, 120.848). Same for the sentence calling the known-good minimum of llama31 peak_after_bytes "14520094208 B", which is the fixed-build value; the known-good minimum is 16290059200 B. And the line "the process carrying the 16.5 GB figure died after 2 reps (R73C board process 2)" is refuted by the file that carries that figure: r72-g5-attempt2/llama31-8b-board-process1 ran 10 reps rc=0.

### A12 status claims - NO on three of five

- Open PR count 0: VERIFIED (GitHub API, state=open, length 0).
- R78 "ordered and not yet landed": REFUTED. Packet rebuild landed at a8689f2 07:49:56Z with two more commits after it.
- R79 "ordered and not started": REFUTED. Branch candidate/r79-register-attention exists at ad68af9 (72 insertions, 138 deletions, mlx/backend/rocm/flash_attention_wmma.hip) on GitHub and its battery is banked at r79-attempt1/ (47 files), stamped build 07:34:44Z-07:37:43Z and session 07:38:49Z-07:39:01Z.
- "Both candidate branches equal on GitHub and the bare mirror": true at my exit read, false twice during this audit. candidate/r72-packed-read-v2 is 8f686719 on both (ls-remote against both). The PR branch lagged on the mirror while I read it (mirror eba2e2d against GitHub 0fd014e, then 46aeadc); at my exit read both name 7b6cf73, and r79-register-attention is ad68af9 on both. The equality line is therefore a lag risk, not a verified invariant: it holds only a few minutes after each push.
- Box idle: VERIFIED (my own ssh read: load average 0.00 / 0.11 / 0.44, no build, python or HIP processes).
- Bank location: at the pinned head the R77 and R76 attempt directories were box-only (r77-attempt1 added at 8310caf, r76-zero-card at eba2e2d). At the current branch head both are in the repo (62 and 9 files). The raws also remain on the box (the R77 attempt directory under the box home account, listed by me).

## COPES FOUND

- The incomplete scan presented as a zero: "ZERO personal identifiers across all 5,364 tracked files" against 40 lines / 64 occurrences of the bare box-name word, 7 upstream private-range lines and 1 config line for the operator handle.
- The stale number: packet's "4.95 points" (A8) and "board 10/20 over-cap processes" (recount 8/20); the pinned head's whole claim set is 40 minutes older than the branch it describes.
- The moved denominator: three runs grade against a rate pinned at a different token count (1022 vs 1021, 1079 vs 1077); the live table labels run-token parity walls as "frozen pin".
- The label that clears a failure: "counter-inert" for the three all-zero faces, where the counters never engage at all; and R79 "R79_GATE_PASS" carried by the pooled statistic while the same bank's matched statistic (199.166644 ms) sits outside the band.
- The mechanism story told as a measurement: "the memory peak drops a measured 2.0 gigabytes" (max-to-max plus an excursion) and "card full" as the crash cause (556362752 B of printed headroom at the top peak; the measured signal is malloc_failures).
- The self-graded pass: the 152.4-157.8 band is a lane-derived span of six old medians, restated in provenance files as if external.
- The unsourced status: R78 and R79 lines and the mirror-equality line carried no source; two are refuted by commits on the same branch.
- The bank claim that is a sentence rather than a file list: "their counters were inert on the R70 head run" and "board 10/20" - the proof files exist (I named them above) but the packet never listed them.
- The invented gate risk: NEUTRAL is graded against a 5.45 ms lane band while the operator's standing rule is "+- 5% is considered a pass" and parity 100 percent; the two are not the same ruler and the body does not say which one it is applying to phi4.

## REFUTED BY EXAMPLE

- Necessity: "the fix is provably inert where the weights fit" needs the scratch counters to be meaningful on those faces. Counterexample from the record: gemma, nemotron and qwen print hits 0, inserts 0 and cache_peak 0 on the fix build AND on the known-good side (r73b-board-equivalent/attempt1 and r70-board-battery/attempt1, per-face process1 raws, steady reps). All-zero counters cannot distinguish "off because it fits" from "never on this route", so the proof runs through the paired zero files, not through the counters.
- Possibility: "six of seven clear the 80 percent line" does not licence "the PR is ready". The seven-face board is cross-session and the seventh face sits 21.946050 ms under the line even after the best build in the record (R79 149.169200 ms).
- Ceiling: "candidates 1+2 stack to 31.4-40.5 ms so stacking is the route". R79 measures candidate 1 at 5.611686 ms, so the same sum is 17.801-26.949 ms and the route is closed at the top end.

## THE GAP

- A12's R78/R79 status lines and the mirror-equality line: asserted with nothing behind them at the time I said them.
- A6's zero: asserted without the bare-word family in the scan.
- A9's "stacking is the route": no bank measures two levers together; the sum was my arithmetic and I stated it as a ruling.
- A4's legality step: no bank pairs a fits-face row with a known-good row in R77; I asserted comparability from a control on another face.
- A11's floor was right but I did not check that the branch was moving: the packet I judged stale was already being rebuilt while I read it.

## THE COST

From the stamps in the branch and the banked logs (all UTC):
- 07:11:41Z pinned packet, 07:14:59Z operator asks for a complete packet, 07:45:34Z corrections, 07:49:56Z rebuild, 07:51:03Z formatter, 07:51:39Z restamp: 365 s of lane time spent rebuilding a packet whose gaps I found after the operator asked, not before.
- R79 build 179 s plus 257 s of arms ran on the box at 07:34:44Z- 07:39:01Z, i.e. before my stacking ruling was testable; that machine time was ordered on a 19.176551 ms prediction that measured 5.611686 ms, so 436 s bought a 29.3 percent realisation and no gate.
- Messages owed because of my own errors: one correction on the identifier zero, one on the 2.0 GB sentence, one on the R78/R79 status block, one restating the stacking ruling. Four operator messages, on top of the completeness round the operator ordered.

## CHEAPEST NEXT TEST

One zero-card read, no build: restate the phi4 arithmetic in front of the operator - line 127.22315305283531 ms, best wheel in the record 149.169200 ms (R79), residual 21.946050 ms, and the re-priced 1+2 stack 17.801-26.949 ms - and ask whether "everything has hit 80 percent prefill" is literal for this PR or whether phi4 ships as a named branch item.
- If the gate is literal: the R72 line cannot open on any banked build; expected outcome is a PARK, and the R79 arms already banked (5.611686 ms) tell us the attention lever cannot close 21.946050 ms alone, so a second build should not be ordered on the current price list.
- If the operator excepts phi4: the packet at 46aeadc opens now with the three label fixes listed under A11 (pin-column label, known-good minimum, the died-after-2-reps attribution), and the memory sentence rewritten to the floor-to-floor form in A7.

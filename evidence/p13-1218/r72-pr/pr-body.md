## 1. What this change does

The two biggest models ran out of memory and died part-way through a run. The fix stops holding a full-width copy of the compressed weights in memory and instead unpacks each weight block into one small reused buffer. The smaller models that already fit are untouched, and the change proves that by switching itself off for them.

The evidence packet also corrects the line-wrap detector's treatment of adjacent MD5/SHA checksum rows as code/layout. The intentional prose-wrap dry case still fails as required.

## 2. Operator gate line

Operator msgId 1584104826504085579, verbatim: "80% is solely for this pr, not the end goal" and "If everything has hit 80% prefill send me the pr".

End-goal msgId 1584079288196407328, verbatim: "You don't need to compare against the reference, you need to beat the reference. Compare to the reference for context but the goal is to beat it".

Operator decision msgId 1584146057908985859, verbatim: "Crash fix but I'm not merging pr til everything is 80% min then cope check go". PR opens now; merge remains withheld until every face is at or above 80 percent prefill, then cope check go.

## 3. Shipped-wheel merge table (R105)

The main rows use the R102 shipped-wheel unprofiled raws. R103 is demoted context and is not the PR binary.

| model | shipped median ms | tokens | run rate tok/s | percent of frozen reference | 80 gate | parity | head | wheel md5 |
|---|---:|---:|---:|---:|---|---|---|---|
| gemma-4-e4b | 183.143584 | 982 | 5361.913 | 137.21% | MET | BEATS | d4428f7d9473a36ad9015d6aa018ed0bcfb541ca | 23039c8fa8777db8ec83763fef442fc0 |
| nemotron-e4b | 183.369011 | 982 | 5355.321 | 118.11% | MET | BEATS | d4428f7d9473a36ad9015d6aa018ed0bcfb541ca | 23039c8fa8777db8ec83763fef442fc0 |
| qwen35-4b | 260.670700 | 1005 | 3855.439 | 97.16% | MET | DOES-NOT-BEAT | d4428f7d9473a36ad9015d6aa018ed0bcfb541ca | 23039c8fa8777db8ec83763fef442fc0 |
| llama32-3b | 124.853367 | 1022 | 8185.602 | 96.89% | MET | DOES-NOT-BEAT | d4428f7d9473a36ad9015d6aa018ed0bcfb541ca | 23039c8fa8777db8ec83763fef442fc0 |
| mistral-7b | 266.205427 | 1079 | 4053.261 | 96.55% | MET | DOES-NOT-BEAT | d4428f7d9473a36ad9015d6aa018ed0bcfb541ca | 23039c8fa8777db8ec83763fef442fc0 |
| llama31-8b | 249.383762 | 1022 | 4098.102 | 142.31% | MET | BEATS | d4428f7d9473a36ad9015d6aa018ed0bcfb541ca | 23039c8fa8777db8ec83763fef442fc0 |
| phi4-mini | 151.137750 | 978 | 6470.918 | 67.34% | NOT_MET | DOES-NOT-BEAT | d4428f7d9473a36ad9015d6aa018ed0bcfb541ca | 23039c8fa8777db8ec83763fef442fc0 |

PHI4 SHORTFALL: 151.137750 - 127.223153 = 23.914597 ms. The requirement moved 3.643136 ms because the build wall changed, not the ruler.

R103 context remains stamped with head ad68af9ff436161a419f2438e5823c3e5a9dc344 and wheel md5 6f67866e9dd1345dddc0412b82afd469; it is not used as the PR binary. Evidence: `evidence/p13-1218/r105-shipped-table/`.

## 3A. Superseded-not-deleted R77/G5 table

The rows below are superseded-not-deleted. They are not the PR binary; the R105 table above is authoritative for the shipped wheel.

| model | reference wall ms (frozen rate; run tokens) | token pair (run/pin) | known-good build wall ms (run tokens) | fixed build wall ms (run tokens) | percent of reference (run-token rate) | verdict at the 80 gate | verdict against parity | crashes known-good over processes | crashes fixed over processes |
|---|---|---|---|---|---|---|---|---|---|
| mistral-7b | 257.0333 (frozen rate 4,197.9 tok/s) | 1079/1077 | 326.5870 (G5; single survivor) | 272.8041 (G5) | 94.2% (G5) | MET | DOES-NOT-BEAT | 1/2 (G5; process 2 NO_BOARD_BASELINE) | 0/2 (G5) |
| llama31-8b | 354.8981 (frozen rate 2,879.7 tok/s) | 1022/1021 | 276.9776 (G5) | 253.9664 (G5) | 139.7% (G5) | MET | BEATS | 0/2 (G5) | 0/2 (G5) |
| phi4-mini | 101.7785 (frozen rate 9,609.1 tok/s) | 978/978 | 154.5657 (G5) | 154.7809 (G5) | 65.8% (G5) | NOT_MET | DOES-NOT-BEAT | 0/2 (G5) | 0/2 (G5) |
| gemma-4-e4b | 251.2923 (frozen rate 3,907.8 tok/s) | 982/982 | no row (R77 candidate-only fits battery) | 183.8218 (R77) | 136.70% (R77) | MET | BEATS | no row (R77) | 0/2 (R77) |
| nemotron-e4b | 216.5762 (frozen rate 4,534.2 tok/s) | 982/982 | no row (R77 candidate-only fits battery) | 183.8761 (R77) | 117.78% (R77) | MET | BEATS | no row (R77) | 0/2 (R77) |
| qwen35-4b | 253.2634 (frozen rate 3,968.2 tok/s) | 1005/1005 | no row (R77 candidate-only fits battery) | 262.7835 (R77) | 96.38% (R77) | MET | DOES-NOT-BEAT | no row (R77) | 0/2 (R77) |
| llama32-3b | 120.9668 (frozen rate 8,448.6 tok/s) | 1022/1021 | no row (R77 candidate-only fits battery) | 127.2556 (R77) | 95.06% (R77) | MET | DOES-NOT-BEAT | no row (R77) | 0/2 (R77) |

After R77, six faces MET at 80 percent on the fixed build; phi4-mini is NOT_MET at 65.8 percent, 27.557733 ms short of the 127.223153 ms line on fix wheel 6552c32444b5a7a4edced958511af1e9. The paired-baseline statement is limited to mistral-7b, llama31-8b, and phi4-mini, which have paired rows in the G5 bank. Gemma-4-e4b, nemotron-e4b, qwen35-4b, and llama32-3b are pin-graded only because R77 ran no known-good arms for those faces.

Mistral correction: 272.8041 ms at 1079 tokens = 3,955.2 tok/s against the frozen 4,197.9 = 94.2 percent; parity shortfall = 100 - 94.2 = 5.8 points; 15.7708 ms / 257.0333 ms = 6.1 percent of the parity wall.

Candidate-1 plus candidate-2 additivity is UNMEASURED as a combined run. The lever size is UNPRICED and the price sheet is predictions, not measurements. The R79 cross-wheel/cross-session difference of 5.611686 ms is context only and is not divided by the 19.176551 ms scaled-share prediction to claim a realisation ratio. The prediction-only ceiling 19.176551+21.337364=40.513915 ms exceeds the 27.557733 ms gap on fix wheel 6552c32444b5a7a4edced958511af1e9, so the gate is not proven unreachable.

## 4. Per-face evidence rows

Gate statistic is the pooled median of steady reps. Context statistic is the mean over matched positions: for each row, the arithmetic mean of the two processes' steady walls at positions 1-9 (18 values), cold excluded. For the R79 cross-arm pair, the same mean is computed independently for board and attention before the paired delta. The former median of position means is context only and is not a cross-arm counterpart. Steady n is 18 for every complete row; deaths are fixed-build processes and reps.

- mistral-7b: tokens=1079; pooled=272.8041 ms; rate=3,955.2 tok/s; mean over matched positions=273.3605 ms; steady n=18; pooled spread=12.5726 ms; position-mean spread=9.7163 ms; deaths=0/2 processes, 0/20 reps; wheel md5=6552c32444b5a7a4edced958511af1e9; bank=evidence/p13-1218/r72-g5-attempt2/.
- llama31-8b: tokens=1022; pooled=253.9664 ms; rate=4,024.2 tok/s; mean over matched positions=253.8354 ms; steady n=18; pooled spread=10.2805 ms; position-mean spread=7.2148 ms; deaths=0/2 processes, 0/20 reps; wheel md5=6552c32444b5a7a4edced958511af1e9; bank=evidence/p13-1218/r72-g5-attempt2/.
- phi4-mini: tokens=978; pooled=154.7809 ms; rate=6,318.6 tok/s; mean over matched positions=156.3926 ms; steady n=18; pooled spread=17.2273 ms; position-mean spread=14.7162 ms; deaths=0/2 processes, 0/20 reps; wheel md5=6552c32444b5a7a4edced958511af1e9; bank=evidence/p13-1218/r72-g5-attempt2/.
- gemma-4-e4b: tokens=982; pooled=183.8218 ms; rate=5,342.1 tok/s; mean over matched positions=183.7972 ms; steady n=18; pooled spread=3.0420 ms; position-mean spread=2.5371 ms; deaths=0/2 processes, 0/20 reps; wheel md5=6552c32444b5a7a4edced958511af1e9; bank=evidence/p13-1218/r77-attempt1/.
- nemotron-e4b: tokens=982; pooled=183.8761 ms; rate=5,340.6 tok/s; mean over matched positions=193.0884 ms; steady n=18; pooled spread=104.9474 ms; position-mean spread=52.5007 ms; deaths=0/2 processes, 0/20 reps; wheel md5=6552c32444b5a7a4edced958511af1e9; bank=evidence/p13-1218/r77-attempt1/. The 52.5 ms position-mean spread does not change the verdict, which is 37 points clear.
- qwen35-4b: tokens=1005; pooled=262.7835 ms; rate=3,824.4 tok/s; mean over matched positions=262.7878 ms; steady n=18; pooled spread=4.4430 ms; position-mean spread=4.0076 ms; deaths=0/2 processes, 0/20 reps; wheel md5=6552c32444b5a7a4edced958511af1e9; bank=evidence/p13-1218/r77-attempt1/.
- llama32-3b: tokens=1022; pooled=127.2556 ms; rate=8,031.1 tok/s; mean over matched positions=125.6568 ms; steady n=18; pooled spread=7.7910 ms; position-mean spread=7.4381 ms; deaths=0/2 processes, 0/20 reps; wheel md5=6552c32444b5a7a4edced958511af1e9; bank=evidence/p13-1218/r77-attempt1/.

## 5. Route proof table

Steady values are from the fixed candidate; cold reps are excluded.

| model | hits | inserts | evictions | resident_entries | resident_bytes | scratch_pool_bytes | scratch_uses | cache_peak | note |
|---|---|---|---|---|---|---|---|---|---|
| mistral-7b | 0 | 0 | 0 | 0 | 0 | 117440512 | 219 | 8489271296 | over-cap scratch route |
| llama31-8b | 0 | 0 | 0 | 0 | 0 | 117440512 | 219 | 8489271296 | over-cap scratch route |
| phi4-mini | 125 | 0 | 0 | 125 | 6272581632 | 0 | 0 | 6272581632 | counter-verified; NEUTRAL under the lane-derived 5.454 ms band, not the operator +/- 5 percent rule |
| gemma-4-e4b | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | cache counters do not instrument this route on either build |
| nemotron-e4b | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | cache counters do not instrument this route on either build |
| qwen35-4b | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | cache counters do not instrument this route on either build |
| llama32-3b | 191 | 0 | 0 | 191 | 5448400896 | 0 | 0 | 5448400896 | counter-verified; fix inert on this face |

Cold-rep context: mistral-7b and llama31-8b have inserts=138, evictions=138, and scratch_uses=81; phi4-mini has inserts=125; llama32-3b has inserts=191. These cold values are not included in the steady table.

## 6. Memory proof

- mistral-7b: measured peak_after_bytes 15,412,675,584 B to 15,277,097,984 B; cache_peak 8,707,375,104 B to 8,489,271,296 B (-218,103,808 B); resident_entries=0 and resident_bytes=0; scratch_pool_bytes=117,440,512 B and scratch_uses=81 cold to 219 steady per rep; packed model bytes=4,077,395,968 B (G5). The two-rep death is mistral-7b board process 2 (rc=2, complete=false), so a max-to-max comparison is not admissible on this face.
- llama31-8b: both known-good processes ran 10 reps with rc=0; known-good process 1 printed malloc_failures=1 and process 2 printed 0. The fixed processes both printed malloc_failures=0. Per-process peak_after_bytes maxima are known-good 16,539,620,352 B and 16,290,059,200 B, fixed 14,520,094,208 B in both processes. The floor-to-floor reduction is 1,769,964,992 B; the max-to-max reduction is 2,019,526,144 B, or 2.02 GB decimal = 1.88 GiB. The max-to-max figure includes the known-good process-to-process spread of 249,561,152 B. The top-peak known-good process still printed 556,362,752 B of headroom, so headroom-full is a story; the measured crash signal is malloc_failures, with known-good llama31 process 1=1 and mistral board process 2=6 versus fixed 0 in all four processes. The two-rep death is mistral-7b board process 2 (rc=2, complete=false), not a llama31 process. cache_peak 8,707,375,104 B to 8,489,271,296 B (-218,103,808 B); resident_entries=0 and resident_bytes=0; scratch_pool_bytes=117,440,512 B and scratch_uses=81 cold to 219 steady per rep; packed model bytes=4,517,404,672 B (G5).
- phi4-mini: fixed build prints resident_entries=125, resident_bytes=6,272,581,632 B, scratch_uses=0, scratch_pool_bytes=0, with byte-identical cache_peak=6,272,581,632 B to the known-good arm; packed model bytes=4,075,960,320 B (G5). The fix is provably inert on this face: both builds print identical residency and scratch counters.
- gemma-4-e4b, nemotron-e4b, and qwen35-4b: cache counters do not instrument this route on either build. The known-good and fixed raws both print cache_peak=0, hits=0, inserts=0; verified in evidence/p13-1218/r70-board-battery/attempt1/ and evidence/p13-1218/r73b-board-equivalent/attempt1/ (wheels adecf60f and 713b00eb; same-source different-build evidence, not counter proof of the fix).
- llama32-3b: cold inserts=191; steady hits=191, inserts=0, evictions=0, resident_entries=191, resident_bytes=5,448,400,896 B, scratch_pool_bytes=0, scratch_uses=0, cache_peak=5,448,400,896 B (R77; counter-verified and inert on this face).

## 7. Identity digest triples

- mistral-7b: one-token=48af26beb80f0b14; full stream=1f9c64a3064d39df; logits=99f46d9930f80cc168fcdec84eb3962f009c46943a231435cd5d9a5e8fb01a64; board=candidate (G5).
- llama31-8b: one-token=6ae9e4d22c4670b9; full stream=96a3c4857b25f1d2; logits=61910038c4ea78bc9e05665e9793c936b313203746559542e869fbc31362fff5; board=candidate (G5).
- phi4-mini: one-token=3cb65cad26f0a517; full stream=adc48af7fc0a03dc; logits=db90f0326f0b0c001bde9c943805ac8646ecc875015cd7b23486d16c145c2fc4; board=candidate (G5 and R79).
- gemma-4-e4b: one-token=ad57366865126e55 (R77 candidate and board-equivalent); full stream=983936ba9bae06ec; logits=60d21dde88772e34b7df2c608233627166a728e06fd8826bcd02ce3409015fbe; board-equivalent=R73B, candidate R77 output gate disabled, full stream and logits carried from the board-equivalent bank rather than re-measured.
- nemotron-e4b: one-token=ad57366865126e55 (R77 candidate and board-equivalent); full stream=983936ba9bae06ec; logits=c5d04a6cbd603b16c84a72487ccb94503f43eaacbd262d7e972e3c7b7b840ecd; board-equivalent=R73B, candidate R77 output gate disabled, full stream and logits carried from the board-equivalent bank rather than re-measured.
- qwen35-4b: one-token=fde7e47b93799b62 (R77 candidate and board-equivalent); full stream=692de18e769cf318; logits=64507d17e818d1e05ece675e2e32131e77a2b95d5fa235f70d904b8ba7bcf02c; board-equivalent=R73B, candidate R77 output gate disabled, full stream and logits carried from the board-equivalent bank rather than re-measured.
- llama32-3b: one-token=6ae9e4d22c4670b9 (R77 candidate and board-equivalent); full stream=203d43225919e3bd; logits=13ac2147159dddcd74f985e862e83d409b6cf29cc7d0c2fb5be7600f2ac7c278; board-equivalent=R73B, candidate R77 output gate disabled, full stream and logits carried from the board-equivalent bank rather than re-measured.

## 8. Artefact summaries

- evidence/p13-1218/r72-g5-attempt2/: 80 files; raw G5 arms, pair checks, analyzer, and manifests; supports the mistral, llama31, and phi4 improvement, memory, and identity rows; post-scrub active manifest 723942cf5310c032c3375e49bfe01e33 with pre-scrub digests in SCRUB-PRE.md.
- evidence/p13-1218/r77-attempt1/: 62 files; raw fits-face battery, shape control, analyzer, and manifests; supports the four fits-face rows and route counters; post-scrub active manifest c42ccde014b5f6ef327b525bb252949e with pre-scrub digests in SCRUB-PRE.md.
- evidence/p13-1218/r76-zero-card/: 6 files; pricing read and ranked candidates; supports the UNMEASURED additivity statement; post-scrub active manifest 3118ba7566edf479f721f6ad118a92cf.
- evidence/p13-1218/r79-attempt1/: 47 files; R79 build logs, dry runs, four measured arms, state print, analyzer, stop/resume conflict record, and manifests; supports the separate R79 candidate read and its struck speed sentence; post-scrub active manifest 03c2e512d238850c6914a783bcb00c96 with pre-scrub digests in SCRUB-PRE.md.
- evidence/p13-1218/r80-attempt1/: 93 files; two contested R80 sessions, raw attempt-two runs, original overwrite records, corrected session metadata, analyzer, launcher, and manifests; supports no speed sentence; post-scrub active manifest c018a29b7f66da6befde410c03eea478 with pre-scrub digests in SCRUB-PRE.md.
- evidence/p13-1218/r82-zero-card/: 4 files; zero-card source read, price arithmetic, and Cloudy's three-way R82 ruling corrections; supports the registered R83 discriminating test and standing instrument rule; post-scrub active manifest f4ba617319d46320deb5beba071239d0.
- evidence/p13-1218/r84-profiler-mechanism/: 4 files; file-only profiler inventory and mechanism-2 design arithmetic; supports Cloudy's R84 order with no card, build, or rate claim; post-scrub active manifest a59f0915ce98870146024d4c66f6ad56.
- evidence/p13-1218/r83-attempt1/: 32 files; per-run logs, rc files, results JSON, raw outputs, both trace sets, provenance, driver and launcher snapshots, and manifests; supports the R83 record-defect correction; FILE-COUNT.txt records the tip count; post-scrub active manifest cd5f94ea950bb4594a0d6725e24b4dcb.
- evidence/p13-1218/r85-kernel-adjudication/: 5 files; zero-card kernel-family and matmul-rate adjudication; supports the pending R85 read without changing its verdict; post-scrub active manifest b452cbade4933c611d24822f9cfc159e.
- evidence/p13-1218/copes-4170/: 5 files; reproducible zero-card R86 re-analysis, matched-position corrections, R85 provenance stamps, and machine-time ledger; supports Cloudy COPES-CHECK 4170 with no card or build; post-scrub active manifest f3bc317c8b1052a08f8ce037add39f3f.
- evidence/p13-1218/r72-pr/crash-populations.md: per-bank rc-file populations and separate malloc-signal counts; supports the R81 crash correction without the legacy aggregate.
- evidence/p13-1218/r72-pr/r81-file-list-verification.md: per-changed-file git ls-files counts and numstat lists for the R81 correction and restamp commits; supports file-list verification without a prose-only claim.
- evidence/p13-1218/cope-1220j.md: independent audit card for the R81 packet corrections.
- evidence/p13-1218/r78-addendum/: 6 files; identifier triage and the intentional wrap-failure dry case; supports the addendum corrections; post-scrub active manifest b1b1092280cff0132bb32415a589604e.
- evidence/p13-1218/r73b-board-equivalent/: 72 files; board-source-equivalent identity records; supports the labeled board-equivalent triples for the four fits faces; post-scrub active manifest ff04d663fe8ecec422afea57dd1c5834.
- evidence/p13-1218/r73c-paired-session/: 77 files; paired board and rollback records; supports the known-good death disclosure and llama32 identity context; post-scrub active manifest a065de7341fedb29089714bd85db65e5.

- evidence/p13-1218/r87-attempt1/: 44 files; corrected FIX/REFERENCE profiled bank with original artifacts, exact kernel-name table, and machine-time record; supports Cloudy's R87 ruling.
- evidence/p13-1218/r88-zero-card/: 6 files; zero-card attention source read with the per-pass rate correction and lead-only mechanism; supports R88.
- evidence/p13-1218/r89-attempt1/: 35 files; first no-build A/B, R89_PARTIAL, with original metadata preserved.
- evidence/p13-1218/r89-attempt2/: 38 files; corrected no-build A/B, R89_DIGEST_MOVED, shape and profiler gates PASS, no speed sentence, build question OPEN.
- evidence/p13-1218/r92-zero-card/: 6 files; zero-card reference launch-config, WMMA launcher reconciliation, corrected causal-work basis, and register-resident S/P candidate budget; supports R92 with no build, no percentage, and no wall sentence.

R79 is a separate candidate branch and is not a product row in this PR. Cloudy accepted its capability and struck its speed sentence. R80 ended R80_CONTESTED after the permitted repeat, so no R79 or R80 speed sentence enters the improvement table.

## 9A. R91 addendum - COPES-CHECK 4171

- Attention adjudication: OUTCOME_A_MASKED is confirmed; R89 attempt 2 remains NO FASTER EXISTING ATTENTION PATH. On the causal-work basis, WMMA 38.2 ms/pass = 4.92 TFLOP/s versus reference prefill 3.5688 ms/pass = 52.69 TFLOP/s, a 10.7x gap. The 34.63 ms/pass ceiling is against the 27.557733 ms requirement (154.780886 - 127.223153; wheel 6552c32444b5a7a4edced958511af1e9). The 62.447 ms measured-reference comparison remains context. For parity against the frozen pin, 154.780886 - 101.7785 = 53.0024 ms; live-session reference readings of 89.30-111.45 ms are CONTEXT ONLY, and the frozen pin is unchanged. The old 21.95 ms requirement, 41.72 ms/pass fix average, 9.45 ms/pass mixed reference label, and 1.85 full-square flash_opt rate are superseded.
- Coverage replacement: 25,318/26,825 fix rows and 12,784/12,855 reference rows share one queue/stream pair; complete-prefill busy/span is 116.885/124.5 = 93.88 percent. The 154.78 ms wall versus 124.5 ms in-pass span is the conversion limit.
- Scope declaration: the product surface is FOUR files (GATE-CHANGELOG.md, mlx/backend/rocm/flash_attention_wmma.hip, mlx/backend/rocm/quantized/qmm.hip, scripts/line_wrap_check.py). The R98 head 725877f457fa44983845b72357367ebe99271dee had 715 changed files; the pre-R104 head 43d6cea64c9c5253c4add99bfcc01751f3d5805b had 721. The final committed head changed-file count is 950 and the machine record is evidence/p13-1218/r104-copes-4172/final-verification.json. The branch has 0 patch files. Historical scope records remain in evidence/p13-1218/r93-scope.json, r94-scope.json, and r96-r97-scope.json.
- Identifier scan: the class-only register is evidence/p13-1218/r91-identifier-families.txt, the environment-driven scanner is evidence/p13-1218/r93-identifier-scan.py, and results are evidence/p13-1218/r91-identifier-scan.json. Direct actionable occurrences=0; register self-reference direct=0 and constructed=0; constructed counted-not-actionable instances in copes_4170_analyze.py=3 (operator-name, operator-home-path, and guest-models-path classes; 2 unique lines). Expected peer and upstream counts are reported in the JSON without printing a literal pattern set in the register.
- Detector and wrap: the digest-row exemption is exactly 32-64 hex characters + two spaces + a path, nothing wider. Prose wrap fires with rc=1, clean prose and digest rows pass, and the shipped dry case still fails with rc=1. Final PR-body and changed-document wrap hits=0.

## 9B. R94 paired result

- Build and occupancy: candidate head `d4428f7d9473a36ad9015d6aa018ed0bcfb541ca`, wheel MD5 `23039c8fa8777db8ec83763fef442fc0`; launcher requested 32,768 B; measured occupancy current=1/new=2; built VGPR current=159/candidate=164.
- Paired session: four profiled phi4-mini runs alternated current/candidate in one 23 s session, with ten steady reps per arm. All profiler gates passed. Attention GPU time is banked by kernel name in `evidence/p13-1218/r94-attempt1/r94-results.json`; no wall subtraction or speed claim is made.
- Semantics record: every executed R94 arm was profiled and produced logits digest `4ffaaad456bacc7412b603ab74b53b566fb1c9577661f53b483bbb919a3b53c7`, not the banked `db90f0326f0b0c001bde9c943805ac8646ecc875015cd7b23486d16c145c2fc4`. COPES-CHECK 4172 demotes the class to `R94_UNJUDGED`; there is no unprofiled leg or control, and the candidate is bit-identical to current is UNPROVEN. No speed claim, merge, decode, answer-key, vLLM, or anchor change.
- Identifier triage: true constructed identifiers=15 lines in 15 files; concatenation false positives=20 nested home-path lines in 19 files; counted-not-actionable=3 instances in 2 lines. Evidence: `evidence/p13-1218/r94-identifier-triage.json`.
- Raw bank and scope: `evidence/p13-1218/r94-attempt1/` and `evidence/p13-1218/r94-scope.json`.
- R95 packet: `evidence/p13-1218/r95-zero-card/` (7 files); zero-card kernel-schedule comparison with the uncertain-ceiling clause, four required items, raw-versus-banked arithmetic, and the COPES-CHECK 4172 addendum.
- R96 packet: `evidence/p13-1218/r96-control/` (11 files); identity-basis control rule, accepted-execution correction, unknown R94 build duration, rebuild stamp entrypoint, and preserved pre-R96 originals.
- R97 packet: `evidence/p13-1218/r97-matrix-parity/` (16 files); matrix-parity population corrections, preserved pre-R97 cells, and wrap-detector record.
- Current scope: `evidence/p13-1218/r96-r97-scope.json`; historical R94 scope remains in `evidence/p13-1218/r94-scope.json`.

## 9C. R97 matrix parity correction

- Population correction: the former ours 67.72 versus reference 66.01 level line compared mixed populations. The reference total is 60.7487212 ms prefill `mul_mat_q` plus 5.2581838 ms one-token decode `mul_mat_vec_q` = 66.006905 ms mixed.
- Like-for-like prefill matrix work: Cloudy's ruling range is ours ~66.5-67.4 ms versus reference 60.7487 ms, so we are approximately 6-7 ms slower, not level. The tracked R87 re-read is 67.722449417 ms versus 60.748721200 ms. Raw exact-kernel rows are unchanged; prior derived cells are preserved in `evidence/p13-1218/r97-matrix-parity/pre-r97/`.

## 9D. R95 zero-card schedule comparison

- Ceiling is uncertain. Per-tile matrix-core instruction counts are comparable at 128 WMMA ops per stage, but total scheduled work is not; the 5.30 versus 52.69 TFLOP/s gap is scheduling, pipelining, and mask/tile decomposition, not a proven instruction-count ceiling.
- The paper records tile shapes, four-warp/128-thread blocks, fragment layouts, both matrix-core stages, softmax reductions, and fragment output paths at file:line. It also records the single structural candidate: register-resident S/P fragments replacing the global-scratch S store and scalar P conversion round trip.
- Raw scheduled arithmetic and the banked causal-work ruler are kept separate. The reference mask-scan condition is false for the 978-token, one-sequence, no-`kv_rows` launch, so its full-square schedule is counted; ours uses causal block skipping. The discriminating test is a register-resident S/P candidate below 28.24 ms/pass with a bit-exact unprofiled gate. Budget is zero card minutes for the paper and five card minutes if ordered. COPES-CHECK 4172 un-parks attention; R103 is the ordered register-resident test and returned `R103_ATTENTION_BAR_NOT_MET`.
- Evidence: `evidence/p13-1218/r95-zero-card/`.

## 9E. R96 identity-basis and build-record corrections

- COPES-CHECK 4172 demotes R94 to `R94_UNJUDGED` and supersedes the earlier accepted-on-execution label. All four executed arms were profiled, so the bank has no unprofiled leg or unchanged-code control. The temporary-copy replay returns `R94_CONTROL_GATE_ABSENT`; the executed originals and the addendum beside them are authoritative.
- R94 build duration is `UNKNOWN`, not zero. The 23 s session is not a build duration. Every rebuild now has `evidence/p13-1218/r94_build.sh`, which writes `build.env` with START, DONE, elapsed time, head, and the resulting `libmlx.so` MD5.
- Evidence: `evidence/p13-1218/r96-control/` and the preserved `pre-r96/` originals.

## 9F. COPES-CHECK 4172 / R104 corrections

- R94 is `R94_UNJUDGED`; the executed bank has four profiled arms and no unprofiled control. The replay and addendum are at `evidence/p13-1218/r104-copes-4172/r94-replay/` and `evidence/p13-1218/r94-attempt1/COPES-4172-ADDENDUM.md`.
- The invented C10 20 percent bar is DELISTED. The candidate is bit-identical to current is UNPROVEN; the exact unprofiled and profiled artifact digests are quoted in `evidence/p13-1218/r104-copes-4172/copes-4172-corrections.json`.
- Attention is UN-PARKED. Reference prefill attention is 9.3994 ms/pass, the rate pair is 5.33 versus 20.01 TFLOP/s (3.76x), and the ceiling is 28.8 ms/pass. R103 returned `R103_ATTENTION_BAR_NOT_MET` at 34.953217 ms/pass against the 28.24 ms/pass bar.
- The clean matrix correction is unpack 3.5218 ms/pass, matrix-side total 70.53 versus 60.75 ms/pass, gap 9.78 ms/pass, and copy/staging gap 5.7143 ms/pass. The old unpack figures and the 12.49 ms inventory are withdrawn.
- The 40 microsecond and 1.4 ms traffic bounds are STRUCK unless derived in a file. R94, R95, and R99 corrections ride in addenda beside their executed originals.
- R98 is banked at 725877f457fa44983845b72357367ebe99271dee. R99 is banked at 43d6cea64c9c5253c4add99bfcc01751f3d5805b with packet `evidence/p13-1218/r99-matrix-clean-basis/`.
- R100 is `R100_INERT_ON_THIS_PATH`; R101 is the zero-card host-tail paper; R102 is `R102_BOARD_CARRIES`; R103 is `R103_ATTENTION_BAR_NOT_MET`. Packets are under `evidence/p13-1218/r100-layout-fused/`, `r101-host-tail/`, `r102-shipped-grade/`, and `r103-register-attention/`.
- Full correction record: `evidence/p13-1218/r104-copes-4172/terminal.md` and `copes-4172-corrections.json`.

## 9G. COPES-CHECK 4173 / R106-R107

- R106 candidate head `f08ed68a1a5b830ac156e1e52062e0af13ca5573` resolved on origin and the bare mirror before the run. The first build timed out at 120 s with rc=8; the retry built wheel `d0cb27a746cc9829dc43c5a9030bb92a` in 76 s. The built artifact printed `dynamic_smem=49152 B`, `global_scratch=0 B`, `state_lds=16384 B`, and `score_store=lds`.
- All four R106 arms returned rc=0 and printed SESSION-DONE. Unprofiled identity passed. Candidate attention is 41.095059 ms/pass against the 30.0 ms/pass bar; the same record prints `ceiling=38.2 - 9.4 = 28.8 ms/pass`. Status is `R106_ATTENTION_BAR_NOT_MET`; total card time is 221 s. Evidence: `evidence/p13-1218/r106-register-resident/`.
- R107 relabels R100 as `PREDICTION_REFUTED_MECHANISM_PRESENCE_UNPROVEN`. Copies/staging remains 6.241937 versus 6.247889 ms/pass over an identical 290 launches/pass, with matrix +0.850841 ms/pass. Commit `51aa44ef6e071c60ea73db082cb4640bb6f7be1f` is missing locally and has zero matching refs on origin and the mirror; candidate source is unbanked and no arm printed the flag at call time. Rule: a candidate commit that resolves at no ref is not a candidate, it is a chat line. Evidence: `evidence/p13-1218/r107-candidate-defect/` and `evidence/p13-1218/r100-layout-fused/COPES-4173-ADDENDUM.md`.
- R106 ruling addendum (merge table unchanged): Cloudy accepted a clean negative and ruled REGRESSION. The correct label is `LDS_SCORE_STORE_RELOCATION_NOT_REGISTER_RESIDENT`; commit `f08ed68a1a5b830ac156e1e52062e0af13ca5573`, wheel `d0cb27a746cc9829dc43c5a9030bb92a`, requested smem 49152 B, VGPR 160 vs 168. Attention is 34.350711 -> 41.095059 ms/pass, class delta +19.6 percent slower; wall delta is 2.29 ms. The proper register-resident rewrite remains a zero-card, benefit-unproven page at `evidence/p13-1218/register-resident-zero-card/`; no build, decode, answer-key, anchor, or vLLM change. Evidence: `evidence/p13-1218/r106-ruling/`.

## 9. Check lines

- Open PR count at live API read: 1 (PR #14; GitHub API).
- Leak check: direct actionable hit count=0 at the final tip; the machine count record is `evidence/p13-1218/r91-identifier-scan.json` and the final verification record is `evidence/p13-1218/r104-copes-4172/final-verification.json`. No literal pattern set is reproduced in this public body.
- Wrap check: the active changed-document scan passes at the final head; exact document and hit counts are in `evidence/p13-1218/r104-copes-4172/final-verification.json`. The digest-row exemption is exactly 32-64 hex characters + two spaces + a path, and the intentional hand-wrapped dry case still fails with 1 expected hit in `evidence/p13-1218/r78-addendum/`.
- Format gate: `pre-commit run --all-files` passed at the final working tree; the raw hook output is preserved in `evidence/p13-1218/r104-copes-4172/final-verification.json`.
- Live CI: PR #14 remains open and merge is withheld. The exact final-head check-run verdict and commit are reported in the delivery terminal; no earlier-head result is presented as the final verdict.
- R80/R81/R82/R83/R84/R85/COPES-CHECK 4170 status: R80 is CONTESTED twice with no speed sentence or third attempt; R86 is a POST-HOC zero-card re-analysis that preserves that verdict and publishes both required gain bases. All eight R81 packet corrections are applied and file-list verification is banked; R82 is banked as a zero-card source read with Cloudy's ruling corrections and no build or GPU run. R83 is VOID as a discriminator and accepted as one negative; its 32-file raw attempt directory is now banked. R84 is banked as a zero-card file-only profiler and mechanism-2 read with no card, build, PR, decode, answer-key, or vLLM change. R85 provenance stamps are banked for Cloudy's pending read. COPES-CHECK 4170 corrections are file-only. R87/R88/R89 are banked as described above. PR #14 is open on base gdn-fused; merge remains withheld until every face is at or above 80 percent prefill, then cope check go. R92 is a zero-card paper read with no build; R93 applies the PR-body and identifier-register corrections on the same branch.
- R94/R95/R96/R97/R100/R101/R102/R103/R104 status: R94 is UNJUDGED and R95 is demoted under COPES-CHECK 4172; the C10 bar is delisted and attention is un-parked. R96 retains the rebuild START/DONE and .so MD5 record. R97 retains the matrix-parity population correction. R100 is INERT_ON_THIS_PATH, R101 is a zero-card host-tail paper, R102 is BOARD_CARRIES, R103 is ATTENTION_BAR_NOT_MET, and R104 is the file-only correction bank at `evidence/p13-1218/r104-copes-4172/`.
- Card time: R77 ran 10 measured arms plus 5 dry preflight arms from 2026-12-20T07:15:44Z to 2026-12-20T07:16:42Z; the 58 s session window and logged elapsed field agree. R79 build windows were 7 s and 179 s. Its board session ran 2026-12-20T07:38:04Z to 2026-12-20T07:38:24Z with 2 measured arms: the OS window is 20 s while the logged timed-loop elapsed field is 220 s. The candidate-only resume ran 2026-12-20T07:38:49Z to 2026-12-20T07:39:01Z with 2 measured arms: the OS window is 12 s while the logged timed-loop elapsed field is 257 s. R80 attempt 1 ran 2026-12-20T08:01:34Z to 2026-12-20T08:02:40Z with 12 measured arms and attempt 2 ran 2026-12-20T08:02:40Z to 2026-12-20T08:03:46Z with 12 measured arms; each has a 66 s session window and machine_time_s=66, totaling 132 s, with conflict=0. Both R80 sessions are CONTESTED and no speed sentence is approved. R83 ran 2026-12-20T08:26:40Z to 2026-12-20T08:27:02Z with 2 measured arms and 2 dry arms; its 22 s session window and machine_time_s=22 agree, and the launcher-head-mismatch abort is preserved separately. R82 is a zero-card source read with no build or GPU run. The full per-session ledger is in evidence/p13-1218/copes-4170/.

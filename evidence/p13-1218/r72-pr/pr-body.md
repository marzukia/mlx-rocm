## 1. What this change does

The two biggest models ran out of memory and died part-way through a run. The fix stops holding a full-width copy of the compressed weights in memory and instead unpacks each weight block into one small reused buffer. The smaller models that already fit are untouched, and the change proves that by switching itself off for them.

## 2. Operator gate line

Operator msgId 1584104826504085579, verbatim: "80% is solely for this pr, not the end goal" and "If everything has hit 80% prefill send me the pr".

End-goal msgId 1584079288196407328, verbatim: "You don't need to compare against the reference, you need to beat the reference. Compare to the reference for context but the goal is to beat it".

## 3. Improvement table

| model | reference wall ms (frozen rate; run tokens) | token pair (run/pin) | known-good build wall ms (run tokens) | fixed build wall ms (run tokens) | percent of reference (run-token rate) | verdict at the 80 gate | verdict against parity | crashes known-good over processes | crashes fixed over processes |
|---|---|---|---|---|---|---|---|---|---|
| mistral-7b | 257.0333 (frozen rate 4,197.9 tok/s) | 1079/1077 | 326.5870 (G5; single survivor) | 272.8041 (G5) | 94.2% (G5) | MET | DOES-NOT-BEAT | 1/2 (G5; process 2 NO_BOARD_BASELINE) | 0/2 (G5) |
| llama31-8b | 354.8981 (frozen rate 2,879.7 tok/s) | 1022/1021 | 276.9776 (G5) | 253.9664 (G5) | 139.7% (G5) | MET | BEATS | 0/2 (G5) | 0/2 (G5) |
| phi4-mini | 101.7785 (frozen rate 9,609.1 tok/s) | 978/978 | 154.5657 (G5) | 154.7809 (G5) | 65.8% (G5) | NOT_MET | DOES-NOT-BEAT | 0/2 (G5) | 0/2 (G5) |
| gemma-4-e4b | 251.2923 (frozen rate 3,907.8 tok/s) | 982/982 | no row (R77 candidate-only fits battery) | 183.8218 (R77) | 136.70% (R77) | MET | BEATS | no row (R77) | 0/2 (R77) |
| nemotron-e4b | 216.5762 (frozen rate 4,534.2 tok/s) | 982/982 | no row (R77 candidate-only fits battery) | 183.8761 (R77) | 117.78% (R77) | MET | BEATS | no row (R77) | 0/2 (R77) |
| qwen35-4b | 253.2634 (frozen rate 3,968.2 tok/s) | 1005/1005 | no row (R77 candidate-only fits battery) | 262.7835 (R77) | 96.38% (R77) | MET | DOES-NOT-BEAT | no row (R77) | 0/2 (R77) |
| llama32-3b | 120.9668 (frozen rate 8,448.6 tok/s) | 1022/1021 | no row (R77 candidate-only fits battery) | 127.2556 (R77) | 95.06% (R77) | MET | DOES-NOT-BEAT | no row (R77) | 0/2 (R77) |

After R77, six faces MET at 80 percent on the fixed build; phi4-mini is NOT_MET at 65.8 percent, 27.5577 ms short of the 127.22315 ms line. The paired-baseline statement is limited to mistral-7b, llama31-8b, and phi4-mini, which have paired rows in the G5 bank. Gemma-4-e4b, nemotron-e4b, qwen35-4b, and llama32-3b are pin-graded only because R77 ran no known-good arms for those faces.

Mistral correction: 272.8041 ms at 1079 tokens = 3,955.2 tok/s against the frozen 4,197.9 = 94.2 percent; parity shortfall = 100 - 94.2 = 5.8 points; 15.7708 ms / 257.0333 ms = 6.1 percent of the parity wall.

Candidate-1 plus candidate-2 additivity is UNMEASURED as a combined run. The banked candidate-1 cross-build context is 5.611686 ms, replacing the 19.176551 ms prediction; the 1+2 stack re-prices to 17.801-26.949 ms and no longer reaches the 27.557747 ms gap. The earlier 31.4-40.5 ms sum is arithmetic on separately priced items, not a measured combined saving (R76, R79, R81).

## 4. Per-face evidence rows

Gate statistic is the pooled median of steady reps. Context statistic is the median of matched-position means over two in-session processes, cold excluded, positions 1-9. Steady n is 18 for every complete row; deaths are fixed-build processes and reps.

- mistral-7b: tokens=1079; pooled=272.8041 ms; rate=3,955.2 tok/s; matched-position mean median=272.2390 ms; steady n=18; pooled spread=12.5726 ms; matched spread=9.7163 ms; deaths=0/2 processes, 0/20 reps; wheel md5=6552c32444b5a7a4edced958511af1e9; bank=evidence/p13-1218/r72-g5-attempt2/.
- llama31-8b: tokens=1022; pooled=253.9664 ms; rate=4,024.2 tok/s; matched-position mean median=255.0065 ms; steady n=18; pooled spread=10.2805 ms; matched spread=7.2148 ms; deaths=0/2 processes, 0/20 reps; wheel md5=6552c32444b5a7a4edced958511af1e9; bank=evidence/p13-1218/r72-g5-attempt2/.
- phi4-mini: tokens=978; pooled=154.7809 ms; rate=6,318.6 tok/s; matched-position mean median=156.0452 ms; steady n=18; pooled spread=17.2273 ms; matched spread=14.7162 ms; deaths=0/2 processes, 0/20 reps; wheel md5=6552c32444b5a7a4edced958511af1e9; bank=evidence/p13-1218/r72-g5-attempt2/.
- gemma-4-e4b: tokens=982; pooled=183.8218 ms; rate=5,342.1 tok/s; matched-position mean median=183.5072 ms; steady n=18; pooled spread=3.0420 ms; matched spread=2.5371 ms; deaths=0/2 processes, 0/20 reps; wheel md5=6552c32444b5a7a4edced958511af1e9; bank=evidence/p13-1218/r77-attempt1/.
- nemotron-e4b: tokens=982; pooled=183.8761 ms; rate=5,340.6 tok/s; matched-position mean median=184.0818 ms; steady n=18; pooled spread=104.9474 ms; matched spread=52.5007 ms; deaths=0/2 processes, 0/20 reps; wheel md5=6552c32444b5a7a4edced958511af1e9; bank=evidence/p13-1218/r77-attempt1/. The 52.5 ms matched spread does not change the verdict, which is 37 points clear.
- qwen35-4b: tokens=1005; pooled=262.7835 ms; rate=3,824.4 tok/s; matched-position mean median=262.5385 ms; steady n=18; pooled spread=4.4430 ms; matched spread=4.0076 ms; deaths=0/2 processes, 0/20 reps; wheel md5=6552c32444b5a7a4edced958511af1e9; bank=evidence/p13-1218/r77-attempt1/.
- llama32-3b: tokens=1022; pooled=127.2556 ms; rate=8,031.1 tok/s; matched-position mean median=127.4285 ms; steady n=18; pooled spread=7.7910 ms; matched spread=7.4381 ms; deaths=0/2 processes, 0/20 reps; wheel md5=6552c32444b5a7a4edced958511af1e9; bank=evidence/p13-1218/r77-attempt1/.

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
- evidence/p13-1218/r79-attempt1/: 47 files; R79 build logs, dry runs, four measured arms, state print, analyzer, stop/resume conflict record, and manifests; supports the separate R79 candidate read and its struck speed sentence; post-scrub active manifest 3b398b8b1488e26fa638acc01ef450cc with pre-scrub digests in SCRUB-PRE.md.
- evidence/p13-1218/r80-attempt1/: 93 files; two contested R80 sessions, raw attempt-two runs, original overwrite records, corrected session metadata, analyzer, launcher, and manifests; supports no speed sentence; post-scrub active manifest c018a29b7f66da6befde410c03eea478 with pre-scrub digests in SCRUB-PRE.md.
- evidence/p13-1218/r82-zero-card/: 4 files; zero-card source read, price arithmetic, and Cloudy's three-way R82 ruling corrections; supports the registered R83 discriminating test and standing instrument rule; post-scrub active manifest f4ba617319d46320deb5beba071239d0.
- evidence/p13-1218/r84-profiler-mechanism/: 4 files; file-only profiler inventory and mechanism-2 design arithmetic; supports Cloudy's R84 order with no card, build, or rate claim; post-scrub active manifest a59f0915ce98870146024d4c66f6ad56.
- evidence/p13-1218/r72-pr/crash-populations.md: per-bank rc-file populations and separate malloc-signal counts; supports the R81 crash correction without the legacy aggregate.
- evidence/p13-1218/r72-pr/r81-file-list-verification.md: per-changed-file git ls-files counts and numstat lists for the R81 correction and restamp commits; supports file-list verification without a prose-only claim.
- evidence/p13-1218/cope-1220j.md: independent audit card for the R81 packet corrections.
- evidence/p13-1218/r78-addendum/: 6 files; identifier triage and the intentional wrap-failure dry case; supports the addendum corrections; post-scrub active manifest b1b1092280cff0132bb32415a589604e.
- evidence/p13-1218/r73b-board-equivalent/: 72 files; board-source-equivalent identity records; supports the labeled board-equivalent triples for the four fits faces; post-scrub active manifest ff04d663fe8ecec422afea57dd1c5834.
- evidence/p13-1218/r73c-paired-session/: 77 files; paired board and rollback records; supports the known-good death disclosure and llama32 identity context; post-scrub active manifest a065de7341fedb29089714bd85db65e5.

R79 is a separate candidate branch and is not a product row in this PR. Cloudy accepted its capability and struck its speed sentence. R80 ended R80_CONTESTED after the permitted repeat, so no R79 or R80 speed sentence enters the improvement table.

## 9. Check lines

- Open PR count at packet preparation: 0 (GitHub API).
- Leak counts: tree hostnames=0, tailnet=0, operator=0, guest=0, personal-domain=0, box-name lane=0, box-name upstream=1; diff hostnames=0, tailnet=0, operator=0, guest=0, personal-domain=0, box-name=0; commit messages hostnames=0, tailnet=0, operator=0, guest=0, personal-domain=0, box-name=0. Counts only; no pattern list is reproduced here.
- Wrap count: 0 hits in the PR body and changed markdown documents. The intentional hand-wrapped dry case fails with 1 expected hit in evidence/p13-1218/r78-addendum/.
- Format gate at ae51cb4ea3e96e516b50a6839d405d10bea2a62c: `pre-commit run --all-files` returned PASS; `check yaml...............................................................Passed`, `clang-format.............................................................Passed`, `black....................................................................Passed`, `isort....................................................................Passed`, and `cmake-format.............................................................Passed`. The earlier legacy failure and the formatter fix round are preserved in the commit history.
- CI status at packet preparation: no pull request is open. CI runs at pull-request open; checks must be green before merge.
- R80/R81/R82/R83/R84 status: R80 is CONTESTED twice with no speed sentence or third attempt; all eight R81 packet corrections are applied and file-list verification is banked; R82 is banked as a zero-card source read with Cloudy's ruling corrections and no build or GPU run. R83 is VOID as a discriminator and accepted as one negative; its knob route is closed. R84 is banked as a zero-card file-only profiler and mechanism-2 read with no card, build, PR, decode, answer-key, or vLLM change. The PR remains closed.
- Card time: R77 measured 10 processes with 10 reps per process and cold excluded, session 2026-12-20T07:15:44Z to 2026-12-20T07:16:42Z (58 s). R79 measured 4 processes with 10 reps per process and cold excluded; the resumed candidate session OS stamps are 2026-12-20T07:38:49Z to 2026-12-20T07:39:01Z (12 s by stamps), while the recorded elapsed field is 257 s. Machine time is the larger, 257 s; the conflict is recorded. R79 build ran 2026-12-20T07:34:44Z to 2026-12-20T07:37:43Z (179 s). R80 attempt 1 ran 2026-12-20T08:01:34Z to 2026-12-20T08:02:40Z (66 s) and attempt 2 ran 2026-12-20T08:02:40Z to 2026-12-20T08:03:46Z (66 s); OS, shell, and machine time agree with conflict=0, totaling 132 s. Both sessions are CONTESTED and no speed sentence is approved. R82 is a zero-card source read with no build or GPU run.

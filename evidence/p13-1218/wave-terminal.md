# P13.2b wave terminal - 2026-12-19

## Ran

- Decode-a2 completed all seven faces in 564 seconds with rc=0 and was accepted by Cloudy as a second-session reproduction; its tracked bank is f1232d6.
- r31a was a file-only source read and correction. Cloudy ruled its prediction circular; both band edges are recorded as UNPREDICTED BY THE CONSTANTS.
- r31b completed seven new arms and 42 measured reps in three rotated rounds with rc=0. Its steady N=978 warmup gate passes at -2.673731 ms, its output pin matches, and its read is UNNAMED with transitions 380->400 and 490->610. The bank is included at f00a385.
- r32 completed N=420, N=500, and N=978 with six measured reps per arm in three rotated rounds with rc=0. Its same-session N=978 median is 157.215001 ms, +1.994501 ms from the frozen reference and inside the 5.45 ms gate. The original BAND_CLAIM_DROPPED label is superseded by Cloudy's 11:47Z read: INVERSION CONFIRMED IN ONE PROCESS, with the anomaly at the 978 shape. The bank is r32a1.
- R36a was a no-card source read and a subsequent bank-consistency correction. The earlier T=128 mechanism claim is superseded by UNNAMED; the tracked banks show N=122, 244, and 978 warm and N=420, 489, and 500 cold. The corrected prediction and four-arm path gate are committed in `briefs/r36a.md` before R33.

- R35a attempt 6 passed at 12:45:14Z. Arms N=420, N=500, and N=978 returned rc=0; the N=978 face measured 101.61 ms and 9625.036905816356 tok/s against the frozen 101.778 ms and 9609.1 tok/s gate. The anchor gate passed within plus or minus 5%. Attempts r35aa1 through r35aa5 remain preserved on <BOX>; the later abort was traced to tmpfs disk quota, and attempt 6 disabled core dumps and used root-filesystem TMPDIR. No anchor change or percentage claim was made.
- Amended R33 attempt 1 passed its measurement and coverage gates but failed finalization with rc=2 because three residual host paths remained. Attempt 2 started at 12:51:32Z and returned rc=0 with finalization rc=0. It produced 58,319 CSV rows and 45,405 selected kernel rows; coverage was 0.8984842994394786, inside the 85-100% gate. Status was PARTITION. Medians were N=978 164.6802405 ms PATH_WARM, N=610 113.4193255 ms PATH_WARM, N=420 266.942618 ms PATH_COLD, and N=366 242.0305485 ms PATH_COLD. Both attempt directories are preserved.
- R37 attempt 1 started at 12:53:07Z and stopped at 12:53:48Z. The probe segfaulted with rc=139 during output-gate collection after all 32 measured reps; probe.json was absent, the analyzer returned INSTRUMENT_VOID, and the runner returned rc=1. Cloudy accepted it as VOID at 13:0xZ. The failed terminal and all raw files are preserved. No R37 result or causal read is claimed, and no second R37 run was started without operator approval.
- Cloudy's 13:0xZ acceptance records the reference token counts explicitly: r35aa1 N=978 processed 978 tokens at 101.36 ms, N=500 processed 500 at 57.59 ms, and the later N=420 log timing was 9 tokens at 12.30 ms. R35b supplies the clean 420-token reference correction. Cloudy also accepted the R33 partition as in band and narrowed the mechanism to what selects the kernel by shape.
- R35b probe bank: r35b38a2 has N=420 rc=0 with exactly 420 processed tokens, 54.14 ms, and 7757.665312153676 tok/s; the combined runner returned rc=1 after the R38 warm-path failure. The separate r35b38a3 repetition measured 51.52 ms with combined runner rc=0 and remains preserved as a different attempt. Prompt file and application-ID hash scopes are recorded in `r35b-provenance.md`.
- Cloudy's 13:2xZ re-issued ruling accepts R38 attempt 3 within one shape, one prompt, one wheel, and n=1 per arm. Cold N=978 had hits=0 and inserts=125; warm had hits=125 and inserts=0; token streams and logits matched. R38c attempts 1 and 2 remain struck because N=420 has zero dequant-cache and pin counters. Their per-rep environment provenance is in `r38ca2/per-rep-env.json`.
- Reference correction: Cloudy designates r35aa6 runner rc=0 as the accepted single-method session: N=420 60.55 ms, N=500 58.19 ms, and N=978 101.61 ms. The accepted pair is ours r33a2 runner rc=0 at 266.94 ms over reference r35aa6 runner rc=0 at 60.55 ms, which Cloudy computes as 4.41x and 22.7% of the reference rate. Cloudy also records a small short-prompt inversion of 4.06% between N=420 and N=500 in that session, not a 2x defect; the defect is SIZE.
- R39c file-only join passed with 45,405 of 45,405 expected rows: N=978 Cijk 750 launches and 422.115012 GPU-ms; N=610 Cijk 750 and 271.283547; N=420 qmm_wmma_dense_kernel 750 and 1245.05613; N=366 qmm_wmma_dense_kernel 750 and 1109.040795. Attribution is MEASURED_KERNEL_PARTITION with warm_both_families=false. R38 a3 traces are absent. Cloudy's latest ruling accepts this join and records that the earlier 143.43-versus-94.90 ms mismatch was a cross-token-count comparison, not a contradiction.
- R40 is ENGINE CHANGE REQUIRED. The smallest route is a C++ change to `kQmmPrefillChoiceMap` at `qmm.hip:3591` or `qmm_prefill_use_wmma` at lines 3845-3890. The predicted N=420 warm-path wall is 86.95309221195652 ms per rep from r33a2 runner rc=0 inputs. Cloudy's amendment grades acceptance on unprofiled reading-board walls at N=420 in the same mode as the accepted cold figure: PASS at or below 120 ms, FAIL above 180 ms, and report between bands for Cloudy's ruling. Full token-stream and logits equality for routed N=420 versus cold N=420 is required before any speed sentence; a checksum change voids the gain as C13. Cloudy's earlier about-1.7x statement was an estimate; the current derived prediction is about 87 ms versus 267 ms, or 3.1x at that shape. Build remains HELD for the operator. No build or card was started.
- Cloudy's 13:19Z ruling strikes both R38c attempts for the same reason: N=420 never touches the dequant cache or pin, so no second kernel ran. The attempt 2 per-rep environment records are now in `r38ca2/per-rep-env.json`; every record carries threshold and WMMA provenance. R38d is file-only. The source control exists: `MLX_ROCM_QMM_DEQUANT_GEMM=0` skips the dequant block at `qmm.hip:486-496` and `:4122-4124`, while `MLX_ROCM_WMMA_QMM=0` disables WMMA at `:4029-4053`, leaving the QMV route at `:4422`. Pin-off and cache-cap-zero alone are not sufficient controls. The recorded prediction is that pinned dense N=978 will be faster and checksums will match if the kernels share arithmetic; no R38d GPU run was started.

## Did not run

- Decode work and all other rounds remain parked. R37 remains VOID as executed. R38 attempt 3 is accepted within its stated scope; both R38c attempts failed the strict warm-path gate. R39c and R40 are file-only, R38d is a file-only control read, and R39b remains queued pending Cloudy's and the operator's GO. No further GPU job was started after the fix round.
- No PR, merge, anchor change, or engine change was made by this wave. R40 requires an operator decision before the C++ change; R38c's precision-substitution read is unsupported by its own counters and is not a win claim.

## Decode-a2 provenance

- Creating ruling: Cloudy's 11:14Z `ORDER r30c - DECODE BATTERY, confirmed GO, runs after r30b in the same session chain: 720 s hard stop`.
- Timing correction: the earlier 324-second statement is retracted. Raw DECODE-START 11:24:07 and DECODE-FACES-DONE 11:33:31 give 564 seconds.
- Contamination: neither r31b nor r32 is marked contaminated; each carries its own passing anchor gate.

## File-only items and CSV provenance

- Completed: the 63.0 -> 65.6% sweep and 14.4-point shortfall correction are recorded in `briefs/cope-1219-file-only.md` and `GATE-CHANGELOG.md`.
- Completed: the dense-share configuration label distinguishes pin=0 dense arms from the default-pin layer fit in `briefs/cope-1219-file-only.md`.
- Completed: card job provenance and the exact header/run-record commands are recorded in `briefs/cope-1219-file-only.md`.
- Completed: Cloudy's 11:39Z reproduction, circular-prediction, timing-correction, and card-freeze rows are in `GATE-CHANGELOG.md`.
- Completed: the r32 terminal now carries Cloudy's 11:47Z read and separate doer/cloudy ratio provenance. The doer all-six inputs are N=420 266.151892 ms and N=978 157.215001 ms; Cloudy's selected-rep inputs are 266.030 ms and 157.215 ms. Raw `analysis.json` is unchanged.
- Completed: the accepted-set row names all six members and sources: 152.378 (`lpx23a4b/our.log:1273`), 154.119 (`lpx23a4/our.log:1273`), 154.631 (`r24a1/plain.log:1281`), 155.810 (`lpx22a3/lpx22_phi4-mini.log:1272`), 156.367 (`r28a1/arm_C.log:1529`), and 157.832 (`r28a1/arm_A.log:1529`); median 155.2205 ms and scatter 5.454 ms. LLAMA31 127.8% is labelled `churn_state_label=True`.
- CSV provenance: the preserved 19,815-row file is the real Round 24 phi4-mini 978-token profile arm, not the zero-work trial. Its session is R24-START 08:28:29 through R24-DONE 08:28:42; the offline correction selects 17,040 kernel rows. This is a different wheel-state session from tonight's banks, so it is shape context only and never a graded denominator.
- Completed: Cloudy's 11:58Z R36a defect corrections, four-arm R33 amendment, and R37 pre-registration are recorded in `briefs/r36a.md`, `briefs/r33.md`, and `briefs/r37.md`.
- Completed: Cloudy's 12:10Z R35a anchor gate, six-minute cap, and revised four-shape R37 protocol are recorded in `briefs/r35a.md`, `briefs/r33.md`, and `briefs/r37.md`; the arbitrary `420` knob value is removed.
- Completed: Cloudy's 12:52Z ruling confirmed the authorization chain complete using operator line 1583824234499809385 and the approved R37 knob-on value 2048. R35a and amended R33 ran; R37 stopped at its named segfault gate.
- Completed: Cloudy's 13:0xZ ruling accepted R35a/R33 and R37-as-void, registered R35b and R38, and set the combined 180-second cap. The R38 prerequisite read is recorded in `briefs/r38.md`: `qmm_prefill_use_wmma` at `mlx/backend/rocm/quantized/qmm.hip:3845-3890` selects the nearest shape-map entry within T=128, while the dequant-cache key at lines 832-858 has no M field.
- Completed: Cloudy's 13:11Z ruling accepted R35b, struck R38, ordered strict R38c, and requested R39 file-only review. The R35a per-attempt records are in `r35a-attempt-records.md`; the R35B38A2 digest list is in `r35b38a2-digest-list.md`; R35b prompt provenance is in `r35b-provenance.md`.
- Completed: R39's banked-trace read is in `r39-reference-trace-read.md`. Existing traces are MLX traces or timing logs, not the reference server's kernel composition. A new reference-profiled run requires Cloudy's GO; root-filesystem TMPDIR remains the proven profiler route. R39b remains queued pending Cloudy's and the operator's GO.
- Completed: Cloudy's 13:19Z R38d file-only control read is in `r38d-control-read.md`, with prediction first and exact source lines. The R38c attempt 2 per-rep environment provenance is in `r38ca2/per-rep-env.json`.
- Completed: Cloudy's 13:2xZ re-issued ruling, arithmetic correction, R40 amendment, and governance rows are recorded in `GATE-CHANGELOG.md` and `r35-r40-governance.md`. R39c join outputs are `r39c-join.json` and `r39c-join.md`; R40 design and amendment are `r40-fix-design.md`. R39b remains queued pending Cloudy's and the operator's GO.

## R41/R41b ordered diagnostic terminal

- Cloudy's 21:32Z control re-specification was executed. The old and ordered pre-31474ba N=978 controls passed their output gates; the corrected 31b6741 N=978 control also passed within the plus-minus-3-percent in-family band. The old routed N=420 arm failed the speed band with bit-exact outputs.
- Cloudy's 21:41Z harness ruling was implemented in commit 70ff5ebf63fc3f860d12f5c9c569b8edd96f700d with probe MD5 028b15d0c7ae70d85161bc50e5701bbb. Both quantification states completed ten reps with rc=0; the routed output gate remains FAIL while measurement completion is true.
- Direct N=420 logits comparison measured max_abs 0.18477249145507812, mean_abs 0.028573789085548727, and fraction_abs_gt_1e-3 0.9844949616122841, so the pre-registered read is SHAPE_ROUTE_CHANGED_MATH. No speed claim is made from the output-gate-failed arm.
- Both 128-token divergence generations completed with rc=0, but the streams diverge at position 15: cold token 2413 versus routed token 41881. The result is DIVERGENCE_OBSERVED. The multi-length board remains held pending Cloudy's ruling.
- The algorithm-by-M read and prediction are in `r41-algorithm-read.md`; build, harness, baseline-conflict, per-rep, and manifest records are banked under `evidence/p13-1218/r41*`.

## Final verification

- Top manifest: doer-verified 1288 entries, 1288 OK, 0 failed, 0 absent; cloudy-verified not claimed for this wave.
- Tree leak scope: doer-verified 0 operator-six hits and 0 broad-home hits across 3430 tracked and unignored files; cloudy-verified not claimed.
- R41/R41b leak scope: doer-verified 0 operator-six hits and 0 broad-home hits; cloudy-verified not claimed.
- Decode-a2 leak scope: doer-verified 0 operator-six hits and 0 broad-home hits; cloudy-verified not claimed.
- Preserved attempt banks: r35aa1 through r35aa6, r33a1, r33a2, r37a1, r35b38a1 through r35b38a3, and r38ca1 through r38ca2 have passing internal digest checks, including the per-rep environment record; raw files remain on <BOX>.
- r31b bank: doer-verified 52/52 digest entries OK; cloudy-verified session/content review at f00a385 with md5sum pending; leak scope doer-verified 0/0.
- r32 bank: doer-verified 28/28 digest entries OK; cloudy-verified session/content review at e8af659 with md5sum pending; leak scope doer-verified 0/0.
- Decode-a2 bank: doer-verified 16/16 digest entries OK; cloudy-verified accepted at f1232d6; leak scope doer-verified 0/0.

## R42 CPU arbiter and reference witness terminal

- The saved final and instrumented CPU arbiters completed both arms. The instrumented device stamp is Device(cpu, 0), with DLPack (1, 0) for dequantize and matmul; Python call counts are 413 dequantize and 604 matmul.
- Arm 420 remains F64_RECONSTRUCTION_NOT_SAME_JOB. Arm 978 remains COMPLETE_WITH_MISSING_BANKED_ARTIFACTS because the control and corrected banked logits arrays are absent. No speed claim or multi-length board is made.
- Cloudy R43 strikes Witness-A as a criterion. The earlier REFERENCE_MATCHES_NEITHER_NEW_DEFECT_ITEM label is superseded and does not decide. The raw witnesses, CPU tokenizer decode, run ledger, tools, provenance, and terminals are banked under r42-arbiter and r42-reference.
- The run ledger preserves attempts 1-5, final, and instrumented. Missing START and RC fields are marked NOT_RECORDED; observed total across all arbiter attempts is 461.375587 s.

## R42 final verification

- Top manifest: doer-verified 1347 entries, 1347 OK, 0 failed, 0 absent; cloudy-verified not claimed for this wave.
- Tree leak scope: doer-verified 0 operator-six hits and 0 broad-home hits across 3489 tracked and unignored files; cloudy-verified not claimed.
- R42 arbiter leak scope: doer-verified 0 operator-six hits and 0 broad-home hits; cloudy-verified not claimed.
- R42 reference leak scope: doer-verified 0 operator-six hits and 0 broad-home hits; cloudy-verified not claimed.
- New tracked bank files: 59; the staged git ls-files count closes the bank.


## R43 witness strike and dual-device arbiter

- Cloudy R43 strikes Witness-A as a criterion and strikes the re-tokenize route. The R42 artifacts remain banked but do not decide.
- The R43 GPU f64 instance failed with rc=1 because float64 is unsupported on the GPU. The CPU instance completed with rc=0 and produced a bit-identical reference to the prior CPU bank.
- CPU-reference errors: cold max_abs=0.563380903217876, mean_abs=0.05660729498283299; routed max_abs=0.5803753795362354, mean_abs=0.06546096856297538. Routed mean_abs is 15.640516973699947% higher than cold. The dual-device gate is NOT_EVALUABLE_GPU_INSTANCE_FAILED.
- Source read: WMMA accumulates in float; the dequant/hipBLASLt path has BF16 storage and BF16 data-type hints. No speed claim or multi-length board is made.
- Top manifest: doer-verified 1369 entries, 1369 OK, 0 failed, 0 absent; cloudy-verified not claimed for this wave.
- Tree leak scope: doer-verified 0 operator-six hits and 0 broad-home hits across 3511 tracked and unignored files; cloudy-verified not claimed.
- New tracked R43 files: 20; additional R42 RC placeholders: 2; the staged git ls-files count closes the bank.


## R44 C18 path-gate and R38 register correction

- Cloudy R44 accepted the CPU arbiter and dtype read, pushed e025259 to GitHub origin, and ordered the R38 vacuity correction plus a dequant-disabled C18 test.
- All three successful C18 arms completed with rc=0 in 35 s. The dequant-disabled arm did not reach fused WMMA at 420 or 978: 420 is QMV-only and 978 is PREFILL-SELECT plus QMV. The old 420 arm contains fused WMMA; old and corrected 978 pipe arrays are bit-identical.
- Corrected metrics use arm-specific CPU f64 witnesses. At 420, old fused WMMA versus corrected pipe has max_abs=0.18477249145507812 and mean_abs=0.028573789085548727. At 978, corrected and old pipe have max_abs=0 and mean_abs=0.
- No pre-registered branch is selected. The C18 path gate requires Cloudy's ruling and operator approval for any engine route change. No speed claim or multi-length board is made.
- Top manifest: doer-verified 1414 entries, 1414 OK, 0 failed, 0 absent; cloudy-verified not claimed for this wave.
- Tree leak scope: doer-verified 0 operator-six hits and 0 broad-home hits across 3556 tracked and unignored files; cloudy-verified not claimed.
- New tracked R44 files: 45; the staged git ls-files count closes the bank.


## R45 production selector, M-419 read, and QMV screen

- Cloudy's 22:38Z follow-up accepted the C18 negative result and ordered three diagnostics without an operator tap. The production selector read and M-419 algorithm read are banked under r45-diagnostics.
- Production 978 cold and warm records both use pipe. Cold has hits=0, inserts=125, decide_lines=125 and path_counts pin_first=4 plus pipe=121; warm has hits=125, inserts=0 and path_counts pipe=125. Prediction: the graded 978 board face equals BF16 pipe, not true-quantized arithmetic.
- The M-419 prediction is that 419 can ride the same dequant/pipe family as mapped lengths when given the same mapped algorithm-selection policy and algorithm bucket.
- The 419 QMV screen completed 10 reps with rc=0. Median wall is 1878.2355315 ms per 8 tokens; min 1859.371249 ms and max 1883.371443 ms. It is SCREEN_ONLY_NEVER_GRADED. QMV is the most accurate 419 path measured but is slow in this screen.
- Operator decision card prepared at evidence/p13-1218/r45-diagnostics/op-card.md. No engine route change or merge was made.
- Top manifest: doer-verified 1430 entries, 1430 OK, 0 failed, 0 absent; cloudy-verified not claimed for this wave.
- Tree leak scope: doer-verified 0 operator-six hits and 0 broad-home hits across 3572 tracked and unignored files; cloudy-verified not claimed.
- New tracked R45 files: 16; the staged git ls-files count closes the bank.


## R45 follow-up 978 witness and WMMA source read

- Cloudy’s 22:43Z R45 ruling accepted the diagnostics and ordered the pre-guard f13f953 witness, the WMMA source read, and supersession of the R45 op card.
- The parent build completed on the TMPDIR=/var/tmp retry. The 978 run completed three measured reps with rc=0, but PATH GATE is TRUE_ARITHMETIC_978_NOT_REACHED: the parent still selects PREFILL-SELECT plus BF16 pipe.
- Median diagnostic wall is 241.462182 ms per eight tokens. The witness is bit-identical to the banked pipe arm; CPU-f64 mean_abs=0.10216368153559285 and max_abs=0.8331600121880456. Both pre-registered reads are NOT_EVALUABLE_NO_TRUE_ARITHMETIC_AT_978.
- Cloudy’s launch arithmetic is banked verbatim in the changelog and wmma-source-read.md: pipe 1.54 GF/s per launch-row versus exact WMMA 1.12 at 420, approximately 27% slower per launch rather than 2.3x.
- The R45 op card remains banked and is marked SUPERSEDED BY CLOUDY’S RULING. No engine change, multi-length board, PR, merge, or additional percentage is made.
- Top manifest: doer-verified 1450 entries; final md5sum verification is recorded after this commit.
- Tree leak scope: doer-verified 0 operator-six hits and 0 broad-home hits across 3592 tracked and unignored files; cloudy-verified not claimed.
- New tracked R45 follow-up files: 20; the staged git ls-files count closes the bank.


## R46 corrections and mapped-978 policy read

- Cloudy’s 23:00Z R46 ruling accepts the R45 bank and records two self-corrections: the approximately-27% launch claim is withdrawn, and f13f953 is a same-wave parent rather than an older engine era.
- Cloudy’s profiled-units re-derivation is banked: cijk/pipe is approximately 1,700 rows/ms and qmm_wmma approximately 250 rows/ms, making the exact kernel approximately 6.9x slower per row than BF16 pipe. The WMMA kernel is the defect home; option 1 exact-fast is a kernel-efficiency campaign.
- The no-card read identifies an early Mrun == 977 WMMA guard as the minimal robust policy change for the 978-token prompt. Predictions are SLOW_EXACT_WMMA_GE_1_5X_PIPE, bit-identical answer-key tokens at eight tokens, and non-bit-identical logits requiring full output-gate verification.
- No card run, engine change, multi-length board, PR, merge, or additional percentage is made.
- Top manifest: doer-verified 1455 entries; final md5sum verification is recorded after this commit.
- Tree leak scope: doer-verified 0 operator-six hits and 0 broad-home hits across 3597 tracked and unignored files; cloudy-verified not claimed.
- New tracked R46 files: 5; the staged git ls-files count closes the bank.


## R46 measurement build and 978 path-gated run

- Cloudy’s 23:06Z order was executed as one measurement attempt. Applied commit d757a28 adds the early Mrun == 977 WMMA guard; the measurement wheel is 0.32.3.dev20261219+d757a28b with libmlx.so MD5 b11939180c1bb2d06d285c6b4093c60c.
- The 978 probe completed three warmups and ten measured reps with rc=0. PATH GATE PASS: every rep has qmm:WMMA=125. Median wall is 632.818591 ms per eight tokens, 2.620777240387896x the 241.462182 ms pipe denominator.
- Pre-registered read: OPTION_1_PRICED_WITH_MEASURED_NUMBER. Probe-family speed is 1545.4666059265635 tok/s, 16.08336478886226% of the frozen 9609.1 anchor; pipe-side context is 4050.3237065918665 tok/s, 42.150916387506285% of the anchor; PROBE_FAMILY_NOT_GRADED.
- Token streams match the banked pipe and answer-key prefix. Logits differ from pipe; direct max_abs=0.3729743957519531 and mean_abs=0.05940672787417606. Output-gate FAIL is recorded, not gating.
- No board, PR, merge, or additional engine route change is made.
- Top manifest: doer-verified 1483 entries; final md5sum verification is recorded after this commit.
- Tree leak scope: doer-verified 0 operator-six hits and 0 broad-home hits across 3625 tracked and unignored files; cloudy-verified not claimed.
- New tracked R46 measurement files: 28; the staged git ls-files count closes the bank.


## R47 and COPE-CHECK bank

- R47 leg A completed four prefill-only arms with rc=0 in 27 s. Same-form cross-build ratios are 3.507369371293889 at 420 and 3.721071225028674 at 978; path gates pass and token_count=0.
- COPE leg B used production wheel 948ec28b with harness/run.py. GATES PASS; parsed graded route counters are cold pin_first=4 plus pipe=121 and warm pipe=125, WMMA=0 at M=977. The graded production face is BF16 pipe.
- COPE legs C/D used one wheel 94b01932. The first pipe 419 attempt stopped at PATH_GATE with rc=2 because the probe popped R47_WMMA_KNOB=0; the corrected retry and cold-pipe arm completed rc=0. Exact/pipe ratio=3.472500982008395; cold/warm pipe ratio=1.8045960510285861. Profiled rows/ms is NOT_MEASURED.
- The WMMA efficiency inventory predicts a 2x LDS-occupancy multiplier from eliminating shared output staging; it is PREDICTED_2X_NOT_MEASURED.
- COPE leg E file fixes and governance labels are applied. No board or PR was made.
- Top manifest: doer-verified 1619 entries; final md5sum verification is recorded after this commit.
- Tree leak scope: doer-verified 0 operator-six hits and 0 broad-home hits across 3761 tracked and unignored files; cloudy-verified not claimed.
- New tracked R47/COPE files: 136; the staged git ls-files count closes the bank.


## R48 C18 cross-face bank

- Attempt 1 preserved six load deaths with rc=1; named cause is offline cached-revision resolution, with per-arm death lines banked.
- Attempt 2 completed six arms rc=0 in 68 s with PREFILL_ONLY_NO_GENERATED_TOKENS and path_gate=PASS on every arm. Exact arms have qmm:WMMA=224 plus qmm:QMV=448; pipe arms have gemm:pipe=224 and dequant counters.
- Arm-specific CPU-f64 witnesses use mx.dequantize plus chunked mx.matmul, float64, Device(cpu, 0), chunk_size=8192; arrays and provenance are banked.
- Llama31 419 mean_abs pipe/exact=0.0007977076179782306/0.0007976867850260476; 977 pipe/exact=0.0007862836705050754/0.0007862962699116377. Mistral 419 pipe/exact=0.0005996047775160412/0.0005996006479524474. Every pair has fraction_abs_gt_1e-2=0.0.
- Cloudy R49 verdict: PHI4_SPECIFIC_NOT_ENGINE_PROPERTY; the pre-registered llama31 reversal branch fired and the operator ask is re-scoped per face. Phi4 remains route-dependent with 419 exact/pipe=0.05660729498283299/0.06546096856297538 and 977 exact/pipe=0.1407482516579201/0.10216368153559285; Cloudy's contrast label is 17x.
- The no-card scale-path read and discriminating prediction are banked in scale-path-read.md. No speed claim, engine change, board, PR, merge, or option-1 build was made. Scopes 0.
- Top manifest: doer-verified 1748 entries; final md5sum verification is recorded after this commit.
- Tree leak scope: doer-verified 0 operator-six hits and 0 broad-home hits across 3890 tracked and unignored files; cloudy-verified not claimed.
- New tracked R48 C18 files: 129; the staged git ls-files count closes the bank.


## R50 reference-dequant read

- Vendored ggml tree is ABSENT: zero tracked ggml paths, zero ggml directories, zero submodule entries, and no .gitmodules.
- Q1, Q2, and Q3 are NOT_EVALUABLE_VENDORED_TREE_ABSENT; Cloudy's sentence must be corrected at the op line. The MLX GGUF reader contrast is quoted at mlx/io/gguf_quants.cpp:75-87 without treating it as reference evidence.
- No card, engine change, GPU, or PR was made. Scopes 0.
- Top manifest: doer-verified 1749 entries; final md5sum verification is recorded after this commit.
- Tree leak scope: doer-verified 0 operator-six hits and 0 broad-home hits across 3891 tracked and unignored files; cloudy-verified not claimed.


## R51 reference profile

- Tool gate PASS: rocprofv3 1.3.2 and zero-work trial rc=0. Attempt 1 is preserved as incomplete with prompt_n=22; attempts 2 and 3 each completed three plain/profile pairs rc=0.
- Attempt 2 wall pair first: plain median 101.9 ms versus profile median 111.92 ms; profiler cost 9.83316977428852%. Attempt 3 repeat: 101.77 ms versus 111.53 ms; profiler cost 9.590252530215192%.
- Coverage gate FAIL: attempt2 prompt-window ratios 0.7847560079086906, 0.7813556081020792, 0.7820841493924231; attempt3 ratios 0.7838338315582206, 0.784067811351206, 0.7838499056688527, all below the required 0.85-1.0 band. Rollup is NOT_ALLOWED and pre-registered reads (a)/(b) are NOT_EVALUABLE_COVERAGE_GATE_FAIL; read (c) is NOT_FIRED_TOOL_GATE_PASS.
- Top prompt-window kernels are enumerated verbatim in the bank, including mul_mat_q<(ggml_type)8, 128, ...> and mul_mat_vec_q<(ggml_type)8, ...>; these are not gate-passed rate verdicts.
- Prompt audit: attempts 2 and 3 match the r35aa6 server prompt text hash af1d1e7549c1dd8bdec1704d513f05148a4e0d71da0f4ec07e0794b758c4f280. The ordered 959d99 token-ID label differs because the CLI strips the trailing newline; the actual token-ID hash 0c772cccac088b7fe70ebaaeac1ab8b97e49a03240f2e776ebad3869b7f731b4 is preserved.
- No engine change, board, PR, merge, or anchor change. Scopes 0. Top manifest: doer-verified 1822 entries; final md5sum verification is recorded after this commit. Tree leak scope: doer-verified 0 operator-six hits and 0 broad-home hits across 3964 tracked and unignored files; cloudy-verified not claimed.


## COPE 4153 phi4 configuration read

- Zero-card read banked under evidence/p13-1218/cope4153-config. The lane-converted checkpoint has bits=8, group_size=64, mode=affine and class_names absent; the MLX hub has bits=8 and group_size=64, while the upstream microsoft config has no quantization block.
- Safetensors header: 452 tensors, BF16=323 and U32=129; all U32 tensors are weights. Representative packed weights and BF16 scales are recorded verbatim in safetensors-header-summary.json.
- No engine change, GPU run, board, PR, or merge. Scopes 0. Top manifest: doer-verified 1835 entries; final md5sum verification is recorded after this commit. Tree leak scope: doer-verified 0 operator-six hits and 0 broad-home hits across 3977 tracked and unignored files; cloudy-verified not claimed.


## R51 cancellation

- CANCELLED by Cloudy's binding 00:45Z order: the R51 reference-profile card served a decode-side curiosity. Decode is forbidden until the minimum prefill bar is met. Attempts 1-3 and the failed coverage gate remain banked as context; no further R51 card work is active. No PRs or merges. Scopes 0.


## R52 / COPE 4153 BF16 witness

- DTYPE_STORY_DEAD: the CPU-only BF16-representable f64 reference leaves phi4 419 exact/pipe mean_abs at 0.05660729498283299/0.06546096856297538. Original f64 and both BF16-rounding implementations produce byte-identical references with MD5 298a21642bc50d6e0190e69598ae6b6b and zero differing values. The pre-registered dtype-story branch fired; no f16-dequant card is supported by representability and the defect is elsewhere in the phi3 path.
- The float16 cache-format build hard gate is NOT_RUN. No build arms, cache_bytes_peak, or before/after model-size equality are claimed. No engine change, GPU run, board, PR, or merge. Scopes 0. Top manifest: doer-verified 1883 entries; final md5sum verification is recorded after this commit. Tree leak scope: doer-verified 0 operator-six hits and 0 broad-home hits across 4025 tracked and unignored files; cloudy-verified not claimed.


## R52 mistral prefill reading rerun

- PREFILL_ONLY_MAX_TOKENS_0 completed ten reps rc=0 with stable streams and valid counters. Validity is VALID_WITH_CHURN_STATE_LABEL, not a zero-eviction pass: churned=true and every rep has 219 evictions. Wheel MD5 7f741814096164ab1883328c11882965; steady n=9 median 329.7968441620469 ms, spread 57.844809954985976 ms; cold wall 2954.4747311156243 ms.
- lpxb3 remains DIFFERENT_STATE rc=2 with four steady reps. The new run has nine steady reps but a different job form (max_tokens=0 versus identity_run(...,1)); no direct speed ratio is claimed. No engine change, board, PR, or merge. Scopes 0. Top manifest: doer-verified 1895 entries; final md5sum verification is recorded after this commit. Tree leak scope: doer-verified 0 operator-six hits and 0 broad-home hits across 4037 tracked and unignored files; cloudy-verified not claimed.


## COPE 4153 no-merge corrections and R52 build gate

- The audits card remains unmerged at origin/cope/1220z 253b210 under Cloudy's no-PRs/no-merges order. Approved corrections are recorded in evidence/p13-1218/cope4153-config/corrections.md and GATE-CHANGELOG.md: route-only like-state 1.924254x versus route+state 3.4725x; 17x retracted with absolute 70.97-234.7x and normalized 9.74-12.67x; graded pipe scope limited to wheel 948ec28b at M=977 prefill; lpxb3 mistral arm remains void.
- R52 DTYPE_STORY_DEAD is banked with byte-identical BF16-representable references. The float16 cache-format build hard gate is NOT_RUN; no cache_bytes_peak or before/after model-size equality is asserted. The R52 mistral rerun is VALID_WITH_CHURN_STATE_LABEL with 219 evictions per rep and no direct speed ratio against lpxb3. No engine change, board, PR, merge, or answer-key change. Scopes 0. Top manifest: doer-verified 1897 entries; final md5sum verification is recorded after this commit. Tree leak scope: doer-verified 0 operator-six hits and 0 broad-home hits across 4039 tracked and unignored files; cloudy-verified not claimed.


## R53 witness guard

- Cloudy accepted R53 at `a33ef84`: 45/45 digest lines OK, 0 FAILED, 0 ABSENT; changed_elements=0 of 614596608; max_abs/max_rel=0; the final one-ULP bad case moved the reference MD5 to `d807cb3ea83e55f7948acf2f78f9936f` with one changed value and rc=0. Every error-versus-f64 number in this wave has a BF16-weight reference. MLX float64 dequantize returns values already rounded to the scale dtype, so the witness is not true arithmetic and the accuracy ladder compares arithmetic paths, not distance from exact math. This scope applies to the 0.0566/0.0655 ladder and the 9.7–12.7x normalized contrast. No f16-cache build or precision card was ordered.
- CPU-only guard completed with changed_elements=0 of 614596608 and max_abs_change=0; verdict DTYPE_STORY_LEGITIMATELY_DEAD_AND_CHECKPOINT_WEIGHTS_LE_8_SIGNIFICAND_BITS. Eight f64/BF16 sample round-trips are banked. The final one-ULP bad case moved reference MD5 from 298a21642bc50d6e0190e69598ae6b6b to d807cb3ea83e55f7948acf2f78f9936f, changed one value, and passed the MD5 gate with rc=0. Earlier non-moving controls and the row-wise search are preserved. No engine change, GPU run, board, PR, or build. Scopes 0. Top manifest: doer-verified 1943 entries; final md5sum verification is recorded after this commit. Tree leak scope: doer-verified 0 operator-six hits and 0 broad-home hits across 4085 tracked and unignored files; cloudy-verified not claimed.


## R52 mistral file-only corrections

- Cloudy's 01:00Z corrections are applied to derived records; raw JSON is unchanged. `stream_stable=true` is relabelled NO_OUTPUT_LEG because max_tokens=0 and stream_sha=e3b0c44298fc1c14 is the empty-string hash. Wall gate FAIL: 1079 tokens at median 329.7968441620469 ms gives 3271.7111127656194 tok/s, 77.93685206330832% of the 4197.9 pin. The 80-percent line is 321.29159818004246 ms; shortfall is 8.505245982004453 ms. SD=18.038572104503054 ms, median SEM approximation=7.534110282314107 ms, 3 SEM=22.602330846942323 ms, so the run's own margin test does not carry it. The 19-rep bank has median 328.681010985747 ms, mean 336.88983941254645 ms, and 17/19 reps slower than the line. The current median differs by 0.3394881782045944% in a different job form. No direct speed ratio, engine change, board, PR, or merge. Scopes 0. Top manifest: doer-verified 1944 entries; final md5sum verification is recorded after this commit. Tree leak scope: doer-verified 0 operator-six hits and 0 broad-home hits across 4086 tracked and unignored files; cloudy-verified not claimed.
- Wall gate FAIL: 1079 tokens at median 329.7968441620469 ms gives 3271.7111127656194 tok/s, 77.93685206330832% of the 4197.9 pin. The 80-percent line is 321.29159818004246 ms; shortfall is 8.505245982004453 ms. SD=18.038572104503054 ms, median SEM approximation=7.534110282314107 ms, 3 SEM=22.602330846942323 ms, so the run's own margin test does not carry it.
- The 19-rep bank has median 328.681010985747 ms, mean 336.88983941254645 ms, and 17/19 reps slower than the line. The current median differs by 0.3394881782045944% in a different job form. No direct speed ratio, engine change, board, PR, or merge. Scopes 0. Top manifest: doer-verified 1944 entries; final md5sum verification is recorded after this commit. Tree leak scope: TREE_LEAK_SCAN_PENDING.


## R54 / R54b diagnostic terminal

- R54 attempt 1 stopped after 11 seconds with INSTRUMENT_FINDING and no partition. Phi4 unprofiled steady n=9 median 154.69810809008777 ms, delta -0.5223919099122156 ms versus 155.2205 ms, within the 5.45 ms band with warm path PASS. Mistral rep 1 failed with `RuntimeError: [malloc_async] Unable to allocate 117440512 bytes (HBM full after cache reclaim)`; the profiler arms were not run. The original and corrected offline reports are banked; no GPU attempt was rerun.
- R54b CPU-only completed rc=0 on production wheel `7f741814096164ab1883328c11882965`. The llama31 packed uint32 table has float16 scales, 4 bits, group size 64, affine mode. It changed 102843547 of 525336576 elements; max_abs_change=0.000244140625 and max_relative_change=0.0038910505836575876. Eight hex samples are banked. The pre-registered changed>0 read fired: `ZERO_IS_SPECIFIC_TO_8_BIT_BF16_COMBINATION_AND_PHI4_CHECKPOINT_PATH_IS_NAMED_PROVENANCE_ITEM`. No speed sentence, anchor percentage, PR, answer-key change, or engine change. Scopes 0.


## Cloudy R54/R54b ruling and R55 order

- Cloudy accepted R54 as executed; the instrument finding stands and no partition was published. The design defect was the session-level abort: mistral’s rep-1 `malloc_async` death for 117440512 B crossed faces and killed phi4’s profiled arm. R55 re-fires phi4-mini only, one face per session with paired arms and a 3 x 90 s cap. R55b is conditional on a clean R55 and uses mistral alone with an allocation dry run. R55c is a free CPU float16/BF16 side-by-side guard with a mantissa-bit census.
- R54b changed>0 is CONFOUNDED. Cloudy’s sample read shows llama31 f64 values are float16-exact and phi4 values are BF16-exact. The engine-wide instrument property and arithmetic-path scope hold; the phi4-checkpoint-provenance branch does not fire. Until R55c lands, the scope is measured-on-samples-by-cloudy, not measured-on-counts. No PR, answer-key change, or engine change.


## R55 / R55b / R55c terminal

- R55 phi4-only completed cleanly in 11 seconds. Unprofiled steady n=9 median 154.31129606440663 ms, delta -0.9092039355933537 ms versus 155.2205 ms, wall PASS. Profiler coverage 0.8801411397809795 with 19821 CSV/kernel rows, coverage PASS; partition published. Matrix/dense share 0.5792990006016459 is below 60%, so read (a) did not fire. Attention share 0.25096602120324446 is at least 20%, so read (c) fired.
- R55b dry run printed requested and actual allocation bytes 117440512 with DRY_RUN_OK. Mistral unprofiled median 309.00123715400696 ms passed the bank-envelope gate with 219 evictions, but profiled rep 2 died with the 117440512-byte HBM allocation failure and an output-stream mismatch. The mistral partition stands down; the memory class is the named finding.
- R55c CPU-only returned rc=0. Float16 changed 0 of 525336576 elements with max relative change 0; BF16 changed 102843547 elements with max relative change 0.0038910505836575876. All eight samples are float16-exact and four are BF16-exact. Cloudy’s engine-wide instrument property and arithmetic-path scope hold; the phi4-checkpoint-provenance branch does not fire. No PR, answer-key change, or engine change. Scopes 0.


## R56 / R57 terminal

- R56 zero-card code read names the per-query-head GQA K/V re-streaming site in `flash_attention_wmma.hip`: the launch grid is indexed by query head while K/V staging uses the shared KV head. The traffic-only discriminating prediction is 12.94 ms/step of attention from Cloudy’s 38.81 ms measurement, a 25.87 ms/step reduction. No build, dtype move, precision ask, PR, answer-key change, or engine change.
- R57 used three valid fresh processes (1, 2, 4) after preserving process 3’s rep-1 HBM failure. Face figure median 308.94353799521923 ms; standard error 5.140463235491071 ms; three SEM 15.421389706473212 ms; absolute delta from 321.2916 ms is 12.348062004780786 ms, below the band. Verdict: `UNRESOLVED_STATE_CONTROLLED_FOLLOW_UP`; board row not published. Cross-process measurement floor 6.729942960608715 percent is registered with reading-wall, cross-session, and churn labels. R57 terminal is percentage-free; actual elapsed 89.550195 seconds from session stamps. Scopes 0.


## COPE 4153 audit card lane record

- cope/1220z at 253b210 is cherry-picked into the gdn-fused lane record as evidence/p13-1218/cope-1220z.md. The four approved correction rows are recorded in GATE-CHANGELOG.md and evidence/p13-1218/cope4153-config/corrections.md. No PR; builds wait for the R53 ruling. Top manifest: doer-verified 1945 entries; final md5sum verification is recorded after this commit. Tree leak scope: doer-verified 0 operator-six hits and 0 broad-home hits across 4087 tracked and unignored files; cloudy-verified not claimed.


## R58 GQA K/V sharing terminal

- Gate 0 attempt 1 preserved a namespace compile failure; attempt 2 passed at `55a7c41` with new library MD5 `cfffe203cb5ad56b2938e15ad646be27`.
- Gate 1 passed against a same-probe parent-lane control built from `dd5a748`: token IDs, stream SHA `adc48af7fc0a03dc`, logits SHA `f245f7d8b56fa1da36dc8c99e319b5d2d52d82a8707c3d5f3984fdb497ad3222`, shape, and path counts match.
- Gate 2 failed: R58 steady n=9 median `581.2098500318825 ms`; parent control `536.8342828005552 ms`; accepted reference `155.2205 ms`; required drop `16.35 ms`; R58 drop `-425.9893500318825 ms`.
- The grouped path uses disclosed BM=16, BN=64, D=128, existing dtypes, and existing per-row WMMA accumulation order. Gates 3 and 4 were not run. No board row, speed claim, PR, answer-key change, or merge. Bank: `evidence/p13-1218/r58-gqa`.


## R59 board-source control

- The free qmm read at `d988093` names the early `Mrun == 977` WMMA guard at `mlx/backend/rocm/quantized/qmm.hip:3849-3850` as the route blocker and records the counter prediction.
- The first board build failed the required MD5 gate. A date-corrected board build reproduced `7f741814096164ab1883328c11882965` exactly; configure flags are identical and the generated wheel-date difference is recorded in `configure-diff.txt`.
- Both exact-MD5 five-rep runs fail the wall gate: medians `149.26792599726468 ms` and `148.6712759360671 ms` versus `155.2205 ms +/- 5.45 ms`. Hits, inserts, dcache stats, and stream SHA are present and valid.
- Status: `POSITION_REP_COUNT_CONFOUND`. Cope-check 4157 adoption (2) corrects the earlier build-environment label: the exact-MD5 pair was confounded by within-process position/rep-count climb. The R41 bisect and GQA retest are not run. No PR, answer-key change, or merge. Bank: `evidence/p13-1218/r59-board-control`.


## R60 paired control

- Cloudy accepted the R59 build-environment drift and ordered a revert-only R60 experiment with a same-session board-binary control. Applied commit `74a8196` removes only the `Mrun == 977` guard and keeps the `Mrun == 419` guard.
- Attempt 1 completed both builds and runs but exposed fixed board counter offsets as invalid for the candidate binary; its exit stats dump still showed the expected state. The attempt is banked as an instrument finding.
- Attempt 2 repeated the full paired build/run with nm-resolved counters. Both binaries printed hits `[0,125,125,125,125]`, inserts `[125,0,0,0,0]`, and `cache_bytes_peak=6272581632`; the reverted build reproduces the graded state.
- The paired steady medians are control `152.76363457087427 ms` with spread `11.47400587797165 ms` and candidate `208.85328494478017 ms`; delta `56.0896503739059 ms`. Pre-registered read (c) fires because the state reproduces while the wall differs by more than the control spread, so no verdict is given.
- Candidate current-environment speed is `4682.713035893013 tok/s = 48.732066852181916%` of the anchor; paired-control current-environment speed is `6402.047206766736 tok/s = 66.62483694380053%`; accepted-set context is `6300.714145360955 tok/s = 65.57028384927781%` at `155.2205 ms`. All remain below the 80% bar and the figures are labelled, not blended.
- Status: `READ_C_WALL_SCATTER_NO_VERDICT`. GQA retest, PR, answer-key change, and merge are not run. Bank: `evidence/p13-1218/r60-paired-control`.


## R62 GQA rollback

- Cloudy ruled R60 and banked three conclusions in `r60-ruling.md`: the 977 guard was the cache bypass, the GQA attention change is a measured loss, and R59 session scatter is not an environment law.
- Applied commit `bac9bd0` reverts GQA commits `3686d69` and `55a7c41` only; the R58 evidence and R60 977 revert remain.
- R62A paired clean proof passes. Control median `151.43375261686742 ms`; rollback median `150.22040694020689 ms`; absolute paired delta `1.2133456766605377 ms`. Both arms print hits `[0,125,125,125,125]`, inserts `[125,0,0,0,0]`, and `cache_bytes_peak=6272581632` with stream `3cb65cad26f0a517`.
- Rollback current-environment speed is `6510.43370152285 tok/s = 67.75279372181421%` of the anchor; paired control is `67.20993218716002%`; accepted-set context is `65.57028384927781%`. The 80% face bar remains unmet.
- R62B zero-card trace mining historically predicted `194.0596895 ms/step` when Grid_Size_X doubled. R64 corrects the profiler mapping: attention has 384 actual blocks and 49152 threads per launch, while dense Cijk has 768, 1280, and 4096 actual blocks; the R62 prediction is superseded by the bounded BM=32 read.
- R62C holds the 419-guard/route-extension work. No PR and no answer-key change. Bank: `evidence/p13-1218/r62-gqa-rollback`.


## R63 cope-check 4157

- `cope/1220b` is merged at `360010b`; the seven audit adoptions are applied in `GATE-CHANGELOG.md`, and the R59 status is corrected to `POSITION_REP_COUNT_CONFOUND`.
- The four-attempt cap is reached. Phi4 board and rollback each have two valid 10-rep processes with passing route counters. Median-of-process-medians are board `154.54146300908178 ms` and rollback `153.05661701131612 ms`, both inside the frozen `155.2205 ms +/- 5.45 ms` band. Per-position means are in the analysis bank.
- Mistral board has two valid processes with median-of-process-medians `330.59298957232386 ms` versus frozen line `321.2916 ms`; delta `9.30138957232386 ms` exceeds 3 SEM (`1.847081468440592 ms`), so the one-sided verdict is `NOT_MET`. Rollback has one valid process at `327.8425589669496 ms`; verdict `PENDING_MORE_PROCESSES_REQUIRED`. Failed HBM processes are named in the analysis.
- Rollback speed is phi4 `6389.792346760757 tok/s = 66.49730304358116%` of anchor and mistral `3291.2139393981975 tok/s = 78.40143737102355%` of pin. Percentages are printed; no percentage-free terminal is used.
- No PR and no answer-key change. Bank: `evidence/p13-1218/r63-cope-4157`.


## R64 zero-card reads

- Cloudy ruled R63 at `c9ccee5`: the branch is clean, phi4 is `NOT_MET` at 66.50%, and mistral fails on the weight of evidence with session bimodality. Cloudy's adopted death rate is five of seven mistral processes, 71%, on the over-cap 10-rep face.
- R64A prices the cap in `qmm.hip:991-1043` and `:4212-4336`. The over-cap is exactly one `117440512 B` MLP projection tensor. Holding fewer full-width tensors moves `8707375104 B` to `8589934592 B`; tiled packed reads use `2048 B` input and `8192 B` F16 output per 64x64 tile against `14495514624 B` full-width U32 materialisation.
- R64B corrects the profiler grid mapping: attention has 384 actual blocks and 49152 threads per launch, not 49152 blocks. The BM=32 M-tile split raises blocks from 384 to 744 and predicts `20.041290322580643 ms/step`, below the hard `38.83 ms/step` bound, with falsification named in the bank.
- Zero card, no build, no PR, and no answer-key change. Bank: `evidence/p13-1218/r64-zero-card-reads`.


## R65 cache residency

- Cloudy ruled R64 at `cfddbc1` and ordered one general cache-residency fix. Three candidate attempts were used within the four-attempt cap, plus one preserved probe-launch error. Cloudy's later correction voids the sub-200 G1 condition; the current label is G1_VOID_SUPERSEDED and G2, G3, G4, and G5 were not run after the original G1 stop.
- Attempt 2 retained 175 tensors and recorded steady hits=175, inserts=44, evictions=44 before an 8830976 B allocation death. Attempt 3's trace shows the first rep inserts 219 entries totaling 13539213312 B; the smallest 200 entries require 11307843584 B, exceeding the frozen 8589934592 B cap by 2717908992 B. The byte bound remains valid, but the sub-200 G1 condition is void and memory pressure remains open.
- Allocation failures were observed in all three attempts, so the death class is not closed. The separate attempt-3 output gate produced eight tokens and a logits checksum, but no paired board control was run and no G2 pass is claimed.
- Prize arithmetic remains phi4-mini 25.83 ms remaining, attention candidate 18.79 ms, necessary but not sufficient, with the 23.2 ms other class or staging path still to find. No PR and no answer-key change. Bank: `evidence/p13-1218/r65-cache-residency`.


## R67 cache headroom and packed-read mandate

- Cloudy's correction voids the R65 sub-200 G1 condition. The corrected R67 candidate at `48ce3df` uses an explicit 1 GiB headroom target and reproduces the predicted 167-entry cold route, but both candidate mistral processes die before a steady rep. G1 and G3 are not graded and G4 fails; packed-read is mandatory.
- Phi4 G5 passes with complete paired arms and a maximum absolute paired delta of 1.7251695971935987 ms inside the 5.45 ms band. Candidate post speed is 6433.82434995051 tok/s, 66.95553537740797% of the 9609.1 tok/s anchor; the same-session pre-control is 66.93023984256959%.
- The packed-read and tiled-dequantisation design is banked with exact tensor-data, container, tile, and transient byte counts. R68 remains queued behind the R67 terminal; its CPU zero-card item is complete. No PR, answer-key change, precision move, or candidate merge. Bank: `evidence/p13-1218/r67-headroom`.


## R68 BM=32 attention

- R68 was released after the R67 terminal. G0 build and G1 route gates pass at source `7e44aa2` with `.so` md5 `cc416e73`; the candidate prints `MLX_ROCM_WMMA_BLOCK_M=32`, cold inserts=125, steady hits=125, and cache_bytes_peak=6272581632.
- G2 fails as an operator question. Candidate tokens are `[976, 2201, 5181, 14518, 316, 413, 261, 7526]` with logits sha256 `3d198579ac37a90b906d403c298543ce7645d00dae165df1f60293a89f053575`; board tokens are `[976, 88835, 540, 52186, 382, 261, 9800, 3675]` with logits sha256 `db90f0326f0b0c001bde9c943805ac8646ecc875015cd7b23486d16c145c2fc4`. Token stream and logits checksum both differ, so G3, G4, and G5 are not run and no wall is scored.
- No precision move, dtype change, answer-key change, or PR. Bank: `evidence/p13-1218/r68-attention`.


## R67 ruling, R68 closure, R69 occupancy read, and COPE-CHECK 4159

- Cloudy's R67 ruling kills the headroom premise and adopts the packed-read design as R69. R68 is CLOSED DEAD at `3aa55be`; do not rerun it or put it to the operator. Its nine steady reps had median 169.586 ms versus 152.009 ms, 8/9 positions slower, +11.0%, mean about +18 ms, outside the 5.45 ms band. The attention rate gap remains real, but its vehicle is UNNAMED and M-tile splitting is refuted.
- The R69 CPU-only occupancy read is banked at `evidence/p13-1218/r69-occupancy-read/`. It uses no GPU, model load, or build. The trace inventory is attention VGPR 160, dynamic LDS 60420 B, and 384 actual blocks per launch versus dense VGPR 256, LDS 25600 B, and 768/1280/4096 blocks. The compact-LDS candidate predicts 32768 B and the launch-bounds candidate targets 128 VGPR; both carry falsification gates and no arithmetic-order change is claimed without a build.
- COPE-CHECK 4159 retires median-of-process-medians. Corrected mistral board is 339.9523 ms, 18.66 ms short of the 80% line and 75.61% of reference. Four of the previously claimed five passing faces are counter-UNVERIFIED and stale-wheel. The 8589934592 B value is the 8 GiB growth bound at `qmm.hip:1050`, not a frozen cap.
- R70 attempt 1 started 2026-12-20T04:12:23Z on <BOX> with a 720 s cap at current head `3aa55be`, 10 reps and two fresh processes per face. The generalized probe and matched-position analyzer are prepared; the result is pending in this bank.
- Cloudy-verified audit head `2954267cd835876d005482ec7e6e98bb0cc8561d` on `cope/1220g` passes diff-check, wrap, and persona checks. Cloudy confirmed that the branch record merge needs no operator tap; it was merged into `gdn-fused` as `evidence/p13-1218/cope-1220g.md` at `1f28cd3`. The operator's merge act remains a pull request into main, and no open PR is claimed.


## R69 acceptance and R71/R72 orders

- Cloudy accepted the R69 occupancy read at `7194d85`, verifying 10/10 manifest digests and zero self-entries. LDS is the binding limiter: attention requests 60420 B versus the 65536 B device scratchpad, while dense matmul requests 25600 B. The occupancy figures remain labelled budget calculations, not trace-measured blocks-per-SM.
- R71 is ORDERED for CHANGE 1 ONLY after R70's terminal, with a cap of 4 attempts x 150 s. It compacts dynamic LDS from 60420 to 32768 B. G1 bit-exact output is first; any reorder is DEAD_ARITHMETIC_REORDER. G2 requires printed before/after LDS bytes and post-build VGPR. G3 forbids blocks-per-SM as a gate. G4 requires two fresh processes per arm, matched positions, a paired board control, both phi4 bars, and the anchor percentage. G5 requires the route counters before any wall.
- The R71 prize is bounded near 19.4 ms against a 25.83 ms face deficit; a saving under 5.45 ms is NEUTRAL. CHANGE 2 launch bounds is not built until R71's post-build VGPR prints. R72 bounded-scratch staging remains queued with its device-accounting, mistral, llama31, phi4-control, allocation, bit-exact, and both-bar gates.
- Full order text: `evidence/p13-1218/r69-occupancy-read/r71-r72-ruling.md`.


## R70 current-tree board battery

- R70 attempt 1 completed in 116 s without hitting the 720 s cap at head `3aa55be`, wheel `.so` MD5 `713b00eb9bbe47ce109dfdc7c7b0a7d4`. All 14 raw arms, logs, return codes, and the reproducible analyzer are banked at `evidence/p13-1218/r70-board-battery/`.
- Matched-position reads completed for llama32-3b, phi4-mini, gemma-4-e4b, qwen35-4b, and nemotron-e4b. Four faces meet the 80% line: llama32-3b, gemma-4-e4b, qwen35-4b, and nemotron-e4b. Phi4 is below it at 152.92702848091722 ms, 25.7038754280819 ms beyond the 127.2232 ms minimum and 51.14850603864896 ms beyond parity, at 66.55365206090337% of the 9609.1 tok/s pin.
- Mistral-7b and llama31-8b die before steady reps with allocation failures, so the result is R70_PARTIAL and those faces are ungraded. The terminal releases R71 CHANGE 1 ONLY; no R71 build has started.
- Full figures and both bar deficits: `evidence/p13-1218/r70-board-battery/attempt1/terminal.md`.


## R70 ruling, R71 failure, R72 hold, and R73 rollback

- Cloudy accepted R70 as PARTIAL. The terminal now separates cache-counter-verified llama32/phi4 from inert-counter gemma/nemotron/qwen35 and names the llama32 1022-versus-1021 denominator. Cloudy's A5 finding records the one-token digest collision between llama31 and llama32; the probe now generates eight tokens and prints per-face logits checksums by default, while old one-token fields remain comparable. Stored one-token pins are weak-leg and strengthening them requires an operator answer-key change.
- R71 compact-LDS build passed at `0416c5a` with `.so` MD5 `c085eb7b`, but G1 failed: candidate tokens were all zero and stream/logits checksums differed from the board. Verdict is DEAD_ARITHMETIC_REORDER; G2-G5 and wall scoring were not run. Bank: `evidence/p13-1218/r71-compact-lds/`.
- The operator's verbatim rollback order is banked in `GATE-CHANGELOG.md`: "the answer to regressions is not to fix them, its to roll back. cope check your strat, is there anything of true value there we shouldn't just roll back? weve regressed idiot". Strategy audit ticket 4161 is open. R72 is ON HOLD; its attempt-2 build had completed before the hold and no R72 battery is claimed.
- R73-A passed at `bda8aaf`: `git diff 6312ad6..HEAD -- mlx/ python/` is empty after restoring exactly `flash_attention_wmma.hip`, `qmm.hip`, and `scaled_dot_product_attention.cpp` from `6312ad6`. R73-B failed because the rebuilt `.so` MD5 is `67799cfa75b0c1f9fa34438880c1a712`, not required `7f741814096164ab1883328c11882965`. The operator's stop rule prevents the R73 battery. Bank: `evidence/p13-1218/r73-rollback-verification/`.


## R73b gate correction and detached board-source battery

- Cloudy ruled R73-B a vacuous-gate defect because the wheel version embeds commit and date. R73-A's empty product diff remains the source-identity proof. R73b used a detached checkout of `6312ad6`; the printed version `0.32.3.dev20261220+6312ad6c` and `.so` MD5 `adecf60f6f57b937d552b2a6079384c3` were labelled BOARD_SOURCE_EQUIVALENT under Cloudy's version-differs clause. Bank: `evidence/p13-1218/r73b-board-equivalent/`.
- R73b completed its battery in 267 s without hitting the 720 s cap. The terminal is R73B_PARTIAL_MIXED: mistral-7b is a pre-existing defect with rep-1 allocation deaths in both processes; llama31-8b has one completed process and one rep-6 death, so the two-face read is mixed. Phi4 remains inside its stated scatter. Full figures: `evidence/p13-1218/r73b-board-equivalent/terminal.md`.


## R73c strategy audit and paired session

- Strategy audit 4161 returned VERDICT BROKEN. Cloudy corrected the rebuild cost, replaced the invented counter gate with complete/valid/rc plus printed counters and a route line, and made same-session board/rollback pairing mandatory. The audit also corrected the product-delta inventory, acknowledged the recorded R62/R63 rollback comparisons, and required re-authoring of candidate patches on the board base. Order: `evidence/p13-1218/r73c-paired-session/cloudy-order.md`.
- R73c ran 16 interleaved arms in 85 s with no build and no cap stop. Board wheel `7f741814096164ab1883328c11882965` and rolled-back-tree wheel `67799cfa75b0c1f9fa34438880c1a712` were stamped on every arm. Verdict: R73C_NO_MEASURED_WIN_WORKING_SET_DEATHS. Death rates match on every face: mistral 100% on every wheel, llama31 50% on both wheels, and zero on phi4/llama32. Gradeable wall deltas are NEUTRAL. Bank: `evidence/p13-1218/r73c-paired-session/`.


## R74 rejection and R75 data round

- R74 candidate `854b80b` is rejected as DEAD_BROKEN_KERNEL. The candidate emitted eight zero token ids with one-token stream `5feceb66ffc86f38`; the same-session board emitted the healthy phi4 class `3cb65cad26f0a517`. Both arms returned rc=0, route lines were present, and candidate layout proof was present. No wall was scored. Build attempt 1 hit its 150 s timeout and is VOID but counted; attempt 2 completed in 75 s with rc=0, wheel version `0.32.3.dev20261220+854b80b2` and `.so` MD5 `e176e8c6644f2f09772f20e83d4a5cae`. Bank: `evidence/p13-1218/r74-candidate-build/gpu-attempt1/`.
- The R74 no-card read names `mlx/backend/rocm/flash_attention_wmma.hip:403-408`: the global scratch flag write at line 403 is followed by plain `__syncthreads()` at line 404 before cross-wave reads at line 408. The flag moved off LDS without the matching global-memory fence/workgroup sync. Prediction: replacing line 404 with `__threadfence(); rocwmma::synchronize_workgroup();` will produce nonzero phi4 tokens and restore the board stream, full stream, and logits. If the stream remains all-zero, the next read inspects the S-global store and fence at lines 301-314. Bank: `evidence/p13-1218/r74-candidate-build/code-read.md`. Round 3 waits for Cloudy authorization.
- R75 is ORDERED as a DATA round. Zero-card analysis covers r63, r65, r67, r70 and r73c raws, with per-failing-rep requested size, device free bytes, active_before/active_after, peak_after, cache_bytes_peak and full-width tensor count. One instrumented mistral confirmation arm with 2 reps and allocator inventory at death follows, cap 2 attempts x 120 s, no build, no PR, no answer-key change.

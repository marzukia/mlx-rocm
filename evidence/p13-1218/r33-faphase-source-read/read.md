# R33 FA_PROFILE source read

STATUS: FILE_READ_COMPLETE; NO_CARD; NO_BUILD; NO_GPU_RUN; R33_FAPHASE_SOURCE_READ; AWAIT_CLOUDY_CARD_ROUND_RULING.

PROVENANCE: current source mlx/backend/rocm/flash_attention_wmma.hip; FBANK evidence/fbank-1218/report.md; R28 driver evidence/p13-1218/r28-phase-bank/attempt3/driver.log. Source checks={"device_hook": true, "host_hook": true, "phase_comment": true, "r28_regions": true}.

HOOK: FA_PROFILE=1 still fires through the host allocation and pmode=3 path at flash_attention_wmma.hip:1152-1158. Device gates are at :175-176; pend writes params.dbg[128+ph] at :237; FAPHASE prints columns 128-137 at :861-866.

COLLISION: FA_PROFILE columns=[128, 129, 130, 131, 132, 133, 134, 135, 136, 137]; R28 columns=[256, 257, 258, 259, 260, 261, 262, 263, 264]; intersection=[]. R28_DEBUG_STRIDE=272 at :20; pmode 3 and pmode 4 are mutually exclusive at :1157. Status=NO_COLUMN_COLLISION.

CURRENT COLUMN-TO-PHASE TABLE: source phase comment is :171-176; the write is :237 and print is :861-866. FBANK cycles are the 12-18 bank, not a new measurement.

- column=0; phase=Q+K stage; current_source_column=128; current_pend_site=496; fbank_cycles=7725; fbank_percent=0.05%.
- column=1; phase=S GEMM; current_source_column=129; current_pend_site=555; fbank_cycles=2989579; fbank_percent=21.26%.
- column=2; phase=S store + flush; current_source_column=130; current_pend_site=577; fbank_cycles=395944; fbank_percent=2.82%.
- column=3; phase=softmax; current_source_column=131; current_pend_site=646; fbank_cycles=2819301; fbank_percent=20.05%.
- column=4; phase=rescale; current_source_column=132; current_pend_site=716; fbank_cycles=1514065; fbank_percent=10.77%.
- column=5; phase=P convert; current_source_column=133; current_pend_site=742; fbank_cycles=1342045; fbank_percent=9.55%.
- column=6; phase=V stage; current_source_column=134; current_pend_site=788; fbank_cycles=4291783; fbank_percent=30.52%.
- column=7; phase=O GEMM; current_source_column=135; current_pend_site=791; fbank_cycles=59486; fbank_percent=0.42%.
- column=8; phase=block sync; current_source_column=136; current_pend_site=None; fbank_cycles=0; fbank_percent=0.00%.
- column=9; phase=finalize; current_source_column=137; current_pend_site=853; fbank_cycles=640790; fbank_percent=4.56%.

FBANK 12-18 MIX: total_cycles=14060718; QK pipeline=61.63%; PV accumulation=30.94%; staging/finalize=7.43%. Column 8 has no pend(8) call in the current source and remains unwritten, consistent with FBANK's 0 cycles and 0.00%.

WHEEL PROVENANCE: R28 attempt 3 wheel=aef874534ddce62eeff8626087e443e9; git diff --quiet ebbee79cad6562c3f456848fc6cdd1610d584c94..cf38f482c93e98970d15cb4a097ab8787c7da223 -- mlx/backend/rocm/flash_attention_wmma.hip returned rc=0. The kernel source is identical; no new wheel was built for this read.

PRE-REGISTERED CARD ROUND: cap=120 s; FA_PROFILE=1; phi4-mini graded shape; current wheel named above. A single class at or above 40% of kernel cycles becomes the campaign target, priced against the 18.057157-19.055149 ms deficit. If no class reaches 40%, the QK pipeline (S GEMM + softmax + rescale + P convert; 61.63% on the 12-18 mix) is the target. Any column moving more than 10 points against the 12-18 bank is a NAMED_FINDING, not noise. Block-0-only sampling is disclosed; cycles are not wall.

CAVEATS: this is a source read, not a new phase measurement or a card round. FBANK cycles and percentages are the 12-18 bank. The current kernel source is identical to the R28 wheel source. No build, PR, merge, anchor percentage, or R28 attempt 4 is claimed; R28 attempt 4 is CANCELLED by Cloudy.

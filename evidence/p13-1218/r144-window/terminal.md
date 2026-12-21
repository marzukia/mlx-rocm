# R144 terminal

STATUS: STRICT_SWEEP_FAIL; SCALE_OWNERSHIP_FALSIFIED; FLAG_OFF_INVARIANT_PASS; ROW_PROFILE=NOT_RUN; WALLS=NOT_RUN; NO_FURTHER_BUILD.
PROVENANCE: source head `89b39a4b1fb1fa91523c153d5bbca00fe922ff36`; wheel MD5 `5fb3dee0c7682c98bb443c9a7b23d135`; build rc=0 in 180 s; successful invariant-first session rc=1 in 3 s; total measured elapsed=183 s. The first flag0 attempt hit an LLVM disk-quota I/O failure in 1 s; the retry used `TMPDIR=/var/tmp`.
INVARIANT: all 11 flag-off cases are byte-identical to the R124 bank; shipped_invariant_pass=true. No latent shipped-path defect is reported.
STRICT_SWEEP: 0/8 launched cases bitwise equal to flag0; 8 launched failures; 3/3 named controls passed; same-wheel=true and all input digests match=true.
R142_COMPARE: all 11 R144 flag1 output digests are byte-identical to R142; the scale broadcast did not change the failed outputs. See `compare-r142.json`.
OCCUPANCY: re-tile D=128 retains requested_batch=4 and chosen_batch=4, staging_bytes=10240, smem_bytes=18944, measured blocks_per_CU=3 and registers=117; the R142 wheel measured 101 registers at the same occupancy. Re-tile D=64 has smem_bytes=9472, blocks_per_CU=6 and registers=175. Shipped D=128 has smem_bytes=32768, blocks_per_CU=2 and registers=216.
LATER_GATES: row profile and the two paired wall sessions were NOT RUN because the strict gate failed. No wall or speed claim is made.
CODE_READ: the P-to-bf16 conversion at current line 462 is the next named site; its single float32-P prediction is recorded in `code-read.md`. No prediction build was started.
ARTIFACTS: `build/` contains the build record; `sweep/` contains flag0, flag1, invariant, comparison, gate, and session stamps; `occupancy.txt`, `compare-r142.json`, and `session-summary.json` are compact derived records; `scripts/` contains the portable drivers.

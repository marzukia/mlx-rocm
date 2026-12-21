# R144 terminal

STATUS: STRICT_SWEEP_FAIL; VALUE_INVARIANT_BY_CODE_READ; FLAG_OFF_INVARIANT_PASS; ROW_PROFILE=NOT_RUN; WALLS=NOT_RUN; NO_FURTHER_BUILD.
CORRECTION: VALUE_INVARIANT_BY_CODE_READ; the build is a no-op (cost 183 s); the site is dead by reading, not by measurement.
PROVENANCE: source head `89b39a4b1fb1fa91523c153d5bbca00fe922ff36`; wheel MD5 `5fb3dee0c7682c98bb443c9a7b23d135`; build rc=0 in 180 s; successful invariant-first session rc=1 in 3 s; total measured elapsed=183 s. The first flag0 attempt hit an LLVM disk-quota I/O failure in 1 s; the retry used `TMPDIR=/var/tmp`.
INVARIANT: all 11 flag-off cases are byte-identical to the R124 bank; shipped_invariant_pass=true. No latent shipped-path defect is reported.
STRICT_SWEEP: 0/8 launched cases bitwise equal to flag0; 8 launched failures; 3/3 named controls passed; same-wheel=true and all input digests match=true.
R142_COMPARE: all 11 R144 flag1 output digests are byte-identical to R142; identical digests are expected for a value-level no-op and are not a falsification. See `compare-r142.json`.
OCCUPANCY: the re-tile before growth measured 5 blocks_per_CU in R124/R135/R138; growth took it to 3 blocks_per_CU in R142/R144, a launch-capacity loss. The R144 D=128 re-tile retains requested_batch=4 and chosen_batch=4, staging_bytes=10240, smem_bytes=18944, measured blocks_per_CU=3 and registers=117; the R142 wheel measured 101 registers at the same occupancy. Re-tile D=64 has smem_bytes=9472, blocks_per_CU=6 and registers=175. Shipped D=128 has smem_bytes=32768, blocks_per_CU=2 and registers=216. The "3 vs shipped 2" sentence is a comparator switch, not a refutation; blocks_per_CU across different tile shapes cannot price work per block, and the arm with more blocks_per_CU is slower. R142/R144 ran no walls.
LATER_GATES: row profile and the two paired wall sessions were NOT RUN because the strict gate failed. No wall or speed claim is made.
CODE_READ: the P-to-bf16 conversion at current line 462 is the next named site; its single float32-P prediction is recorded in `code-read.md`. No prediction build was started.
ARTIFACTS: `build/` contains the build record; `sweep/` contains flag0, flag1, invariant, comparison, gate, and session stamps; `occupancy.txt`, `compare-r142.json`, and `session-summary.json` are compact derived records; `scripts/` contains the portable drivers.

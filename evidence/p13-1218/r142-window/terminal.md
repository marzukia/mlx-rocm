# R142 terminal

STATUS: STRICT_SWEEP_FAIL; WINDOW_GROWTH_DID_NOT_CHANGE_OUTPUT; LATER_GATES=NOT_RUN; NO_FURTHER_BUILD.
PROVENANCE: source head `43715b5d398c0ab8ce8a7e56c8889bd81ec47854`; wheel MD5 `113335974b59c6c1855f6881a8114914`; build rc=0 in 181 s; strict sweep rc=1 in 2 s; total measured elapsed=183 s.
STRICT_SWEEP: 0/8 launched cases bitwise equal to flag0; 8 launched failures; 3/3 named controls passed; same-wheel=true and all input digests match=true.
OCCUPANCY: re-tile D=128 retains requested_batch=4 and chosen_batch=4, staging_bytes=10240, rounds=2, q_region_bytes=8704, kv_sh_bytes=4352, smem_bytes=18944, measured blocks_per_CU=3 and registers=101. Re-tile D=64 retains batch=2 with smem_bytes=9472 and measured blocks_per_CU=6 and registers=160. Shipped D=128 remains smem_bytes=32768 with measured blocks_per_CU=2 and registers=164.
R138_COMPARE: all 11 R142 flag1 output digests are byte-identical to the corresponding R138 digests; the window growth did not change the failed outputs. See `compare-r138.json`.
LATER_GATES: the flag-off R124 invariant, row profile, and two paired wall sessions were NOT RUN because Cloudy's stop-at-first-failed-gate rule fired at the strict sweep.
CODE_READ: `scale_reg` ownership is the selected suspect; the single discriminating prediction and the P-to-bf16 fallback site are recorded in `code-read.md`. No prediction build was started.
ARTIFACTS: `build/` contains the build record; `sweep/` contains both arms, arrays, comparison, gate, and session stamps; `occupancy.txt`, `compare-r138.json`, and `session-summary.json` are the compact derived records; `scripts/` contains the portable drivers.

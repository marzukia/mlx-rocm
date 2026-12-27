# R174 terminal — Cloudy full-set ruling

STATUS: R174_FULL_SET_RULED; R4=VOID_AS_LEVER_VERDICT; GRADED_SHAPE=OFF_ROUTE; NO_PERCENTAGE_PUBLISHED.

PROVENANCE: clean source head 4dcfe616a825f284390d59f0a571ffb9281fb2ca; wheel 32c6a54a519db2284e904e3bfd73d6d8; build rc=0 in 57 s with git_head and empty git_status_porcelain recorded. FUSED_UNPACK was unset for admission and paired wall; the mechanism-only pair used FUSED_UNPACK=1 on both arms and is labelled separately.

ADMISSION: rc=0 in 9 s. Control stream 3cb65cad26f0a517 and logits db90f0326f0b0c001bde9c943805ac8646ecc875015cd7b23486d16c145c2fc4 reproduced exactly. The 142.8753670770675 ms control wall is a session label, not a build rejection. The old 150.6107-152.2531 ms band is labelled as the 3c4975f2/d673edea wheel family, never a universal floor.

R1 GAP-120: ACCEPTED as SESSION STATE. Three independent control processes completed in 263 s with exact stream/logits. Together with the admission process, the flag-off wheel-32c6a54a set has n=4, range 142.8753670770675-148.75833690166473 ms, median 146.17855451069772 ms, and 5.8829698245972395 ms median-level span. Regime: graded reading wall, flag-off wheel 32c6a54a, admission plus three spaced control processes. All four are bit-exact. Absolute walls are not comparable across wheels; a per-wheel band is required.

R2: CAUSE_II is REFUTED for the trace-measured fields. Non-fused Cijk resource tuples match the accepted rows exactly. The occupancy-query difference is attributed to MLX_ROCM_R159, not the wheel. The no-card source path and MD5 are recorded in r174-r2/resource-card.md; the trace directory is a copied accepted-trace bank and has no session.env.

R3 SPLIT VERDICT: the fused route is PROVEN. Control grid.x=2048 versus candidate grid.x=128 gives 16 -> 1 launches per slab, with identical resource tuples. The shipped route is ABSENT: proper Kernel_Name CSV parsing found no qmm_wmma kernel in either arm. The executed mix is 129 affine_dequantize_packed_kernel launches (48.415645 ms control, 47.105275 ms candidate, profiled durations) plus 256 qmv_wide_kernel launches for the generated token. Instrument overhead is +5.5% per Cloudy; these are not wall figures.

R4 VOID AS A LEVER VERDICT: row-reuse route records are 0 in every candidate arm while [qmm-path] printed 8221 times. The 0.6800468545407057 ms and 0.011802883818745613 ms deltas compare executions of the same route. They are banked as the first paired-noise datum: identical bit-exact executions differ by <= 0.68 ms in the graded region, so a >= 10 ms effect is unmissable. This is not a funding fail.

FINDING: at the graded shape the job does not take the fused/WMMA matrix route. The live matrix cost is the dequant-to-full-width step feeding the dense CIJK GEMM. The packed-read family is reopened with executed kernel names attached; the WMMA row-reuse line is closed.

ROUTE-PRESENCE GATE: scripts/r174_route_gate.py checks the arm's own log or Kernel_Name trace and never the runner summary. The deliberate bad case has the flag set and the route forced off; it aborts with ROUTE_RECORD_ABSENT. Good log and trace cases pass.

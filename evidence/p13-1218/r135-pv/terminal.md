STATUS: R135_STEP2_SWEEP_FAIL; LAYOUT_CLASS_FALSIFIED; SHIPPED_INVARIANT_PASS; IDENTITY_NOT_RUN; WALL_NOT_RUN; BASELINE_NOT_RUN.
SOURCE_HEAD=f54c05ba61c1b025058ff9ca5ff4a8e563edd2db; WHEEL_MD5=94f009813905da05494cf91f9548ed17; BUILD_ELAPSED_S=179; SWEEP_ELAPSED_S=2.
STRICT_GATE: all nine launched cases must be bitwise equal to flag-off; 8 failed. d32, d96, and rows32 pass. FAIL_MAX_ABS: d64=0.2998046875; d128=0.425537109375; rows64=0.4033203125; rows128=0.408203125; rows512=0.38623046875; rows978=0.367431640625; heads_single=0.34619140625; heads_grouped=0.41064453125.
SHIPPED_INVARIANT: all 11 flag-off outputs are byte-identical to the R124 bank; invariant/session.env records gpu_used=false and rc=0.
ALLOCATION: retile before=4608 B/block, after=8960 B/block; 744 workgroups before=3428352 B, after=6662400 B. Shipped before=16384 B/block, after=24576 B/block. The values are recorded in session.log.
CORRECTION: separate S/V regions using SCORE_FLOATS+V_FLOATS on kernel and host; V_global=S_global+SCORE_FLOATS. The strict sweep falsifies the layout class despite the invariant pass.
PRIMARY_EVIDENCE: sweep/analysis.json, invariant/summary.json, build.env, candidate-build.log, session.log, session.env.
CLOUDY_NOTIFIED: fleet say with the strict failure, invariant result, and allocation arithmetic. No identity, row profile, wall, or baseline session started.

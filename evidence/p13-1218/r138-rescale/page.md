# R138 rescale-batch correction

STATUS: STRICT_SWEEP_FAIL. The shipped flag-off invariant passed 11/11 against R124, but the re-tile did not meet bitwise equality. Row profile, identity, and paired walls were not run.
PROVENANCE: source tip 890a863b55f08405fe02c1dbb5d37ad337d7edf6 on the R124 product base. Wheel MD5 e91103079fb250d037b8374f313ea9e0; build 181 s. The correction sizes the rescale batch from KV_sh and leaves dynamic SMEM unchanged.
ARITHMETIC: retile D=128 uses Q=8704 B, KV_sh=4352 B, and dynamic SMEM=13056 B. The old batch needed 10240 B and overran by 5888 B. The selected batch is 1, needing 2560 B over 8 rounds. Cloudy confirmed the source-derived 2560 B after initially dictating 3200 B. Shipped D=128 retains batch 4, needing 10240 B inside 16384 B.
GUARD: a deliberate bad batch=4 compile returned rc=1 and fired the fit static_assert at line 404. Both re-tile and shipped per-config arithmetic lines are present in the sweep logs.
SWEEP: the R123 harness contains 11 cases, eight launched cases, and three named controls. All eight launched cases failed bitwise equality; d32, d96, and rows32 passed as controls. Cloudy’s “9 launched” wording does not change the measured harness count.
INVARIANT: flag-off outputs are byte-identical to the R124 bank on all 11 cases; shipped_invariant_pass=true.
FILES: sweep/analysis.json and sweep/gate.json record the strict result. invariant/summary.json records the passing shipped gate. guard/command.txt and guard/failure.log record the compile-time guard failure. session.env records START and DONE and the unrun later gates.

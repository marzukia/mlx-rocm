STATUS: R138_STRICT_SWEEP_FAIL; SHIPPED_INVARIANT_PASS; ROW_PROFILE=NOT_RUN; IDENTITY=NOT_RUN; PAIRED_WALLS=NOT_RUN.
PROVENANCE: instrument_tip=890a863b55f08405fe02c1dbb5d37ad337d7edf6; wheel_md5=e91103079fb250d037b8374f313ea9e0; build_rc=0; build_elapsed_s=181.
COMMANDS: R138_EXPECTED_HEAD=890a863b55f08405fe02c1dbb5d37ad337d7edf6 <HOME>/r138-build.sh; <HOME>/r138_sweep_run.sh; <HOME>/r138_invariant.py <HOME>/r138-invariant. Raw logs are in candidate-build.log, sweep/*.log, and invariant/*.json; local paths are scrubbed to <HOME>.
ARITHMETIC: retile D=128 batch=1, staging=2560 B, available KV_sh=4352 B, rounds=8, dynamic_smem=13056 B. Shipped D=128 batch=4, staging=10240 B, available KV_sh=16384 B, rounds=2, dynamic_smem=32768 B. Cloudy confirmed the 2560 B correction at fleet 1047.
GUARD: deliberate bad batch=4 compile rc=1; static assertion at line 404 fired with rescale staging exceeds KV_sh. The check is compile-time, not a runtime guess.
STRICT_SWEEP: 8 launched cases failed bitwise equality; 3 controls passed. strict_sweep_pass=false. The harness has 11 total cases, not a basis for changing the measured launched count.
SHIPPED_INVARIANT: all 11 flag-off outputs are byte-identical to R124; shipped_invariant_pass=true.
LATER_GATES: row profile, identity, and two paired wall sessions were not run after the strict-sweep failure. No eighth patch or rewrite build was started.
PRIMARY_EVIDENCE: sweep/analysis.json, sweep/gate.json, invariant/summary.json, guard/command.txt, guard/failure.log, session.env.

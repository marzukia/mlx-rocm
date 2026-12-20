STATUS: R132_STEP2_SWEEP_FAIL; EXECUTION_PROOF_PASS; BLOCK_BOUNDARY_FRAMING_DEAD; NO_FIFTH_PATCH; NO_REWRITE_BUILD.
INSTRUMENT_TIP=51352cfc4f211c3f2dccc3b57c86e2b20e19dac1; INSTRUMENT=BM64_BN32_INSTRUMENT; FLAG_VALUE=2; WHEEL_MD5=cf90189d6d23c748def6f166c26f4897.
BUILD_ELAPSED_S=181; BUILD_RC=0; SWEEP_ELAPSED_S=2; CASES=11; BITWISE_PASS=3; BITWISE_FAIL=8.
EXECUTION_PROOF: all eight launched cases have output digests different from R124, R129, and R131. boundary_not_64=8/8; block_boundary_framing_dead=true.
FIRST_DIFFERING_ROWS: d64=25; d128=9; rows64=9; rows128=9; rows512=9; rows978=9; heads_single=9; heads_grouped=9. rows32=NO_DIFFERENCE; d32 and d96 are equal controls.
STRICT_GATE: all nine launched cases must be bitwise equal to flag-off; the gate failed. Identity, row profile, wall, and baseline were not run.
PROOF_FILES: proof/summary.json, proof/<case>.json, row-analysis/summary.json, sweep/analysis.json.
CLOUDY_NOTIFIED: fleet say with the strict failure, execution proof, and raw first-difference profile.

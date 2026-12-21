# R135 separate S/V storage test

STATUS: STEP2_SWEEP_FAIL; layout class falsified; shipped invariant passes. No identity, row-profile, wall, or baseline session ran.
SOURCE: commit f54c05ba61c1b025058ff9ca5ff4a8e563edd2db on candidate/r135-pv. Wheel MD5 94f009813905da05494cf91f9548ed17; build 179 s; sweep 2 s.
RESULT: d32, d96, and rows32 pass. Eight launched cases fail with the same max_abs values as R124, R129, and R131. All 11 flag-off outputs remain byte-identical to R124.
ALLOCATION: retile staging increases from 4608 to 8960 B per block and from 3428352 to 6662400 B for 744 workgroups. Shipped staging increases from 16384 to 24576 B per block. The arithmetic is preserved in session.log.
FILES: sweep/analysis.json and per-case JSON record the strict comparison and output digests. invariant/summary.json and invariant/<case>.json record the shipped-output invariant. build.env, candidate-build.log, session.log, and session.env record provenance and session stamps.

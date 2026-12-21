# R6 steady-state read

STATUS: R6_COMPLETE; NO_BUILD_PENDING_CLOUDY; LITERAL_CLASSIFIER=MIXED_STEADY_DEQUANT.

PROVENANCE: wheel 32c6a54a519db2284e904e3bfd73d6d8; source head 4dcfe616a825f284390d59f0a571ffb9281fb2ca; one phi4-mini process; six profiled reps; output gate disabled; rc=0; elapsed 8 s (07:25:08-07:25:16Z). Route-presence checks passed on the arm log first and the Kernel_Name trace second.

COLD REP 0: wall 1149.2610888089985 ms; hits=0, inserts=125, evictions=0. Kernel classes: dequant 129 launches / 48.509109 ms; dense GEMM 125 / 66.451587 ms; matvec 256 / 12.664537 ms; attention 95 / 29.719341 ms.

STEADY REPS 1-5: every rep has hits=125, inserts=0, evictions=0. Dequant is 3 launches per rep (0.0358-0.0377 ms), dense GEMM is 125 launches per rep (65.4264-67.1728 ms), matvec is 256 launches per rep (12.7259-12.8941 ms), and attention is 95 launches per rep (28.4322-28.6354 ms). Profiled walls range from 145.89344104751945 to 153.79048301838338 ms.

PRE-REGISTERED READ: the literal classifier is MIXED_STEADY_DEQUANT because steady dequant is 3 per rep, not exactly zero and not the cold 129-launch class. The observed near-zero steady dequant count and hits=125/inserts=0 support the capacity branch, but the residual 3 launches are disclosed and Cloudy's ruling is required. No build is authorized by this terminal.

RAW EVIDENCE: analysis.json contains every per-rep wall, counter, and kernel-class rollup; rollup.log contains the printed R6-REP records; route-log.json and route-trace.json contain the two gate results.

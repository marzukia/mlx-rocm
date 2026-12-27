# R162 terminal

STATUS: R162_GATE3_FUNDING_FAIL; BUILD=PASS; GATE1=PASS; GATE2=PASS; GATE3=FAIL; GATE4=SKIPPED; GATE5=NOT_RUN.
PROVENANCE: product commit 95e085ccac3b38eb863db3bffa9d80bf49b71322; wheel MD5 3c4975f2878b4c9d4e5cfd0b78f4a7b8; wheel version 0.32.3.dev20261221+95e085cc; build.env and per-arm records are under build-record/, resource/, and paired/.
PRICE: authorized cap 900 s; build 180 s; resource 9 s; paired 11 s; active phases 200 s; build start to paired completion 267 s. All values come from the recorded stamps.
GATE1: PASS. Control dynamic LDS 32768 B, occupancy-query registers 240, trace VGPR 240; candidate dynamic LDS 24576 B, occupancy-query registers 173, trace VGPR 176. Both arms have workgroup_x=128, SGPR=128, scratch=288, and occupancy-query blocks_per_cu=2. Dynamic LDS differs and candidate scratch does not exceed control scratch.
GATE2: PASS. Same-wheel control and candidate token streams and logits digests are identical. The shared stream is 3cb65cad26f0a517 and the shared logits digest is db90f0326f0b0c001bde9c943805ac8646ecc875015cd7b23486d16c145c2fc4. No dtype move.
GATE3: FAIL. Control steady n=9 median 150.610740063712 ms, spread 31.47614886984229 ms; candidate steady n=9 median 145.10087901726365 ms, spread 11.107546743005514 ms. Cold rep excluded. Saved time is 5.50986104644835 ms, below the required 10 ms; candidate median is above the 141.59 ms ceiling. Every steady rep has hits=125, inserts=0, evictions=0, effective_cap=6272581632; no steady rep is PATH_COLD.
BASELINES: control versus the shipping 151.137750 ms line is -0.5270099362880103 ms; control versus the older 7f741814 flag-off median 155.2205 ms is -4.609759936287986 ms. These are cross-wheel comparisons and are never averaged.
GATE4: SKIPPED. R161 metric validation is FAIL_ZERO: 746 PMC rows, 373 per counter, all values exactly zero. No occupancy division claim is made.
GATE5: NOT_RUN. Gate 3 failed, so the seven-face prefill battery was not started and no percentage is published in this terminal.
SCOPE: no PR, no merge, no vLLM operation, and no anchor change. The product commit is pushed on candidate/r116-retile; this evidence bank is committed separately on the same branch.
REPRODUCE: analysis.json is generated from the scrubbed build.env, resource logs and traces, and paired result JSON files. MANIFEST.md covers the bank; scripts/r162_resource.sh and scripts/r162_paired.sh are the drivers.

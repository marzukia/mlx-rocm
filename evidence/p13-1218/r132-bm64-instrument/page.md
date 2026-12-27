# R132 BM64/BN32 instrument test

STATUS: STEP2_SWEEP_FAIL; execution proof passes; the block-boundary framing is dead. No fifth patch or rewrite build was started.
INSTRUMENT: branch instrument/r132-bm64 at 51352cfc4f211c3f2dccc3b57c86e2b20e19dac1, flag value 2, label BM64_BN32_INSTRUMENT. Wheel MD5 cf90189d6d23c748def6f166c26f4897; build 181 s; sweep 2 s.
RESULT: d32, d96, and rows32 pass. Eight launched cases fail the strict bitwise gate. All eight launched output digests differ from R124, R129, and R131, proving the instrument executed.
ROW PROFILE: first differing rows are d64=25 and 9 for d128, rows64, rows128, rows512, rows978, heads_single, and heads_grouped. rows32 has no difference. Every launched case has boundary_not_64=true.
FILES: sweep/analysis.json and per-case JSON record the strict comparison. proof/summary.json and proof/<case>.json record digest differences and first-differing rows. row-analysis/summary.json records the independent row profile. session.env files carry START and DONE stamps.

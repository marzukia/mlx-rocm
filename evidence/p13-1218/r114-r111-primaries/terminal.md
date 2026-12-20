# R114 R111 primary bank

STATUS: R111_GATE_FAIL; CONTAMINATED_FOR_CLASS_PRICING. Canonical attempt3 is the clean basis; aborted attempt2 is retained for provenance.

IDENTITY: unprofiled token stream adc48af7fc0a03dc matches; logits digest control db90f0326f0b0c001bde9c943805ac8646ecc875015cd7b23486d16c145c2fc4 differs from candidate 347826768b691a2cc45301bfb21d9e0bf381aa81027eddf4f48fb0d393da5002.

BUILD: start 2026-12-20T20:50:16Z, done 2026-12-20T20:53:16Z, elapsed 180 s, rc=0, library md5 f45d6608e8e2ad667f30eb165babf61f, head 99aa7e5e9911d99aa10cd7130d5b4c5d54b7dcad.

SESSIONS: canonical attempt3 start 2026-12-20T20:55:28Z, done 2026-12-20T20:55:52Z, elapsed 24 s, rc=0; aborted attempt2 start 2026-12-20T20:54:27Z, done 2026-12-20T20:54:52Z, elapsed 25 s, rc=0. Total build plus both sessions is 229 card seconds.

CLEAN BASIS: divisor=9; largest inter-kernel gap; each selected pass has 666 prefill rows and 125 matrix launches. Attention control=34.894737 ms/pass, candidate=38.898481 ms/pass, fixed bar=31.00 ms/pass, bar_met=false.

UNTOUCHED MATRIX: the same Cijk kernel has 1503 launches in each arm, VGPR=256 and LDS=25600 in both. All-trace grid ratios are grid 163840=0.9665303033113309, grid 524288=1.0376766363022267, grid 98304=1.0096386573521536. Two grid shapes exceed the 0.03 movement threshold.

CONTAMINATION: maximum untouched-shape delta is 1.157877416666646 ms/pass over 12 trace windows. Attention bar margin is 7.8984807777777775 ms/pass, which exceeds three times the contamination; the session still cannot price a small margin.

PRIMARIES: results and raw contain all four arm result JSONs, env files, and rc files. Logs, session stamps, build stamps, both canonical kernel traces, per-arm exact-kernel rollups, and untouched-grid ratios are tracked here. MANIFEST.md and scrub-manifest.json verify the bank.

R114-SESSION-DONE failed=0 card_minutes=0

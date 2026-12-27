# COPE-4636: adversarial audit of the 80% decode floor ROUND 1 data terminal

VERDICT: HELD - all six audit targets re-derived from the banked files read this run; two identifier-hygiene findings in the banked raw files (a branch item, not a data defect).

Device line: RX 9070 XT (gfx1201, card 17095983104 bytes) on the card box; session 2026-12-27T11:02:48Z to 11:27:01Z; board wheel d8806df4c69ca198c3c94381d1788bf5 (tree head 5708a002), candidate wheel 258678eab6483d3b2f47af7492474aee (tree head c1a55be9, same wheel as the R453c round-2 bank).

## PER ASSERTION

1. Board arm (rebuilt wheel d8806df4) reproduces the published board rows within run-to-run spread: YES. Sources read: round1-analysis.json, evidence/p13-1218/r446-decode-battery/TERMINAL.txt on the record branch, evidence/p13-1218/BOARD-MANIFEST.json on the record branch, harness/pins/llama-anchors-9070xt-1209.json. The published rows (wheel 7561f768, 10 steady reps, median) vs the round-1 board arm (3 steady reps, mean of per-run medians): gemma 50.2585 vs 50.2530 (-0.011%), llama31 70.5369 vs 70.6969 (+0.227%), nemotron 50.2604 vs 50.2267 (-0.067%), qwen35 72.9058 vs 72.9874 (+0.112%), llama32 114.8922 vs 114.7143 (-0.155%). Every delta sits inside the published steady-rep spread for that face (llama32 spread 455.98 ms vs delta 6.40 ms; largest relative delta 0.227% on llama31, inside its 25.85 ms spread). Per-run medians recomputed from the 30 raw result JSONs match the analysis per_run values to under 0.5 ms (30/30). The wheel-md5 deviation from the banked 7561f768 is cosmetic: same tree head 5708a002, absolute rates reproduce.
2. Candidate arm consistent with the R453c gate-2 bank: YES. Sources read: gate2-analysis.json and gate2 raw files on candidate/r453c-round2-wide. The round-1 candidate wheel md5 258678ea equals the R453c wheel; the REPORT-cited already-measured numbers (mistral 91.86 lane / 92.17 gen, phi4 89.33 lane / 89.51 gen) match the banked gate2-analysis.json values (91.86007731467316 / 92.17, 89.33 / 89.51) exactly.
3. Paired diff significance, per face (candidate minus board, ms per rep vs its own 3-SE): YES, all five faces significant. Recomputed from the per-run medians: gemma -1706.74 vs 3-SE 16.02 (106.6x), llama31 -1215.46 vs 30.96 (39.2x), nemotron -1699.14 vs 9.19 (184.9x), qwen35 -1606.23 vs 1.62 (991.5x), llama32 -941.67 vs 15.93 (59.1x). The candidate wheel is decisively faster than the board wheel on all five faces.
4. Build stamps: YES. board-build.log: START 2026-12-27T10:57:00Z, DONE rc=0, tree head 5708a002, wheel version 0.32.3.dev20261227+5708a002; the md5/sha256 in the log equal the three stamp files byte-for-byte; the session R1_START line carries the same board md5 d8806df4 and candidate md5 258678ea. Gap noted in THE GAP: the wheel binary itself is not banked, so the sha256 is not independently verifiable from the record.
5. 30/30 arms rc=0 with per-run result files: YES. 30 R1_ARM_DONE lines, 0 non-zero rc; 30 run directories each holding one result JSON and one probe.log; 15 board probe logs carry MLX_ROCM_PACKED_WORD_OUTPUT=0 and 15 candidate probe logs =1; all 30 JSONs valid and complete.
6. Frozen prompt SHAs: YES. The session log carries exactly the five frozen SHAs (gemma 313a3374 and nemotron 313a3374, llama31 1e07be4a, qwen35 c0bbac32, llama32 913107d2), 30/30 run JSONs match their face's frozen SHA, and all anchors recompute from the frozen pin table (107.8, 103.9, 95.5, 133.2, 190.5), so every 80% line and margin in the REPORT recomputes from absolutes.

## COPES FOUND

- Identifier hygiene leak in the banked raw files (branch item): 60 of the 62 banked raw files carry unscrubbed SSH_CLIENT/SSH_CONNECTION env values with private-network addresses 192.168.1.80 and 192.168.1.88; the REPORT names the card box hostname "neon" twice. The r446-decode-battery bank (the immediate precedent) was content-scrubbed under a written scrub regime; this bank is not. Count only: 60 files, 2 hostname mentions.
- The REPORT labels board-build.log as the "Raw log"; it is an 8-line summary, not the raw build output. Minor mislabel.
- stream_bank_match is false in all 30 run JSONs; the banked R453c gate-2 raw files show the same false state, so it is a known protocol condition, not a new defect.

## REFUTED BY EXAMPLE

None.

## THE GAP

The rebuilt board wheel binary is not banked (stamps only), so the sha256 200ee58b... is asserted by the build log and the stamps, not verifiable from the record; the build "raw log" is a summary.

## CHEAPEST NEXT TEST

Scrub the 60 raw files and the two REPORT hostname mentions under the r446 regime and re-bank (expected: 0 private-address hits in the round-1 directory); separately, on the card box, re-run sha256sum over the wheel at /var/tmp/r453c-floor and compare against the banked stamp (expected: exact match, which would close the gap).

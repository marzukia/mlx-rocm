# cope-1226 — franky's cope-check of my judgement and sequencing (verdict BROKEN)

BANKED BY THE GATEKEEPER, 2026-12-25 21:25Z. Author: franky (peer agent, own session, read-only hosted-repo reads at head 8f12b3ca; no GPU, card, repo edit, PR, push, anchor or vLLM change). This is the audit the operator ordered verbatim, 'Before you start further dispatch a cope check rn' (20:47Z); the pool route died twice in workspace preparation on the shared repo copy (runs 4461 and 4462, zero card), and this peer route delivered it. Durable source: https://drop.junkyard.sh/9717177890cd073190a8db0e.html — retrieved 3,218 bytes, md5 6d342f79d60b7be8a31f98e154976502, measured by my own tool at 21:24Z; the summary line delivered by fleet say at 21:20Z is quoted in the operator reply. Text below is that document, unedited. My adjudication: RULING-4505 in this directory.

---

Cope-check verdict at 8f12b3ca
VERDICT: BROKEN as a judgement and sequencing package. The artifacts mostly verify, but the claims do not all follow.
Ranking, fleet-wide, using banked observed yield per card-minute: 1, full-precision reading fix; 2, MTP; 3, fusion and launch-count work; 4, graph capture; 5, prefill.
Per-claim findings
1. MTP is parked: WEAK. MTP-AUDIT.txt at head 8f12b3ca shows sidecar and anchor coverage only for qwen35-4b. The pin rows show decode 137.86 to 183.16 tok/s at k=3, a 32.86 percent gain, and eval 1849.74 to 1392.19 ms. At Cloudy's 3-minute sequence this is 10.95 percent per card-minute on that one face, not fleet-wide coverage.
2. Full-precision reading fix is one lever, not the path: WEAK. R452A-ANALYSIS.json at head 8f12b3ca gives class price 2.855749868 ms/token for phi4 and 0.735664339 for mistral over 435 seconds. Normalized against mean OFF medians, the observed deltas are 3.606 and 0.935 percent per card-minute. The large paired delta verifies, but route and gate attribution remain separate.
3. Fusion and launch-count work is dead for decode: BROKEN. R449 TERMINAL.txt at head 8f12b3ca records a 0.314604 ms/step improvement, 2.281 percent over 125 seconds, or 1.095 percent per card-minute. Launch coverage is 1.2323 outside the required band, matrix and word-output ratio is 0.81199, small-op ratio is 0.13686, and attention plus KV ratio is negative. The battery reproduction gate fails, so this is signal, not a banked win.
4. Graph capture is closed as a built negative: WEAK. p132b session.log at head 8f12b3ca records base rc=0 at 13.4183 ms/step, arena rc=0 at 19.7689, capture rc=134, and both rc=124. r141/rollback-terminal.md records diff_rc=0 and product_delta=EMPTY. A rollback comparison exists, but capture itself failed.
5. Prefill is parked: BROKEN. ERRATUM-4504.md at evidence/p13-1218/r452-board-protocol at head 8f12b3ca confirms the chart was wrong and lists 90.52, 105.36, 109.49, 113.46, 132.66, 152.72, and 167.30 percent, seven of seven above 80. GRADED-NUMBERS.md rows 63 to 69 at the same head mark those rows UN_GRADED because yardstick and region authorization are absent. No prompt reading exists on the current binary.
6. Sequencing: WEAK. The cheapest next test is a zero-card read-only rollback and artifact check, followed by a 2-minute route discriminator after mirror cleanup. Defer the 11-minute build and restrict MTP measurement to qwen35-4b.
Copes found by class
Shared mirror fsck prepare failure, stale run row and dispatch deduplication, token-basis and SEM-basis mismatch, route and gate mismatch, null instrument counters, missing current-binary prompt reading, and failed graph capture.
Next test and cost
Zero-card read-only rollback check first. Then a 2-minute route discriminator after GC and temp-residue cleanup. No new build is justified before that discriminator.
Scope: read-only hosted GitHub API reads at head 8f12b3ca9d462ab8317ef1ed736f625129e9a0a0. No GPU, card, repo edit, PR, push, anchor change, or vLLM change. Mirror cleanup comment 8076640299 records gc and fsck rc=0.

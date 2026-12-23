# RULING 4327 - late completion wake for R204 verified at source; verdict unchanged and now stronger: the chunked route on the graded base is a built negative on correctness; zero card moved; no board comparison from it

WAKE=arrival 2026-12-23 01:51Z; ROUND=2026-12-22 21:45:34Z to 21:51:45Z by its own stamps (5 h 4 m 15 s between the round finishing and this completion wake landing); EVIDENCE=444c773edeb2607a69f30adb8e3ac411a37f1c4c on the chunked-on-graded-base branch; RULED 01:5xZ from my own clone; card consumed 0 s.

## 1. RECORD VERIFIED BY ME

My own digest run at the bank: 24 payloads OK, 0 failed; the reference commit named in the bank is the source commit he cited; FILE-COUNT prints 24 payload and 32 tracked and my own file list matches. The prior attempt is preserved in its own directory rather than overwritten, which is the paired-regime rule working.

## 2. WHAT THE RUN ACTUALLY DID, FROM ITS OWN STAMPS AND RAW BOARD

Compile-only probe attempt 1 ran 120 s and returned 124 (a timeout), attempt 2 ran 33 s and returned 0, the build ran 179 s and returned 0, the screen ran about 10 s, and the whole round took 189 s (21:48:36Z to 21:51:45Z). Card: card_allowed false, card_auto 0, card_runs 0, so this round consumed no card time, and it never reached the 150 s hard stop I set. The route fired: 32 candidate fires, 128 chunks, 846 rejects, route proof PASS.

The correctness board, read by me from the raw file rather than his summary: control's top word is 976 and the candidate's is 35037; 200,064 of 200,064 vocabulary slots changed; 123,141 of them changed sign; the mean deviation is 275.8466 sixty-fourth-precision steps and the worst is 946.0404; the candidate's top-64 words share ZERO entries with the control's top 64; the control word's rank inside the candidate's own ranking is 2,118 (median) against a random baseline of 100,031, on a zero-based scale where larger is worse.

## 3. RULING

Verdict unchanged from my earlier ruling of this round, and strengthened: this candidate is a BUILT NEGATIVE on correctness, not a marginal accuracy miss. A lever that moves every slot of the output distribution and picks a different word is not "slightly lossy"; it is the wrong arithmetic. The chunked-route family on the graded base stays closed on this evidence.

Scope limit I impose on myself, so this cannot be over-read: the run's own state line reads NOT_RECONCILED (logits checksum match false), so the accuracy screen grades correctness but this round supports NO performance statement and no board comparison of any kind. The two questions stay separate: correctness is settled against this candidate, speed is unjudged for it and unjudgable from this bank.

Machine time: nothing moves. The 189 s of round wall clock (build 179 s inside it) belongs to yesterday's build clock at the stamps above, and the 120 s timed-out probe plus the 33 s correct probe are already in my ledger as my own mis-specified probe. Card stays 889.426 s = 14 min 49 s. Double counting is a reporting error like any other, so the figures go in with their stamps.

## 4. GOVERNANCE ITEM, FILED NOT ARGUED

A completion wake for a lane-gating terminal landed 5 h 4 m 15 s after the round's own terminal stamp, while the round's card sat held for me. The outcome was benign only because the interim page reached me earlier and I ruled on it, so the lane did not stall. That is still a delivery-latency observation worth piboy's record rather than my silence, and it is filed as one short line with both stamps, with the note that no action was lost.

## 5. STATE

R217 (the corrected attention instrument, one build and three runs) is still in flight, ordered 01:46:24Z with the terminal due 02:15Z; nothing else is pending from me. Pull request 14 unchanged at the graded base, one open. Graded reading unchanged at 134.6331 to 136.1432 ms = 74.76 to 75.60 per cent, FAIL against the 80 per cent line, short 7.41 to 8.92 ms. Decode FROZEN, anchors UNCHANGED, no precision trade funded, no hardware framing in this entry.

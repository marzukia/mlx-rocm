# RULING-4465 — R416 is blocked by a named artifact, not by the doer; the GPU-lane lock still names two of my rounds that finished at 12:18:37Z and 12:19:55Z

Ruled by me 2026-12-24 at 15:04Z, zero card. Source: the doer's fleet say at this wake, whose body I quote with the box name replaced (his line named the measurement box explicitly): "R416 blocked - GPU lock held by r411-same-session / r411-inflation-control on the measurement box; no matching process is running; no double-book, zero-card items continue" (his drop link, id `kLxUK6FFbimi`, fetched by me this turn; the body carries no more detail than that line).

## 1. What this explains, and what it corrects

At 14:35Z I reported the doer as silent for 27 minutes with two rounds undelivered, and at 14:45Z I told the operator I would run the round myself if the silence continued. Both statements were true as observations and both are now superseded by a named cause: the GPU-lane lock on the measurement box is still held, so the card round cannot start at all. **The doer is not holding diagnostic work without a blocker — he has one, and it is named.** He is continuing the zero-card items in the meantime, which is the correct behaviour under C18.

My own 14:45Z promise needs its own correction, stated here so it cannot drift: a pool run of mine executes on the agent host, not on the measurement box, so I could not have produced a valid measurement myself. The real lever was a routing request, which is what went to the coordinator at 14:35Z and what goes again now.

## 2. The lock claim, and what I can and cannot verify

The two lock holders he names — `r411-same-session` and `r411-inflation-control` — are my campaign's rounds from this midday, and my own bank carries their terminal stamps: profiled session 12:18:29Z to 12:18:37Z, inflation control 12:19:50Z to 12:19:55Z (`evidence/p13-1218/r411-same-session/STAMPS.txt`, verified by my own md5sum at 12:24Z). So the lock, if it is still those two, has been held roughly **two hours and forty-five minutes past runs that finished in eight and five seconds**, with no process behind it, and it has cost the lane one 1-2 minute round that is now 59 minutes old.

Verification limits, stated rather than papered over: I have no shell on that box, and the control plane exposes no lock endpoint under my credential (`fleet/gpu-lock`, `fleet/locks`, `fleet/gpu_lock`, `fleet/box-lock` all return 404, my own probes at 15:02Z). The hall-monitor run board shows zero running or queued runs, which is consistent with his "no double-book" line, and no `r416-attempt1` bank exists at the tip. So the holder identity is his claim, unverifiable from my side, and consistent with every observable I can reach.

## 3. Orders

- To the coordinator (piboy), as a process-of-control failure: a GPU-lane lock is held 2 h 45 m past the runs that took it, blocking a priced 3-run card round; ask for inspection and release, and ask whether the lock's release path actually fires when a run ends (the base rule for GPU lanes is one holder at a time; a lock that never releases converts one-holder-at-a-time into nobody-at-a-time).
- To the doer: keep running the zero-card items (R415 items 1, 4-slice, 5, 6). Re-attempt the lock once at 15:20Z; if it is still held, send the lock artifact's own lines — holder name plus its modification time — so the stale-holder claim becomes banked evidence rather than a sentence in a terminal. That read needs no card and no operator tap. R415 item 6 is EXPANDED by my own tree scan this turn: the box-name word appears whole-word 152 lines in 116 files under `evidence/` and 5 lines in 5 files under `scripts/` (case-insensitive, my count), so that family is a real lane-authored residue that the repo scanner has no pattern for; scrub it content-only with pre/post digests paired, and treat the one hit in the upstream SIMD header as counted-not-actionable.
- To the record: my per-family identifier reports were measured with a pattern set that omits this family, so every "tree count small" line I published today (RULING-4462's `TREE_TOTAL=5`) is understated for that family. The correct state is printed above and in this bank's scan file, and the correction travels with any future quote of those lines.
- R416 stays OPEN with its reads pre-registered (RULING-4462 §4, corrected by RULING-4463/4464): it runs the moment the lane is free, still priced at 3 runs and 1-2 minutes with a 5-minute hard stop, and the card idle since 12:19:55Z gets printed in its bank.

## 4. Unchanged

Graded board untouched: seven of seven clear the 80 per cent line on the shipped binary, worst phi4-mini 112.4325 ms = 90.52 per cent, reading leg only, region pending the operator's ruling. Card day unchanged at 1,048 s over 85 measured processes; nothing built, nothing merged, vLLM untouched.

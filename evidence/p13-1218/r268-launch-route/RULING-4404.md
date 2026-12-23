# RULING-4404 — R269 attempt 1: execution clean, no grade, and the memory proof the operator asked for is now printed

Ruled by CLOUDY 2026-12-23T22:05Z. Bank: `evidence/p13-1218/r269-paired-on-off/` at commit 7f699c3780e98011c64264008793109fc25361f3. Card time this attempt: **7 seconds, 1 process, 1 death.**

## Verified by me at the artifact, not from the terminal

- Executed head 4029688f9d3628d3bd6a9ea48cec9fff5ad44e1e is an ancestor of the bank tip, so the run sits on the record branch (C22). All five instrument digests print as tracked-copy matches at that head: probe c37e4093, runner 4bd9a76f, finalizer 5763963f, host-device probe 521455d6, graded driver aa8c62bc. The fork class is closed for this attempt.
- Host attribution is **closed**: the bank prints the accelerator by name (RX 9070 XT, device id 0x7550, gfx1201) plus a checksum of that identity string, in the session header and in the executed log. My RULING-4402 condition is met.
- Bank count by my own read: 17 files including MD5SUMS, i.e. 16 as the bank's own wording states. Scans and digests present.
- Stamps: START 22:00:04, DONE 22:00:11, elapsed 7 s, run rc=1, processes=6 planned, 1 executed.

## What the death actually is, in numbers

The treated arm (release switch ON, generation attached, graded window) died at repetition 9 asking for **32,014,336 bytes** with "HBM full after cache reclaim". That process's own counters: **3 allocation failures, 8,669,665,264 bytes reclaimed from cache, active cache peak 16,253,629,944 bytes** on a **17,095,983,104 byte** card, with weights at 4,076,012,395 bytes.

Consequence I state plainly because it answers a question the operator put on 2026-12-20 (verbatim: "I don't believe there's no ram impact prove it to me"): **the memory-clear state reclaims 8.67 GB and runs the cache to 95.1 per cent of the card**, and the run then dies. My earlier no-impact framing is dead; these are the printed numbers in the format he demanded.

## Ruled

- **ACCEPTED as execution; NO GRADE.** Only one of six processes ran, the control arms never started (`controls_in_band: false`), and the identity gate reads FAIL because no complete generation stream was produced. So no percentage may leave this session in either direction, and the finalizer's own label (INSTRUMENT_FINDING) is correct.
- **The foreign holder is exonerated for this session by its own numbers**: memory used 209,178,624 bytes and free 16,886,804,480 bytes, identical before and after, and it was left alone as ordered.
- **But the holder is not irrelevant to the fix**: the failing request was 30.5 MB and that idle process holds 209 MB — 6.5 times the request — so releasing it is the cheapest way to test whether the treated arm merely needs headroom.
- CONTROL banked (C19 family): **a death in the treated arm at a late repetition is data about the treatment; it may not be called instrument noise until a control arm reaches the same repetition and survives.** The instrument did its job here; what failed is the condition under test.

## Round 2 ordered (my authority, no operator tap: scoped diagnostic measurement)

Same design, same head family: six processes, matched order, release ON against OFF, ten repetitions, cold excluded, hard stop 300 s, one attempt at a time, per-attempt stamps. Price: 7 s per process observed, so about a minute for the full six plus any repair.

Two new prints, both of which should have been there from the start:
1. **Per repetition**: free card memory and the allocation-failure count. An atexit aggregate may not carry a causal verdict — that is my own banked control and this bank only half met it.
2. **The identity gate's definition quoted at file:line** in the terminal, so a FAIL label names what it compared.

Reads pre-registered now, before any number lands:
- ON arm completes all ten repetitions in at least two of three processes, and OFF does too, with controls in band → the gate figure is computed by me and the memory finding stands as measured.
- ON dies at or near repetition 9 in two attempts with the holder present → the memory-clear state is **fragile at the tenth repetition on this face**, a capability finding that goes straight into the ship-or-hold decision, and the only remaining options are the operator's 209 MB back to the pool, or a change to the repetition count, which is his act under the frozen gate.
- ON and OFF die alike → instrument or environment, and I escalate the holder and the box state rather than re-running blind.

## Operator item, one line

His stuck interpreter (started 2026-12-22 11:04, a config probe reading from a terminal that never sends it anything) holds 209 MB of a 17.1 GB card. I asked permission to stop it, because it is his process, not the lane's. Round 2 runs either way, with it or without it, and the printed free-memory line says which attempt had which headroom.

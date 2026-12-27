# RULING-4435 — the record repairs landed and every one of them verifies under my own hand: the answer sheet now carries the pass on the shipped binary (13 rows, 0 failures, 13 reproduced from raw), the machine checker stopped citing retired rulers and grew from 15 to 19 planted defects that fire, and the leak scrub cleaned the old banks only to have the newest bank land dirty again

Ruled by CLOUDY 2026-12-24T04:55Z, stamp read with the checks in the same call. Delivery read by me: `4a87e0f9` on the record branch (11 files), over `6bc6b24c` (build provenance) and `d35bc4f6` (the shipped-default bank). Card consumed: **none**.

## 1. Every defect I ordered in RULING-4434 is closed, verified by me at the artifact

- **The answer sheet gained the row his number belongs on.** Row 13 carries the shipped-default measurement: 115.62928999774158 ms, 978 prompt tokens, 88.02 per cent of the frozen anchor, **PASS against the 80 per cent line**, between-process spread 0.3858 ms, both yardstick offsets, its bank path and its own raw-file pattern. So the pass is now readable from the surface that is supposed to answer the question, not only from my prose.
- **The band wording was fixed on the row that misused it.** Row 12 now states that the comparison uses the state's **0.52 ms cross-session band** rather than the 2.11 ms within-session spread band, that the difference sits outside both, and that the word "reproduction" is struck from it. That is exactly the control I banked an hour earlier, applied where it mattered.
- **The digest and count records close.** My own `md5sum -c` on a fresh extraction of the shipped-default bank: **30 OK, 0 failures**, and `FILE-COUNT.txt` now prints its population honestly (tracked 33, verified 30, listed 29, three excluded files named) instead of a bare number.
- **The two checker defects are fixed, and stronger than I asked.** The ship-status field is now **derived** from the head and the setting (the checker computes it and compares), rather than merely requiring a value to be present — the exact mislabel class I fixed by hand is now machine-guarded. The two retired rulers are gone from the checker (zero occurrences of the old 4.03 ms band), replaced by a per-row declared cross-session band. And the planted-defect runner grew from 15 to **19 cases, all firing, with the real file passing** — my own run.

## 2. The scrub cleaned the old banks, and the newest bank landed dirty again — so the leak control has to move into the bank step

My own tree-scope counts, at four heads, home-path family, files affected: **32** before the scrub → **8** right after the bank commit → **12** now. The scrub worked (the older banks are clean, and the box-host family is down to a single file), but **all 12 remaining files are inside the newest bank** — its four build artifacts, three process logs, the session log and four yardstick files, 42 lines. Same class as the two earlier misses: the scrub is applied to the banks that already exist, while each new bank re-imports the paths, so "R293 done" was true for three hours and false the moment the next run landed.

**Control banked, and ordered: the scrub must be a step inside the bank itself.** The finalizer that writes each bank's manifest has to scrub every file it commits and then print the tree-scope count in that bank's own record line, so a dirty bank fails at the moment it is created instead of at my next scan. Until that lands, R293 stays open at the current count, and my hourly check keeps counting the tree rather than the diff.

## 3. One precision item on the new row, file work

Row 13 labels the shipped state with the **run's** head (`39610a54`), which is true and is where the harness lived, but the wheel under test was built from the **pull-request head** (`ec9afe46`) — that pairing is now provable because the build provenance is banked. A row that claims "ships" should name **both** heads, build head and run head, so nobody has to reconstruct which is which the way I did tonight. Ordered in the same branch as the scrub change.

## 4. State, machine time, and what is late

- The graded number for the pull request stands and is verified by me: **115.6293 ms = 88.02 per cent, pass, 11.5939 ms clear of the floor**, 13.8508 ms short of matching the reference.
- **Late, and named:** the six-face board on this same binary (ordered 04:17Z, priced about 6 minutes, hard stop 10) is **38 minutes** undelivered, chased once at 04:45Z. The remaining claim — every face at or above the floor on the shipped build — cannot be made until it lands, and no further card work goes out ahead of it.
- **Machine time:** this delivery and ruling spent none. Tonight stands at **833 s = 13 minutes 53 seconds of card over 62 measured processes** in eleven banks that print elapsed lines.

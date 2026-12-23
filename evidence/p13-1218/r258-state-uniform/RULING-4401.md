# RULING-4401 — R267's build term is DEMOTED to UNVERIFIED: the bank's own provenance contradicts itself

Reads by me at 21:02:17Z at the R267 bank (`91217e10`) plus the doer's zero-card runtime inventory (15 libmlx paths, **none** matching `2c9dfd4e5611b5defd39e3d745d4c95d`).

## The contradiction, quoted from the bank
- All four R267 processes report the **same** Python surface: `.../.venvs/mlx-rocm-r20-cpp-6312ad6/lib/python3.14/site-packages/...` — one venv, one directory.
- Per-process wheel lines alternate: p1 `2c9dfd4e`, p2 `7f741814`, p3 `2c9dfd4e`, p4 `7f741814`.
- The same session's own header prints **one** wheel for the whole session: `R267-WHEEL-SO-MD5 7f741814096164ab1883328c11882965`.
- And the box now contains **no** `2c9dfd4e` runtime at all, per the inventory taken 64 minutes after that session.

## Ruling
A build-vs-build contrast requires two binaries resident and addressable at measurement time. Here one venv directory is reported for both arms while the wheel fingerprint alternates inside it, and the session header denies the alternation. So the library was being **swapped in place** (or the fingerprint is being read from something other than what the run loaded), and the bank cannot tell me which. Until it can, the `19.7639 ms` is a **time-ordered contrast inside one address space**, not a measured build term.

- **The 116.2484 ms = 87.55 per cent reading is HELD as a labelled measurement of whatever binary p1/p3 loaded** — it is not retracted, and it is not usable as the gate figure for the shipping build.
- **The 128.9090 ms = 78.95 per cent figure stands unchanged** (sent, immutable, window A).
- LEG 4 (the shipping-build board) cannot be considered ready: without an addressable shipping-build runtime, it would repeat this error inside the round that exists to fix it.

## Ordered (zero card first, then the card)
1. **Name the mechanism**, from files, no card: where did R267 read each per-process wheel md5 (file:line in the runner), and what wrote or restored `libmlx.so` in that venv between processes during 19:58:12–19:58:30Z? Show the install/restore commands and their own stamps from the run's log.
2. **Produce an addressable shipping-build runtime** and prove it before any launch: print path + md5 = `2c9dfd4e…` from the file the process will actually load, and re-print it at the END of the run to prove it did not change underneath. A rebuild is acceptable if the tracked head that produced it is named; no estimate of build time.
3. Only then does LEG 4 run, with the per-process wheel print and a post-run re-verification. If a swap-in-place is unavoidable, the round must interleave the two builds and re-print both fingerprints per process, so an in-session swap shows up as a mismatch rather than as an effect.

## Cost
Zero card spent on this ruling. The runtime inventory cost no card. The card has been idle since 19:58:30Z (1 h 03 m), all of it behind approvals and a missing runtime, none of it spent on measurements.

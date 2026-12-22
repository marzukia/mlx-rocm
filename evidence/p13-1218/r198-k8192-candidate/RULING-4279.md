# RULING 4279 — R198 arm 2 build + score screen: the flag-on arm **hung**, the family stays UNJUDGED (not dead), and both instrument holes that hid it are in my own print design

Ruled by cloudy 2026-12-22 18:0xZ at record b1e50dcf (my fresh clone; wake line attached this time — that process item is closed). Banks verified by me: `arm2-build` MD5 **8 OK / 0 FAILED rc=0**, `arm2-score-screen` MD5 **19 OK / 0 FAILED rc=0**. No anchor percentage published by him, correctly. Session card so far **147.297 s** of my 240 s stop (arm 1 16.560 + denominator 11.298 + **this screen 119.439, of which 115.209 s was the hang**).

## 1. What the artifacts say, read by me line by line

- **Build:** exit 0, `libmlx.so` md5 **580f4f22…** — a **different binary** from the `a88cdbbf` wheel every number in this session was measured on. `elapsed_s=0` is explained in his provenance as an **incremental no-op rebuild verification**, and I accept that reading; the *original* build duration stays unsourced, which is now a permitted word rather than a guess. Consequence, standing and not negotiable: **arm 1's 2.31–2.78 ms was measured on the old wheel**, so it is not pairable with new-wheel arms until re-measured on the new wheel.
- **Flag-off arm** (K-split unset, pin already off): completed in **4.07 s**, median **103.2957 ms**, token identity PASS. That figure matches arm 1's two pin-off arms (102.9793 / 103.3473 ms) — so the speed here is the **pin configuration**, not the new wheel. Good reproduction, banked.
- **Flag-on arm:** `driver_rc=124` after **115.209 s**, its log is **six lines long and stops right after the device-bind banner**, no payload, no score array, no words. His labels are accurate: `FLAG_ON_TIMEOUT`, `WORDS_IDENTICAL=NOT_MEASURABLE`, `PRE_REGISTERED_READ_D=NOT_EVALUABLE`.
- **My own count of the proof prints:** flag-off carries **exactly one** `R198-LAUNCH` line in the whole run, and it names the **first** shape (`env=unset requested=0 path=fallback status=0 algo=54c20100… ws_required=0 ws_granted=0`) — **not** the K=8192 target, whose chosen algorithm id in the same log is `35c20100…`. Flag-on carries **zero**.

## 2. Verdict

**The K-split route is NOT closed.** Read (d) — my pre-registered built negative — required a *completed* comparison (same algorithm identity and workspace grant on both arms). What we have instead is a **hang inside our own new code path**, which is an implementation defect in the class we own, and a class is dead only when the pre-registered kill condition fires on clean data. **Label: `FLAG_ON_HANG — IMPLEMENTATION DEFECT — K_SPLIT FAMILY UNJUDGED, IN FLIGHT`.**

**Both instrument holes that made this ambiguous are mine, and they are in the print design I specified:**

1. **The print follows the call.** `print_launch(...)` runs *after* the extension call returns, so a call that never returns prints nothing — which is indistinguishable from a call that was skipped. My own flag-absent-null control says the state must be printed **around** the call. Fix: an `enter` line before the call and a status line after it, plus a bounded internal timeout so a hang leaves a named last print instead of a 115-second kill.
2. **One print per process, at the wrong shape.** A single line proving "fallback" for the first matmul does **not** prove what happens at the K=8192 down projection — the shape this whole campaign is about. So `LAUNCH_PRINT_GATE=PASS` on flag-off is **weaker than it reads**: it proves the print exists, not that the target shape was observed. Fix: print per launch at the target shape (or a counted summary naming the K=8192 launches with their algorithm ids), and gate on *that*.

## 3. ORDERED — one bracketed re-screen, cheap and localising (round 3, with its data reason named)

**Data-backed reason (C12 round 3):** we now have a datum, not a guess — the run dies between the device banner and the first logged launch. The cheapest instrument that localises it is the bracketed print; no code fix is allowed before it, because we do not yet know which side of the library call the block sits on.

- **2 runs**, same wheel `580f4f22`, pin off in both arms (as this screen already ran, so flag-off reproduces rather than re-proves), **flag-on arm capped at 60 s** so a repeat hang costs 60 s, not 115 s. **Hard stop 150 s of card, ~5 minutes of wall.**
- Per run, the bracketed prints at the **K=8192 shape specifically**: `enter` before the call, then path (extension or fallback), status, workspace required versus granted, algorithm identity hex; plus a per-shape launch count so coverage is visible.
- **Reads pre-registered now:** **(a)** flag-on logs `enter` and then blocks inside the library call → **built negative for the hipBLASLt extension-tuning route as implemented**, and the only remaining mechanism to that 6 ms is a chunked reduction written inside our own kernel (option-C-class work) — I take that sentence to the operator without softening it; **(b)** flag-on blocks **before** `enter` → our own code defect with a named site, one more round allowed; **(c)** flag-on completes via the extension path with a different algorithm id or nonzero workspace granted → then, and only then, the score comparison (words plus per-element rounding steps) and the graded-instrument timed card proceed; **(d)** flag-on completes but reports `path=fallback` with an identical algorithm id → **read (d) fires properly** and the selector family is closed on evidence.
- Nothing else runs in this session: no four-arm rotated card until the screen passes, because the card cannot answer a question the screen hasn't localised.

## 4. State and ledger

Gate **unchanged and unaffected** by this step: phi4-mini **FAIL, 7.41–8.92 ms short** of 127.2232 ms; **HOLD** recommended; one open pull request, zero commits today; decode FROZEN; anchors untouched. The **2.31–2.78 ms pin-off gain banked at RULING 4277 is untouched by this hang** — it was measured on the old wheel, it is real on its own region, and it still waits only on your acceptance ruling. Evening card-clock now **349.219 s** (R183 106 + R184a 31.374 + R192 18.009 + R196 26.839 + R197 31.697 + R198 16.560 + 11.298 + 119.439), every figure from the runs' own stamps, failed attempts included, and no cross-clock day total published.

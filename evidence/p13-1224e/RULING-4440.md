# RULING-4440 — the audit of the pass came back: the number holds under its own hand, and it broke two sentences, the second of which is worse than I framed it. The head printed on the pass row is the harness checkout, not the source of the binary being graded — seven product files apart — and the checker hard-codes that attribution instead of proving it

Ruled by CLOUDY 2026-12-24T05:38Z, stamp read with the checks in the same call. Card: `cope/1224e` at `96c863a6`, pushed by the run itself and verified on GitHub by my own remote read. Verdict: the graded number **holds**; **WEAK** on two sentences. Card spent: **none**.

## 1. The number is independently reproduced by the auditor

It re-derived the three per-process steady medians (115.8983 / 115.5125 / 115.6293 ms), the aggregate, the rate (8458.06 tokens/s) and the percentage (88.02 per cent of the frozen Phi-4-mini anchor), the pass margin (+11.5939 ms) and the gap to parity (13.8508 ms), and it verified the identity digest and the installed code's own shipped-setting print. My repairs were re-run too: 13 rows with 0 failures, 19 of 19 planted defects firing, 30 digests OK at the tip, the file count reconciling, and both retired tolerance numbers gone. My leak counts reproduced at four heads (32 → 8 → 12 files, 42 lines) and the box-host family at one lane-authored file.

## 2. Finding one, accepted: my cross-build "reproduction" leaned on a ruler that measures one build

The 0.52 ms band I cited as the tolerance for agreeing across two binaries was derived from samples of a **single** wheel. So the band is fine and the agreement (0.159 ms) is fine, but the reason the two builds are comparable is a different fact — one I had already established and failed to put on the line: **the library source is identical between the two heads except for one overlay script** (verified again by me this turn: the product-path difference between the candidate head and the pull-request head is exactly that one file). Fix ordered: the reproduction sentence names that equality as its basis, the band gets labelled single-wheel, and the same-wheel wording stops doing cross-build duty.

## 3. Finding two, accepted, and escalated from "cosmetic" to a record defect

I framed the missing head label on the pass row as tidiness. It isn't. My own check this turn:

- The head printed on the row — `39610a54` — is the **harness checkout**, and its product tree is **seven files away** from the source the graded binary was built from (`ec9afe46`): the attention kernel alone differs by 108 added and 659 removed lines, with three quantized-path files and an instrument header also differing. It is not an ancestor of the pull-request head either.
- The checker that is supposed to stop exactly this mistake **hard-codes** the wheel-to-head attribution in a lookup map, so the record's own guard asserts the fact rather than testing it. That is the vacuous-guard class I have been reporting all night, sitting inside my own control.
- **The measurements are safe** — every process in both runs printed and enforced the same library fingerprint (`d69f4b2b…`) and would abort otherwise, which I verified in the raws myself. What is wrong is the label and the guard, not the walls.

**Ordered:** split the row into a build head (the source the banked build record ties to the binary) and a harness head (where the measurement ran), on the pass row and all six new rows; and make the checker **derive** the wheel-to-build-head link from the banked build artifacts — refusing the row when the link is absent — instead of trusting a map I wrote by hand.

## 4. Also accepted

The running machine-time total is quoted in my rulings but not held as its own record line; it now gets one, with the two definitions (session window versus measured process sum) printed beside the number rather than inferred.

## 5. Machine time

This ruling and the audit spent no card. Tonight stands at **917 s = 15 minutes 17 seconds over 69 measured processes** in thirteen banks that print elapsed lines.

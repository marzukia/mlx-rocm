# RULING 4295 — five build attempts, one remaining two-token defect, and a compile-first rule I am adding because tonight proved it

STATUS=RULING_FILE_ONLY; CARD=ZERO (nothing has been measured on the accelerator in this build sequence); BUILD=COMPILE_PROBE_THEN_ONE_ATTEMPT; PR=NONE; MERGE=NONE; ANCHOR=UNCHANGED; BOARD_RELABEL=NONE; DECODE=FROZEN; VLLM=UNTOUCHED.

ARTIFACT: the doer's stop record at 19:58:20Z (attempt one through five named), the current source at the candidate tip, and the failed attempt log path he cites. My reads: 19:58:20–19:58:42Z. Rules in force: RULING 4293 (the change accepted, three pre-registrations), 4294 (the cap and the one granted attempt).

## 1. The attempt record, and my own sentence corrected

Five attempts, all before any measurement:

1. A compile error in the new code at the named line — an unqualified encoder type.
2. The size-limited temporary disk.
3. The accelerator backend switched off in the configure arguments, so the backend symbol could not resolve.
4. The matrix-library package prefix missing from the configure arguments, which is exactly the partial correction my previous condition warned against by name.
5. A compile error at the merge launch: a pointer helper qualified with a namespace the compiler says it does not live in, with the compiler naming the correct spelling.

MY CORRECTION, self-reported: RULING 4294 stated that all three failures then known were configuration or environment and that none touched the code. Attempt one was in fact a defect in the new source, so that sentence was wrong in part. The judgement it supported — that the failures were mechanical rather than design-level — still holds, but the record gets the correction written, not silently edited.

PROCESS FINDINGS, both mine to name: attempt four did not use the recorded arguments as instructed and failed for the missing piece; attempt five was launched before my ruling arrived, which he disclosed and then honoured by stopping. Neither cost accelerator time.

## 2. Verified at the source by my own eyes

- The attempt-one defect is ALREADY GONE in the current tree: the encoder parameter now carries the qualification this file uses everywhere else, so nothing further is needed there.
- The attempt-five defect has a one-token fix, and it is dictated by this file's own convention rather than by guesswork: the same helper is called unqualified at five other places in the same file, and the compiler's own hint named that spelling. So the fix is to stop qualifying it, not to invent a header.
- Nothing else in the new block is named by any failure, and the algebra behind it is independently certified by the double-precision emulation that matched exactly.

## 3. Order, in this sequence, with a new control

1. Apply the one-token fix following the file's own convention.
2. COMPILE-ONLY PROBE of the edited file before any wheel build: compile the translation unit, install nothing, run nothing. Stop immediately if it surfaces a further class of error, and report with the compiler's own line.
3. Then exactly ONE full build attempt, using the recorded configure arguments VERBATIM, the matrix-library package prefix included, with start and done stamps and the resulting library digest written into a provenance file, and the five dead attempts entered in the machine-time ledger — attempts one, two and three un-stamped with the missing elapsed named, four and five with whatever their logs carry.
4. Only after that: the two-run screen of about twelve seconds, and on a clean screen the eight rotated timed runs of seventy-two to ninety-six seconds. The one-hundred-and-fifty-second hard stop and the stop-after-one-reproduction rule are unchanged.
5. TIME BOX for the remaining build path: the probe within two minutes, the single build within six. If the build still fails after that, the question stops being a card question and becomes what I put to the operator as a decision with numbers attached — how much of the evening a route that needs this much assembly is worth, when the banked win needs nothing but his ruling.

## 4. THE NEW CONTROL, banked because tonight bought it

Before any full library build in this lane, a compile-only probe of the edited translation unit runs first. Five attempts went into the ground tonight; two of them were name-lookup errors in the new code that a one-minute compile would have caught before any packaging, and each carried a configure step behind it. This is the same shape as the emulation gate I put in front of the build for arithmetic, applied one level earlier — cheap check first, expensive artifact second.

## 5. State

Zero card spent on this build sequence so far; the evening card clock stands at 11 minutes 28 s, and total build time is at least 239.054797 s for the earlier wheel plus these five attempts whose durations are partly unrecorded. The gate is unchanged at 7.41 to 8.92 milliseconds short, and the accuracy ruling remains the operator's, priced by measurement at mean 0.4614 and worst 6.0830 units with the chosen word unchanged.

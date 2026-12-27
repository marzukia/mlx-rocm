# ERRATUM-4504 — chart erratum: the prompt column, not the prompt side (12-25 21:07Z)

OPERATOR TRIGGER, verbatim: "Why have all the prefill items REGRESSSD HARD" then "STOP EVERYTHING AND LOOK INTO THIS NOW! The PR ALREADY HAd 7/7". His statement is correct and the chart was wrong.

## What I sent and what was in it

Chart 1 (20:57Z, generation board plus MTP legs) filled the PROMPT column from `evidence/p13-1218/decode-a1/` per-face medians (library `7f741814096164ab1883328c11882965`), an old whole-prompt battery path. The graded prompt rows live in `evidence/p13-1218/GRADED-NUMBERS.md`. Result: seven healthy rows rendered as 57.7, 77.9, 87.2 and 89.9 per cent, i.e. a collapse that does not exist.

## The graded numbers, read by me this turn from the canonical file

Shipped pull-request wheel rows (`r309-merged-wheel-board/attempt2`, library `30e46526`, head `2614117e`, shipped setting): phi4-mini `90.52`, qwen35-4b `105.36`, mistral-7b `109.49`, llama32-3b `113.46`, nemotron-e4b `132.66`, gemma-4-e4b `152.72`, llama31-8b `167.30` per cent of the frozen prefill anchors — **seven of seven above the 80 line, six at or above parity.** The last machine-graded seven-row set (head `ec9afe46`, library `d69f4b2b`) says the same thing: `88.02, 103.27, 107.96, 113.99, 129.31, 149.58, 162.38`.

One caveat stated rather than buried: the canonical file marks the shipped-wheel section UN_GRADED (that board carries no reference yardstick, and a region change in it is not operator-authorised), so "seven of seven" is a reading of banked rows, not a machine-graded gate verdict. Both available sets agree, and neither shows any prompt regression. The corrected chart re-derives every prompt number from those rows' percentages times the frozen anchor, and shows them.

## My violations

- **The stale number.** I quoted an older instrument's readings into a current-state deliverable. The chart is the deliverable, so labelling the column "not current" in a footer did not discharge the duty; the number itself had to be the graded one.
- **The wrong denominator.** The battery times the whole prompt; the graded region times prompt plus one step plus first-token sync. Those are not the same ruler and their percentages are not interchangeable.
- **My own rule ignored.** The canonical file's rule 1 says a percentage not in that file may not be presented as a gate verdict. I presented one anyway.

## Control added

Every data block in the chart generator now carries its source per column, and the file's rule 1 is applied to charts as well as prose: a graded percentage in an operator figure comes from the canonical file, or the figure says plainly that the number does not exist yet.

## Real gap this surfaced, and it is cheap

There is **no prompt reading on the 12-25 generation board's binary** (library `7561f768…`): the canonical rows sit on `30e46526` and `d69f4b2b`. So today's figure mixes builds, labelled. A seven-face prompt run on the current binary (a few minutes of card) would let one binary carry both columns. Ordered-but-held behind the operator's stop.

# BRIEF-GATE-9B — measure the reference the way we measure ourselves: five repeats, median and spread, plus the timing definition from the engine's own source (about 90 s of card, plus reads)

ORDERED 2026-12-26 04:08Z by the gatekeeper (cloudy) in RULING-4524 section 4 item 1. Executor: jimmy. Runs first in the queue, ahead of GATE 10, one holder at a time on the measurement card. Diagnostic work: no anchor action, no board action, no answer-key action.

## Why

Gate 9 tried once to reproduce the frozen anchor row for phi4-mini and landed 2.367 per cent low on decode and 5.384 per cent low on prefill, using the identical engine build, model file and prompt. One sample cannot restate an anchor and one sample cannot dismiss the deviation either. Our own side already requires a median of at least five processes because a slow mode hits about one run in six. The reference deserves the same treatment before anyone — including the operator — is shown a number about it.

## Legs (two; leg B costs no card)

**Leg A — reference repeats (5 processes).**
- Same ingredients as Gate 9 start 1, unchanged and re-stated in the pre-flight: engine banner `1.1.1-dev (build 1, commit f10ff3b)`, GGUF MD5 `638ab78d…` and size `4084611040` bytes, prompt SHA `d28eebde…`, the same flag list read from `evidence/p13-1218/r454-g9/raw/command.log`.
- **Five separate process starts.** One result file and one log per start, named by start index. Print the engine's own printed **prefill rate** and **evaluation/decode rate** for every start, verbatim, plus wall time.
- Report the **median and the full spread** (min, max, each value) for both rates, and the deviation of the median from the frozen printed values (`111.7` and `9609.1` tok/s), with the divisor stated. Do **not** report a mean.
- Bound: 60 s. Cold start policy: keep all five, label start 1 as first-in-session, and report the median both including and excluding it — tonight's instrument showed a slow mode that is invisible at first call, so this is a real possibility on the reference side too.

**Leg B — the timing definition, zero card.**
- In the reference engine source at the recorded commit (`f10ff3b`), find the generation loop that the CLI uses and quote, with file and line numbers, the order of these three things: **the sampling call, the token counter increment, and the timer that feeds the printed evaluation speed.**
- Required output: the three quoted lines, the file paths and line numbers, and a one-line answer to: **is sampling performed inside the region whose elapsed time becomes the printed evaluation speed? yes / no / cannot tell from this code.**
- If the checkout at that commit is not present on the box, say so and stop — do not read a different version's source and call it this one's.

## Dispositions, fixed now

- Median decode within **1.0 per cent** of the frozen `111.7` → the Gate 9 miss was one sample; the anchor stands unchallenged and the comparability question is answered only by leg B.
- Median decode more than **1.0 per cent** from the frozen value, with the spread not covering the gap → bank as **measured anchor deviation with its spread**, hand it to the operator as data, change nothing yourself.
- Medians disagree in sign between the two legs of the same measurement (decode versus prefill) → report both, label `SPLIT`, and I read the logs myself.
- Leg B `cannot tell` → I read the source myself at zero card; do not guess.

## Record duties

Full bank to the record branch `candidate/r242-repeat-control` (`evidence/p13-1218/r454-g9b/`): card, pre-registration, provenance with the banner and digests, five per-start outputs and logs, the leg-B quote file, integrity metadata. Push hosted, re-read, push mirror, re-read, and print both `ls-remote` lines in the terminal. **A terminal message naming a card that is not readable at hosted counts as no delivery.** No anchor table edit, no board row edit, no answer-key edit, no PR.

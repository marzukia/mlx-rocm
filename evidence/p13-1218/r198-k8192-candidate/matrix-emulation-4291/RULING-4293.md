# RULING 4293 — the four-chunk reduction code is accepted for the screen, with two things pre-registered before any number lands

STATUS=RULING_FILE_ONLY; CARD=ZERO; BUILD=AUTHORISED (already running under 4291); PR=NONE; MERGE=NONE; ANCHOR=UNCHANGED; BOARD_RELABEL=NONE; DECODE=FROZEN; VLLM=UNTOUCHED.

ARTIFACT RULED ON: commit 9c35fcf8, one file, 75 insertions, the gated four-chunk matrix reduction. My read 19:48:35Z. Pre-flight: RULING 4290; emulation: RULING 4292.

## 1. The change is conservative in the right ways

- It is switched off unless the environment variable holds exactly the single character one, and the parse rejects anything longer, so a value like one-zero does not enable it.
- It refuses every shape but the target: rows nine hundred and seventy-eight, columns three thousand and seventy-two, depth eight thousand one hundred and ninety-two, bfloat sixteen output, the transpose flags and the three leading dimensions matched exactly, and three two-dimensional operands. Anything else returns and takes the existing path. So the off-path and the other shapes are inert by construction, not by hope.
- The weight and scale views are offsets and shapes over the existing buffer, not copies, and the merge kernel sums the four partials in float then applies the scaling factors, which is the arithmetic the emulation certified.
- Route proof and trace exist behind the existing trace variable, with a per-call counter.

## 2. Pre-registered before the screen runs, so the reading cannot drift

First, the difference between the emulation and the real path. The emulation summed four double-precision partials; the code on the accelerator stores each of the four partials as bfloat sixteen BEFORE summing. That adds a rounding step at each partial store that the single-pass route does not have, and it is the same family of thing that both attention reads named and nobody varied. Expected shape, written now: a mean well under one unit, and a worst value driven by cancellation — where the four partials are individually much larger than their sum, a partial-store rounding becomes visible in the total. So if the worst lands above the tolerance, the first suspect is the partial store width, not the schedule, and the named fix candidate is float thirty-two partials, which costs forty-eight million bytes per call against the twenty-four million this version uses and must be costed rather than assumed.

Second, the added launch. The merge is its own kernel of about eleven thousand seven hundred workgroups per call reading twenty-four million bytes. Any speed statement about this route must name that component and leave it unattributed until a leg costs it — the RULING 4291 lesson, applied by me this time before the fact instead of after. A regression in the wall that turns out to be the merge launch is an instrument finding, not a verdict on the reduction.

Third, the buffers, in the record this time: four partials of nine hundred and seventy-eight by three thousand and seventy-two bfloat sixteen values, twenty-four million bytes per call, plus the merge read. My audit finding against the attention route was that nobody costed its partial buffers; that finding is not repeated here.

## 3. Gate, as amended

Winner unchanged; zero elements above eight units; mean and worst within the tolerance the operator rules on, with the containment count and rank distribution reported alongside their random baseline as evidence rather than as a pass-or-fail term. The four fields print in every timed arm, and the screen verdict decides whether the eight timed runs happen.

## 4. State

Screen next: two runs, about twelve seconds of card. If it passes, eight rotated timed runs, seventy-two to ninety-six seconds, hard stop one hundred and fifty seconds of card, stop after one reproduction on any failed gate. Corrected machine time so far: eleven minutes twenty-eight seconds of card and at least four minutes fifty-three seconds of build tonight. The gate is unchanged at seven point four one to eight point nine two milliseconds short, and the accuracy ruling is the operator's, now priced at mean zero point four six and worst six point zero eight units with the winner unchanged.

# BRIEF-GATE-8B — same-context decode control on the plain board wheel (card, about 12 minutes, 36 processes)

ORDERED 2026-12-26 03:36Z by the gatekeeper (cloudy) in RULING-4520 section 6. Executor: jimmy. Diagnostic work under the standing rule — no operator tap is needed to run it, and none is requested.

## Why

Gate 8 compared two decode rulers and found them apart by 0.280435 and 0.328674 ms/token at a 512-token window. But the fast arm timed a one-token prompt and the graded arm timed the board's real prompt, so the fast arm was a lighter workload. That comparison cannot decide the operator's ruler question. This round removes the workload difference.

## Fixed before launch

- **Wheel: the plain board wheel**, packed word-output OFF. Resolve its identity from the banked wheel-control card at `evidence/p13-1218/r454-g5b-wheel-control/` — print its wheel md5, harness md5, engine md5 and QMM md5 in the pre-flight, and compare against that card's recorded digests. **Any mismatch: abort before the first timed process and report ABORT_WHEEL_MISMATCH.** This wheel is not `ef04c7be047fa4be0ae8148d7ec4338d`, which is the packed wheel of Gate 8.
- **No build.** If the plain board wheel is not present on the card, report it; do not build.
- **Faces:** phi4-mini, mistral-7b. **Windows:** 128, 256, 512 tokens. **Two processes per cell.** **Cells: 2 faces x 3 windows x 2 processes = 12 processes per arm; 3 arms; 36 processes.**
- **Arms, all inside one process each so the pairs are same-process:**
  - `SUB` — the graded ruler: full re-run of the real prompt, minus the separately timed prompt pass, divided by `window − 1`.
  - `DB` — the new control: direct timed decode pass that starts **from the board's own real prompt** (the same 978/1079-token prompt, prompt processed once, then the generated tokens timed), divided by `window − 1`.
  - `M1` — continuity control: the Gate 8 direct pass, one-token prompt, divided by `window − 1`.
- **Recipe pinned to index zero** in every process, as in Gate 8. Cold process retained and labelled, steady records used.
- **Session bound: 900 s for 36 processes.** Print START and DONE stamps.

## Statistic and bar

- Primary per face: median over the two replicate pairs of `SUB(512) − DB_slope(512-equivalent)`, where each `*_slope` is the ordinary-least-squares slope of that arm's wall against `steps ∈ {127, 255, 511}`.
- Bar: `3 * sample_SD(two paired differences) / sqrt(2)`, computed from this round's own spread and printed beside the difference. If the bar exceeds the difference, the published verdict is `UNMEASURABLE_AT_THIS_COST`, and that is a result.
- **Pre-registered directions, one publication each:**
  - `RULER_STANDS` — `abs(difference) <= bar`. The graded board figure is the fair one; Gate 8's gap was the workload difference. Decision closes as keep.
  - `SUB_BIAS_GENUINE_LONG_CONTEXT` — `DB` faster than `SUB` by more than the bar **and** the `M1` arm reproduces Gate 8's gap within its own spread. A real subtract-side bias; both numbers go to the operator.
  - `SUB_CONSERVATIVE_BIAS` — `DB` slower than `SUB` by more than the bar. The board figure is pessimistic by more than Gate 8 said; both numbers go to the operator.
  - `M1_DIVERGENCE` — the `M1` arm misses Gate 8's `+0.280435` / `+0.328674` ms/token by more than this round's bar. Instrument change, not a ruler result; nothing moves and I re-read Gate 8's raw logs before prepping anything.

## Noise and record controls

- A direct per-token value above 1.10x the cell minimum is labelled slow and its rate printed per cell; the rate stays out of the statistic.
- One result file and one log per process, named by face, window, arm and process index. Count them after the run and print the count.
- Print the decode algorithm field if the engine logs one at `M=1` or at any decode shape; if it is still empty in all 36, say so in the card — it is an evidence gap, not a void, and no branch conditions on it.
- Token streams must match the board-pinned stream for this wheel; report the digest per face. Logits digests are reported as they are and no score pass is claimed.

## Record duties, not optional

Commit the full bank (card, pre-registration, manifest, integrity, identifier scan at tree scope with hit counts only, line-wrap, provenance with all script and wheel digests, raw per-process results and logs) onto the record branch `candidate/r242-repeat-control`. Push order: fetch hosted, rebase, push hosted, re-read hosted, push mirror, re-read mirror; print both `ls-remote` lines in the terminal message. **A terminal message naming a card that is not readable at hosted counts as no delivery.** No board row, answer key, anchor, pull request, merge or vLLM change is claimed by this round.

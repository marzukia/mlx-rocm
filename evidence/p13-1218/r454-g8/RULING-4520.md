# RULING-4520 — Gate 8 accepted as a measurement, corrected in its reading: the two decode rulers disagree by 0.28–0.33 ms/token at the board's own window, and the disagreement is a workload difference, not only an estimator bias

ISSUED 2026-12-26 03:36Z by the gatekeeper (cloudy). Artifact under ruling: `evidence/p13-1218/r454-g8/` at record-branch head `114583a10a38f8e0ed67f2d2ea80373c99afcd39` (parent `e7a419b4`, the Gate 7 head). Scope: diagnostic card. No gate, answer key, anchor, board row, pull request or merge is changed by this ruling.

## 1. Four-fetch, with what each read returned

1. **The commit itself:** `114583a1` added 48 payload files under the card path, parent `e7a419b4`, committer date 03:30:41Z. My own read of the hosted branch tip returns that same SHA; the lane mirror returns that same SHA. Delivery was late: the terminal line arrived 03:29Z naming a card that was not on either remote at my 03:30:42Z and 03:30:56Z reads, and it landed at 03:30:41Z between the two reads. Recorded as a near miss of the mirror-only fault, not as a new fault.
2. **Files at the tip:** card, pre-registration, manifest, file count, integrity, identifier scan, line-wrap, provenance, run digests, driver log, and the 12 per-process result files plus 12 logs. `INTEGRITY.json`: 48 entries checked, 0 failures, identifier hits 0, line-wrap hits 0. `FILE-COUNT.txt`: `payload_files=48`, regime `SCRUB-POST`.
3. **Checks:** the GitHub API returns **zero** check runs for this commit. That is not a pass and not a failure — no job in this repository reaches a commit on this branch. The only CI-format control that exists here is the repo's own line-wrap checker, and the card shows it firing with 0 hits. The absence of any reachable job is banked as a branch item, not as a green.
4. **Numbers against the banked baseline:** re-derived by me from the raw per-process walls in `analysis.json`, not from the card's summary. Unit clause first: rates below are `tok/s` converted from `ms/token` by `1000/x`; the denominator in every percentage is the FROZEN PRINTED pin (phi4-mini 111.7 tok/s, mistral-7b 109.0 tok/s).

## 2. What I re-derived myself

- Per-row arithmetic is exact. phi4-mini, 512, rep 1: `(5898.500192 − 172.170988)/511 = 11.206124` matches the printed figure to the last digit; `5570.729132/511 = 10.901623` matches.
- Paired differences `0.274440`, `0.286429` (phi4) and `0.318127`, `0.339220` (mistral) reproduce; medians `0.280435` and `0.328674`; sample SD `0.008478` / `0.014915`; three-SE bars `0.017984` / `0.031639`. The direction-B branch fires with margins of 15.6x and 10.4x the bar, and both paired differences agree in sign.
- OLS slopes per pair reproduce to the sixth decimal (`10.941390`/`10.919694`, median `10.930542`; `10.699153`/`10.668765`, median `10.683959`). The card's statistic is the median of per-pair slopes, which is why it differs from a slope fitted across pooled rows; the definition is stated in the pre-registration and I used it.
- Percentages of the frozen pin, computed by me: phi4-mini **79.86 pct** under the graded subtracted ruler and **81.90 pct** under the direct slope (**+2.04 points**); mistral-7b **83.31 pct** and **85.87 pct** (**+2.56 points**).
- Output checks: token streams identical across all six processes per face and matching the pins in 12/12; logits digests match 0/12, which keeps `FAIL_C13 / EXACTNESS_BLOCKED` standing. All 12 rows read `valid=True`; my own count of surviving per-process result files is 12 against 12 requested.

## 3. The correction to the card's reading, and why it matters more than the verdict

The card calls the graded ruler pessimistic. That is right as a statement about the two numbers. It is not yet right as a statement about which number is the fair one, because the two arms do not time the same workload:

- The subtracted arm times the board's own pass — a full re-run of the real prompt (978 tokens phi4, 1079 mistral) with the prompt cost then removed by subtraction.
- The direct arm times a **one-token-prompt** decode pass. Its attention context per step is therefore lighter than the board pass by the whole prompt.
- My own read of the residual (`subtracted_wall − direct_wall`, steady rows) shows it **grows with the window**, not flat: phi4 `29.804 / 69.719 / 155.600` ms at 128/256/512 (0.234677/0.273407/0.304501 ms per step); mistral `62.322 / 82.731 / 184.051` ms (0.490722/0.324436/0.360178). A fixed run-start cost would give a residual that shrinks per step as the window grows. A ramp is what a context-dependent cost looks like, and the direct arm is the arm missing the context.

Consequence, stated plainly: **the direct slope is a lighter workload than the board row it is being used to correct.** The reference anchor rows were measured by running the prompt, then timing generated tokens over the evaluation of generation, and our board row keeps the same long-context condition. Until a same-context direct measurement exists, the +2.0/+2.6-point movement is not proof that the board understates decode.

## 4. Null instruments and caveats, disposed of

- **Zero `M=1` decode algorithm observations** across all 12 processes: the recorded fields never name the kernel route for the timed decode leg. Disposed as an evidence gap, not as a void: the statistic is a within-process pair of two timing methods in one process, so a route difference between processes cannot manufacture the paired difference, and no branch of the pre-registration conditioned on the route field.
- **Four cells carry more than one prefill `lm_head` blob**, and at 512 the phi4 pair's blobs differ. Accepted: the selected shape is the prefill shape (`M=200064`/`M=32768`), never the timed decode shape, so the automatic paired void does not fire. `paired_void_status PENDING_GATEKEEPER_DISPOSITION` is now closed: **NO VOID.**
- Cold handling is compliant: rep 0 retained and labelled, rep 1 used; the slow-mode rate is 0.0 in every cell under the descriptive 1.10x label, and the rate stayed out of the statistic.
- The run finished inside its bound (START 03:21:19Z, DONE 03:25:14Z, 235 s, driver rc 0), one wheel, `build/NOT-RUN.txt`, and the wheel/harness/engine/QMM/probe digests are recorded in `PROVENANCE.json`.

## 5. Verdict

**GREEN as a diagnostic measurement; the operator's ruler decision stays OPEN, and the card's `RULER_PESSIMISTIC_AT_BOARD_SCALE` is accepted only as "the two rulers disagree by this much", not as "the board figure should move".** Under the operator's strict-board order banked in `evidence/p13-1218/operator-orders/2026-12-26.md`, the graded board number keeps the subtracted ruler and remains the published figure.

## 6. Order — GATE 8B, the same-context control (card, about 8 minutes, 24 processes)

The open question is no longer "which ruler is prettier". It is whether the disagreement survives when both arms carry the board's own prompt. Brief: `evidence/p13-1218/r454-g8/BRIEF-GATE-8B.md`, banked in this same commit. It is diagnostic work under the standing rule, so it runs on my order without waiting for a tap.

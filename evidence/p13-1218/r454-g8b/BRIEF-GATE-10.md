# BRIEF-GATE-10 — the dual-ruler board sweep: every board face re-measured in both rulers in the same processes (about 35 processes, 20–30 minutes of card, candidate table only)

ORDERED 2026-12-26 04:05Z by the gatekeeper (cloudy) in RULING-4523 section 7 item 2. Executor: jimmy. Runs **after GATE 9**. Diagnostic measurement: it produces a **candidate** table. The published board rows and their chart do not move on this round — moving them is the operator's call, because a board restatement is presentation, not measurement.

## Why

The operator's decode-ruler decision needs board-level numbers, and tonight's answers have been two-pair diagnostics on one or two faces. RULING-4523 shows the mechanism is a per-step path cost of about `0.27`–`0.39` ms/token, measured on the board's own wheel, but a two-pair diagnostic cannot restate a board face, and the same round shows the instrument scatter (two differences on the same face apart by `0.179` ms/token) that makes small n worthless. This sweep is what settles it: one process per sample, **both rulers measured inside it**, five samples per face.

## Fixed before launch

- **Wheel: the plain board generation wheel**, MD5 `7561f76800808802b65e8e639e4d7b42`, harness `d671a0cee1edbd6e3c4f79e594760ac2`. Run the same pre-flight as GATE 8B and compare against the banked wheel-control card. **Mismatch → ABORT_WHEEL_MISMATCH before the first timed process.** No build.
- **Faces: the seven auto-regressive board faces** — gemma-4-e4b, llama31-8b, nemotron-e4b, qwen35-4b, llama32-3b, mistral-7b, phi4-mini.
- **Processes: five per face, 35 in total.** Each process runs **two decode passes on the same prompt and window, in this order: GRADED (the board's subtracted pass), then FAST (the bare-loop pass)**, plus one separately timed prompt pass. Same window, same recipe index pinned to zero, same stream expected. The first cold process is retained, labelled, and excluded from the median.
- **Window: the board's own decode window**, taken from the banked decode battery at `evidence/p13-1218/r446-decode-battery/`. Do not invent a new window; state the window you used in the card.
- **Session bound: 2400 s**, checkpoint per face. **Resume rule:** if the session drops, the surviving processes per face are counted honestly and reported; a face with fewer than five steady samples is published as `n=K` and is **ineligible** for a candidate row. Never pad a median, never merge a mean in.

## Statistics, all computed by the analyzer and printed per face

- Per face: median `GRADED` tok/s and median `FAST` tok/s over at least five steady processes; the per-process spread; the slow-mode rate under the standing 1.10x descriptive label; and **per cent of the frozen printed pin for each ruler separately**, with the divisor printed.
- The **paired** statistic per face: median of (FAST − GRADED) within each process, with the between-process spread of that difference. The acceptance bar for calling a path cost real is `1.5 x |d1 − d2|` of the **untouched side** — the two harness arms that should agree (GRADED pass one versus GRADED pass two if you run a third pass, otherwise the pre-existing banked GRADED rate) — and the bar must be printed next to the difference every time.
- Every published percentage recomputed from absolutes by the checker. **No hand-typed numbers anywhere in the board table**: the manifest checker must pass on the new candidate manifest before the chart is rendered, and the chart script must refuse if it does not.
- Token streams: GRADED and FAST streams must be identical inside each process; report the digest pair per face. A face whose two rulers produce different streams is a **defect**, not a ruler gain, and is reported as such.

## Output

A **candidate** board table, seven decode rows, each row carrying: both ruler values, both per-cent values, the pin used, n, the mode rate, the wheel digest, the window, the source pointer to the per-process files, and the paired path cost with its bar. Keep the three next-word-prediction legs as they are and label this round's scope as the seven auto-regressive decode rows only. Do not touch the answer key, the anchors, the published rows or the chart until the operator rules.

## Record duties

Full bank onto the record branch `candidate/r242-repeat-control`: card, pre-registration, manifest, integrity, identifier scan at tree scope (hit counts only), line-wrap, provenance with every script and wheel digest, per-process results and logs. Push hosted first, re-read, then mirror, re-read; print both `ls-remote` lines in the terminal. **A terminal message naming a card that is not readable at hosted counts as no delivery.** One START and one DONE stamp per face so idle and lost time can be told apart afterwards.

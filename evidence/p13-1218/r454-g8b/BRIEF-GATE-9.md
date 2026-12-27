# BRIEF-GATE-9 — does the frozen reference timing include per-token sampling? (reference side, 3 starts, about 1 minute of card)

ORDERED 2026-12-26 03:56Z by the gatekeeper (cloudy) in RULING-4522 section 4 item 2. Executor: jimmy. Diagnostic work under the standing rule: no operator tap is needed or requested. Runs **after** GATE 8B releases the measurement card, one holder at a time.

## Why this exists and what it can break

Every percentage this lane publishes divides our measured rate by a frozen reference rate from `harness/pins/llama-anchors-9070xt-1209.json`. I opened that table this turn: it stores `gen_n`, `eval_ms`, `prompt_sha`, a `class` and a `build`, and its `provenance` line is a banking note. **It does not store the command, the flag set, or the version string of the reference run.** Our numbers unavoidably carry our sampler and driver time on every step. If the reference's timed region excluded sampling, then neither of our two rulers is method-matched to those numbers, and the percentages are not like-for-like regardless of how the ruler decision lands. That possibility is currently unpriced, and it sits under the operator's decode target line.

## What is frozen and stays frozen

The anchor **values** and their labels are untouched: no re-stamp, no re-derivation, no relabelling, no edit to the pin table or to any board row. This probe writes evidence into its own directory only. It answers one question: **is the stored reference timing method-comparable to a rate that includes per-token sampling?**

## Fixed before launch

- **Face:** the phi4-mini anchor row (`gen_n 512`, `eval_ms 4584.753`, printed rate 111.7 tok/s), because it is the face sitting on the 80 per cent line.
- **Engine:** the reference engine as recorded in this repository — open `harness/pins/llama-anchors-9070xt-1209.json` field `build` and the reference-side material under `evidence/p13-1218/reference-source/` and use the binary or source that record names. **Print the exact command line, the engine version banner, the model file path and the model file size in bytes in the log before the first timed start.** If the record does not identify a runnable reference build, report `ABORT_NO_REFERENCE_BUILD` and spend nothing.
- **The reproduction test, this is the gate on everything else:** start 1, reproduce the anchor row as the record describes it. Then compare the achieved rate with the frozen printed value.
  - **Kill condition, pre-registered:** if start 1 does not land within **2.0 per cent** of 111.7 tok/s, publish `PROBE_NOT_MATCHED` with the achieved number, **draw no conclusion at all** about comparability, and stop. A reference run that cannot reproduce the frozen row is not evidence about that row.
- **Start 2 (only if start 1 matched):** the same run with the timing split the tool prints for itself — the prefill or prompt rate and the evaluation or decode rate as separate printed numbers. Capture both verbatim.
- **Start 3 (only if the tool supports it):** a decode-timing variant that skips or isolates token sampling, if the reference build offers one. If it does not, report `NO_SAMPLING_SPLIT_AVAILABLE` and stop: that is a real answer and it means the comparability question must be settled from the tool's own source, which I will then read.
- **Cost bound:** 3 starts, one face, expected inside 2 minutes of card. Print START and DONE stamps. One result file per start, named by start.

## Record duties

Bank to the record branch `candidate/r242-repeat-control`: card, pre-registration, provenance with the command lines and version banner, per-start outputs, integrity metadata. Push hosted first, then the mirror, and put both `ls-remote` lines in the terminal message. **A terminal message naming a card that is not readable at hosted counts as no delivery.**

## What each outcome buys, stated now

- Reference rate includes sampling → our rulers are method-matched; the board percentages stand as they are and GATE 8B's answer can be applied directly to the operator's decode line.
- Reference rate excludes sampling → every percentage in this lane must be printed with the sampling term named, the operator's decode-line statement must carry that caveat, and the fix is a **reference-side comparability card**, not an anchor change (an anchor change is his act alone).
- `PROBE_NOT_MATCHED` or `NO_SAMPLING_SPLIT_AVAILABLE` → the question stays open and I settle it from the tool's source text, at zero card.

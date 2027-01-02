# ERRATUM-4980 — identifier-count correction

VERDICT: BROKEN for RULING-4980 as written; the HOLD direction remains supported.

Source: `cope-4980-CARD.md` at `bb63a5df85eaee7fc8c83c33655fa41a482b563d`, with hosted and bare-mirror readbacks matching, and the established `identifier_patterns()` detector in `scripts/r309_board_finalize.py` lines 76-87 with occurrence counting at lines 194-216.

## Correction

- Replace the pre-scrub counts of matrix `5` and attention `3` with matrix `4` and attention `2`. Denominator: one original Markdown card blob per arm, nine regexes, with each regex occurrence counted once.
- After-scrub counts remain `0` for both cards. Scrub commits `273a7daa3e6d02d10f491a37bfe824e2b5f51886` and `d0153dbe04358dc5f8c5be966b024bfa6540ca8a` are content-only and do not alter git authorship.
- No other assertion changes: the source-map rankings, ancestry and diff findings, `NOT RUN` gates, zero CI check runs, and open PR #23 at `1aea7c32ca6caf222461c09082c18c3a3a0e1d02` remain as recorded.

## Required next work

Preserve the corrected ruling and run the separate same-harness causal A/B and provisioned targeted tests. No merge or deploy until the decode and exactness gates pass.

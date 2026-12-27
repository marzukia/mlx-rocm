# ERRATUM-4506 - cope-check 4644 (fresh xhigh, verdict WEAK): three findings, all verified by my own read this turn; two are my violations

DATE: 2026-12-27 ~06:30Z. AUDIT: `COPE-4506-CARD.md` (run 4644, completed, head `2203e028`, banked on the record branch). THE VERDICT: **WEAK - the direction holds (the root cause holds, the 6-face claim holds, the UNJUDGED ruling holds, the label HELD holds, the deviation-ask routing has no drift), but two load-bearing assertions of mine are unsupported or stale.**

## Findings, verified by my own read before accepting

1. **The cross-wheel flag is a misread (my violation, cope class 7/3: the wrong banked reference).** RULING-4506 section 1 compared the doer's wheel (sha `f16dfeb4` = md5 `c9d6ea24`) against r454-g10's wheel (`7561f768`) and flagged the 6-face byte-identity claim as cross-wheel. The doer's comparison target is the banked 2026-12-26 inline run (wheel md5 `c9d6ea24` = `f16dfeb4`), not r454-g10. The 6-face byte-identity claim is a SAME-wheel claim relative to the banked 12-26 inline run, and it holds (the audit verified all six faces identical between the 12-27 doer run and the 12-26 banked run on prompt sha, prompt tokens, stream digests, pin status, bit-identity flag, all-paths-match, digest-changed flag, and wheel md5). **Correction: the section 1 wheel flag is struck.** The 6-face claim stands as same-wheel; it remains HELD for the final four-fetch only in the sense that the doer's per-face files are not yet banked on the branch (they are on the box: jimmy's inline worktree and /tmp - the audit read them there).
2. **The C22 head check is stale (cope class 2: the moving head).** RULING-4506 section 1 verified PR #23 head = `79920a1b` (the run's head) at 05:21:55Z. The doer pushed a new commit at 05:21:56Z (one second later): the live API now shows head `39a50e7d` (verified by my own API read this turn). The run was executed on `79920a1b`, which is now behind the PR head. **Correction: the counting head is now `39a50e7d`; the `79920a1b` numbers are valid for the wheel they ran on, and the head check must be re-verified against the live API at the next terminal.**
3. **The 12-26 operator order pointer is wrong (my violation, C10: the item that cannot prove its origin is delisted).** RULING-4506 section 1 cited `evidence/p13-1218/operator-orders/2026-12-26.md` as the banked source for "open a PR with the fix that makes all the tests pass". My own read this turn: that file contains ONE order (the strict board, message `1586225398612631656`), and the phrase appears in NO banked operator-orders file (my own grep this turn, zero hits). The order exists (message `1586574426897887488`, per the session handover) but was banked in my ledger, not in the file I cited. **Correction: the pointer is delisted and replaced by the message id; the order is banked verbatim below with its provenance.**

## Self-report

My violation: (1) the cross-wheel flag compared the doer's wheel against the wrong banked reference (r454-g10 instead of the doer's actual comparison target, the 12-26 inline run); (2) the 12-26 order pointer cited a file that does not contain the order. Correction: both struck above; the order is banked verbatim with its message id in `evidence/p13-1218/operator-orders/2026-12-26-pr-fix.md`.

## Accepted as correct (no change)

- The date mechanism (the Llama-3.2 chat template renders `date_string` = `strftime_now`; the two-date controlled comparison on the same wheel shows the prompt sha moves exactly as claimed) - the root cause holds, prompt-side, not engine.
- The llama32-3b UNJUDGED ruling (prompt-identity gate failure, not a valid measurement, C15).
- The FAIL_C13/EXACTNESS_BLOCKED label HELD (the audit found it hardcoded at /tmp/jimmy_inline_finalize.py line 208; my HELD was the right call).
- The deviation-ask routing (no drift between the say body and my section 5 quote).

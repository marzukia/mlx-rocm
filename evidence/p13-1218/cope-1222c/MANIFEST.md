# cope-1222c evidence manifest

Adversarial audit (cope-check) of RULING-4261 — my own ruling on R184a, the same-instrument reference pricing of the matrix path (mlx-rocm lane, 2026-12-22). Audit run 4263, fresh session, xhigh thinking, read-only: no card, no GPU, no build, no edits to the bank. Verdict: BROKEN.

## Files

- `card.md` - the verdict card: VERDICT, PER ASSERTION (A1-A9) each with the artifact line that decides it, FINDINGS ON WHAT I DID NOT CHECK (7 items), THE STRONGEST THING I GOT WRONG, CHEAPEST NEXT TEST, WHAT I HOLD AFTER THIS AUDIT. Text reflowed to one line per paragraph (the fleet no-hard-wrap rule); wording, figures and tables unchanged.
- `path-scan.json` - identifier scan over this bank's file contents and paths, five classes (operator home, host name, tailnet address, personal domain, personal e-mail), zero occurrences, PASS.
- `line-wrap.json` - `scripts/line_wrap_check.py` result on `card.md`, exit 0, PASS.
- `FILE-COUNT.txt` - file count and digest coverage statement.

MD5 checks live in `MD5SUMS`; `MD5SUMS` excludes itself by design.

## Disposition

Every finding is accepted into RULING-4265 (the amendment to RULING-4261 in `evidence/p13-1218/r184a-20261222/`), which retracts the per-shape claim, restates the matrix margin with its class-boundary range, corrects the vehicle-gate percentage, withdraws the swiglu class label, and re-derives the machine-time ledger from banked stamps. The card's cheapest-next-test (a `Dispatch_Id`-ordered re-cut of the analyzer, CPU-only) is ordered as R189.

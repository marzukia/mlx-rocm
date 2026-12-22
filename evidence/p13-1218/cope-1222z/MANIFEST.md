# COPE 1222z audit card manifest

Branch cope/1222z, base 1bda17a7. Read-only adversarial audit of the 2026-12-22 gatekeeper rulings in the mlx-rocm lane (phi4-mini 80 percent prefill gate, R40aa/R40ab/R40ac/R40j banks). No build, no GPU, no run, no model load, no PR, no merge, no vLLM change.

Files in this bank (3 payload files plus the manifest trio):

- card.md - the verdict card: VERDICT, per-assertion A1-A11 with the file:line read this run, copes found, refutation by example, the evidence gap, cheapest next test, and the findings outside the assertion floor (churn labels, the unapplied +-5 percent tolerance, the statistic behind the 137.6211 ms mean, the R40ab gate/member contradiction).
- line-wrap.json - scripts/line_wrap_check.py on this directory: exit 0, verdict PASS.
- path-scan.json - scripts/evidence_path_scan.py on this directory: verdict PASS, total identifier occurrences 0 (hit count only; the class list stays in the tool output and is not published on any public surface).
- MANIFEST.md, MD5SUMS, FILE-COUNT.txt - this manifest, the pre-publication digests, and the file count.

Leak scan: HIT COUNT = 0 across the whole bank (paths and contents). No personal identifier appears in card.md or in the GATE-CHANGELOG row added by this commit.

Verification ledger of this audit: 22 tool calls, all read-only; every quoted figure recomputed from absolutes by the reviewer, with the denominator named on the line (frozen anchor 978 tokens / 9609.1 tok/s, the 127.2232 ms 80 percent line, and the 566.5 GB/s copy maximum where that was the gatekeeper's denominator).

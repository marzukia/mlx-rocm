# COPE-4508 card - cope-check of the gatekeeper's operator answer on the deviant-output deviation, plus the steelman against the GRADED/FAST score-vector fix

- DATE: 2026-12-27. SCOPE: read-only audit. Sources read this run: `raw/{gemma-4-e4b,nemotron-e4b,qwen35-4b,llama32-3b}.json` (full token streams, top-2, margins, gate10 flags), `TERMINAL.md`, `RULING-4527.md`, `BRIEF-GATE-12.md`, `FIXBRIEF-deviant-output.md`, the Gate 10 bank (`analysis.json`, `TERMINAL.md`, per-face raw JSON), `r454-fixbrief/{ENGINE-DIFF,ACCEPTED-FIX}.json`, `RULING-4529.md`, and fresh tokenizer decodes (HF `tokenizers` library; the Llama-3.2 tokenizer was fetched from HF snapshot `7f0dc925e0d0afb0322d96f9255cfddf2ba5636e`, the exact hash of the banked snapshot).

## Part A - cope-check of the operator-facing answer

VERDICT: WEAK - the single-origin, determinism and cascade direction are fully re-derived from the banked streams; the llama32 cascade count in the gatekeeper's self-correction is arithmetically wrong (12 stated, 47 actual), and two minor figures (the gemma count, the margin range) are off.

### Per assertion

- A1 THE WORD DECODES. HELD with one note. Fresh decode of the first-divergence tokens: gemma-4-e4b index 110 graded 3756 = "natural" vs fast 5663 = "physical" (context "nature of natural/physical laws"); nemotron-e4b index 11 graded 1816 = "text" vs fast 2864 = "request" (context "analyze the text/request and determine the best/appropriate response"); qwen35-4b index 20 graded 6365 = "piece" vs fast 2716 = "short" - the fast path places "short" at index 20 and the graded path places the same token at index 25, so "short-insertion" is accurate; llama32-3b index 384 graded 279 = "the" vs fast 264 = "a" - the first differing token is a single article, not a phrase; the downstream is a phrase-level rephrasing ("the ways in which humans interact" vs "a meditation on the human relationship"), so the "phrase" label is a mild overstatement of the first differing token.
- A2 THE CASCADE COUNTS. WEAK. Recomputed from the full graded-vs-fast streams in the raw JSON (both repeats bit-identical per face): gemma 389 of 512 differ, i.e. 389 of the 402 positions from 110 to 511 with 13 gap positions including 111-115; nemotron 478 of 512, i.e. 478 of the 501 positions from 11 to 511; qwen35 487 of 512, i.e. 487 of the 492 positions from 20 to 511; llama32 47 of 475, in exactly the two runs 384-389 (6 positions) and 434-474 (41 positions). The gatekeeper's stated counts: gemma "~385 of 401" (actual 389 of 402 - the count is off by 4 and the denominator by 1, since 110-511 inclusive is 402); nemotron "~470 of 501" (actual 478 of 501 - within the "about" range); qwen35 "~480 of 492" (actual 487 of 492 - within the "about" range); llama32 "12 of 475 (384-389 + 434-474)" (actual 47 - the stated ranges sum to 6 + 41 = 47, so 12 is an arithmetic error, apparently counting the second run as 6). The cascade direction is fully supported on all four faces.
- A3 THE SINGLE-ORIGIN CLAIM. HELD. For all four faces the prefix before the first differing index is identical (verified by full-stream comparison, not sampling); the first differing index is a single token (gemma 110, nemotron 11, qwen35 20, llama32 384, matching the banked divergence indices). Gate 11 stream SHAs equal the Gate 10 digests for all eight streams (re-verified this run: gemma `aeb5a5de4dd6b762`/`5f937d2cbbf616a7`, nemotron `fe50ed9fd0a14430`/`102b6fdd558e5c1a`, qwen35 `05add9c36cec79f8`/`888184f8ef357ff5`, llama32 `ab186950fecfc830`/`e89829773fe70ce8`; all `gate10_*_match` flags true). Prompt digests match across the banks (gemma and nemotron `313a3374…`, qwen35 `c0bbac32…`, llama32 `913107d2…`), and stream lengths match across the banks (512/512/512/475).
- A4 THE NEAR-TIE FRAMING. HELD with a finding. All four raw JSON files carry verdict `NEAR_TIE_REFUTED` with run-to-run spread 0.0 (repeats bit-identical). The eight banked margins, recomputed from the raw float32 scores: 0.002447 (qwen35 fast), 0.002892 (gemma fast), 0.003750 (llama32 graded), 0.005949 (llama32 fast), 0.037687 (qwen35 graded), 0.078974 (gemma graded), 0.124218 (nemotron graded), 0.307108 (nemotron fast). The gatekeeper's stated range "0.0037-0.31" is slightly off: the true minimum is 0.00245 (qwen35 fast); 0.0037 is the minimum among the graded margins. The known vacuity finding (RULING-4527) applies: the pre-registered test (margin below own run-to-run spread) is vacuous at zero spread - any nonzero margin fails, so `NEAR_TIE_REFUTED` is guaranteed by construction; the verdict is correct under the test as written, but the evidential strength is limited and the framing should say so.
- A5 THE SELF-CORRECTION COMPLETENESS. The correction (from "largely continue identically" - derived from the next 4 tokens, which are in fact identical for gemma at 111-115 before the streams re-diverge at 116 - to the cascade) is directionally complete: the cascade is real on all four faces. It is not numerically accurate: the llama32 count 12 should be 47 and the gemma count 385 of 401 should be 389 of 402. It is also silent on the gaps (the streams are not fully divergent: gemma 111-115 identical, llama32 390-433 identical, nemotron and qwen35 with small gap runs); the word "largely" covers this, so the gap is a wording note, not an error.

### Copes found

- Stale number / wrong denominator (class 2/3): gemma "385 of 401" (actual 389 of 402); margin range "0.0037-0.31" (actual 0.00245-0.30711).
- Arithmetic (class 3): llama32 "12 of 475" where the stated own ranges sum to 47.
- Label that clears a failure (class 5): "llama32 phrase at 384" - the first differing token is a single article ("the" vs "a"); the phrase-level character applies to the downstream, not the first token.

### The gap

None on single origin, determinism, or the cascade direction. The only load-bearing figure that is wrong is the llama32 count (4x off).

### Cheapest next test

No further test is needed for this card: every figure above is recomputed from the banked raw JSON or a fresh tokenizer decode. If the operator wants the exact cascade figures, quote 389/402, 478/501, 487/492, 47/475 with the run lists in A2.

## Part B - steelman against the GRADED/FAST score-vector fix

The strongest defensible position, built only from the record:

- S1 THE OPERATOR NON-APPROVAL. The order that dispatched the fix itself states "The operator is not approving the same-path measurement change or an answer-sheet re-stage in this order" (FIXBRIEF-deviant-output.md, 2026-12-26). The two obvious implementation routes (unify the two rulers; re-stage the answer key) are excluded from this order, and a fix that changes one path's score vector necessarily moves that path's logits digest, touching both exclusions.
- S2 NO ROLLBACK TARGET (the skipped-rollback cope class does not apply). After the board wheel, the main mlx/harness diff is comment-only (ENGINE-DIFF.json: 4 files, 10 insertions and 10 deletions, `non_comment_code_lines_changed=0`, `harness_diff=false`). The board wheel `7561f768…` equals the published rows' generation wheel, and the deviation exists on the board wheel itself. There is no known-good engine state to restore; "fixing" the score vector changes the board wheel's computation rather than reverting a regression.
- S3 THE C13 PRECISION-TRADE RULE. A fix that changes score-path precision or dtype is rejected at the gate. Making FAST scores identical to GRADED moves FAST's logits digest while the stored answer key pins the old digest; the exactness gate going red (`FAIL_C13 / EXACTNESS_BLOCKED`) is the gate doing its job, and the red state is the designed consequence of the fix.
- S4 THE C25 BOARD COMPARABILITY RULE. The published rows are the board wheel; a candidate wheel built from a changed branch is not comparable until its base is verified at the artifact. A fix requiring an engine rebuild changes the wheel, so the four defect faces' rows and the three clean faces' rows all become non-comparable with the published board (RULING-4529 observed `logits_digest_changed=true` on all seven faces after the fix).
- S5 MECHANISM, NOT DEFECT LABEL. Gate 11's cause is "path-specific floating-point routes" - a mechanism description; `NEAR_TIE_REFUTED` under a vacuous test (RULING-4527) does not establish that one path is "wrong". Which path is the reference is a ruler decision, and that is the operator's act.

Where the steelman fails:

- The operator's requirement line is the bar: "Greedy decode should always yield the same [result], llamacpp does it so why can't we" (FIXBRIEF, same burst). The requirement is matching the reference. The graded path matches the reference pin (RULING-4529: the fixed tokens match the reference pin's first eight tokens); the fast path deviates. One of the two paths not matching the reference is the exactness-gate failure the fix exists for. The "no fix at all" position contradicts the operator's own requirement.
- The non-approval is scoped to "in this order" and to two named changes. The fix actually executed and ruled (RULING-4529, GREEN WITH FINDINGS) did neither: it is a probe-script fix inside the evidence bank (ACCEPTED-FIX.json: `shared_per_step_path_change=false`, `answer_key_restaged=false`, `engine_wheel_changed=false`). The non-approval does not extend to a measurement-scope fix.
- Acceptance criterion 3 reserves the digest-move decision to the operator (print before/after digests, mark `FAIL_C13 / EXACTNESS_BLOCKED`, do not silently move the key); it does not forbid the fix. S3 and S4 assume the fix changes the engine wheel; the record shows the accepted fix did not, so C25 comparability is preserved.
- S5 is undercut by RULING-4527's finding: on gemma the top-2 pair itself differs (fast ranks 12167 second where graded does not) - the paths compute different scores, not merely different tie-breaks; and the divergence is deterministic and reproducible (Gate 11 reproduces every Gate 10 stream digest exactly) - a measurable defect on the board wheel, not a noise claim.

Conclusion: the strongest defensible position is not "no fix" but "the fix must stay in measurement scope (probe script), must not touch the engine wheel or the answer sheet, and any digest move must be printed and marked `FAIL_C13 / EXACTNESS_BLOCKED` for the operator's decision". That position is not refuted by the record - the accepted fix satisfies it. The "no fix at all" position fails against the operator's requirement line and against the accepted fix.

## Delivery checks

- Persona-leak grep on this card: 0 hits.
- Line-wrap check on this card (`scripts/line_wrap_check.py`): 0 hits (exit 0).
- Gates: ruff check on `scripts/` and `tests/` (All checks passed), ruff format --check (3 files already formatted), targeted tests `tests/test_r454_g11_probe.py` (5/5 OK via unittest).
- Worktree state at exit: clean.

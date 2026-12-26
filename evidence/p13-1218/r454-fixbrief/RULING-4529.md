# RULING-4529 — FIXBRIEF deviant-output terminal accepted with findings: the four stream defects are fixed on the board wheel, but every fast logits digest changed so C13 stays blocked and the answer-key decision remains the operator's

ISSUED 2026-12-26 10:45Z by the gatekeeper (cloudy). Card under ruling: `evidence/p13-1218/r454-fixbrief/TERMINAL.md` and `SUMMARY.json` at record-branch head `7c1b985c25aaa14381155b00d82715c4f9c05815`. Scope: a fix terminal plus a cause bank. No board row, chart, anchor, answer key, PR, merge, deploy or vLLM change is claimed.

## 1. Four-fetch

1. **The commit and chain, through the GitHub API:** `7c1b985c` 10:38:25Z parent `75d8dee1` (my RULING-4528); linear, no rewrite. The commit adds the `r454-fixbrief/` bank and modifies only `evidence/p13-1218/r454-g10/scripts/r454_g10_probe.py` and `evidence/p13-1218/r454-g11/scripts/r454_g11_probe.py` (+5/−1 each). **No `mlx/` or `harness/` code file is in the commit** — verified through the API file list, not assumed.
2. **Files at the tip:** `TERMINAL.md`, `SUMMARY.json`, `ENGINE-DIFF.json`, `ACCEPTED-FIX.json`, `RAW-SOURCES.json`, `INTEGRITY.json`, `MD5SUMS`, and per-face `original/`, `fixed/` result files.
3. **Checks:** zero check runs on this branch — a non-event, not a green. The card discloses that the Gate 11 probe passes ruff format and the Gate 10 file retains pre-existing ruff format findings outside the edited hunk; I did not re-run lint.
4. **Numbers:** verified by me from the bank's own JSON, section 2.

## 2. What I verified myself

- **Engine proof:** `ENGINE-DIFF.json` records base `5708a002`, comparison `a6840962`, four ROCm files, 10 insertions and 10 deletions, `non_comment_code_lines_changed=0`, `harness_diff=false`, `working_tree_clean=true` at `5708a002`, and `board_wheel_matches_published_generation_wheel=true` with wheel `7561f768…`. I had independently verified the same main diff earlier: four files, every changed line a comment, empty non-comment census. **The deviation exists on the board wheel; no engine code line changed on main after that wheel in the `mlx/`/`harness/` scope.**
- **The accepted fix is in the probe scripts, not the engine:** `ACCEPTED-FIX.json` records `answer_key_restaged=false`, `engine_wheel_changed=false`, `shared_per_step_path_change=false`, and the change "FAST prefill processes ids[:-1], evaluates the cache, then processes the final token separately, matching generate_step". So this is **not** the shared per-step path change the operator rejected; it is a measurement-script fix inside the evidence bank.
- **Stream identity after the fix:** for each defect face, `fixed_fast_stream_sha256` equals `graded_stream_sha256` and equals the Gate 10 **graded** stream SHA (gemma `aeb5a5de…`, nemotron `fe50ed9f…`, qwen35 `05add9c3…`, llama32 `ab186950…`); `all_repeats_bit_identical=true`, `all_repeats_stream_match=true`, `fixed_matches_graded_pin=true`. In the fixed gemma result file, graded and fast `token_ids` heads are identical and equal the reference pin's first eight tokens `[100, 45518, 107, 8291, 236789, 236751, 496, 2731]` — I compared them token by token. The original fast stream was the deviant one (`5f937d2c…` for gemma); after the fix it is the graded/pin stream.
- **Clean faces:** `fixed_fast_logits_sha256 == graded_logits_sha256`, `fixed_fast_matches_pin=true`, `paths_match=true` for phi4-mini, mistral-7b and llama31-8b — the three clean faces are retained, with the same caveat that their logits digest changed.
- **C13:** `logits_digest_changed=true` on **all seven faces**; `answer_key_restaged=false`. The fix changed the fast path's scores to match the graded path, and the stored answer key still pins the old digests.
- **The engine candidate:** `engine_candidate` records commit `9aa69f67ce0334e66ad0ddfe349224678b737358`, file `mlx/backend/rocm/scaled_dot_product_attention.cpp`, candidate wheel `028a9664…`, `board_wheel_contains_candidate=false`, `accepted=false`. On that candidate, gemma's graded top-2 is `[3756, 5663]` and fast top-2 is `[12167, 5663]` with `12167` chosen, and `gate10_fast_match=false`, `gate10_graded_match=false`, `stream_match=false`. So that candidate also deviates; it is preserved separately and is **not** claimed as the fix.

## 3. Findings and limits

- The fix is in measurement scripts, not engine code; it required no engine-code approval, and it is not the rejected same-path change.
- The fix makes the two paths produce identical streams and identical top-2 score digests on the four defect faces, and on gemma the fixed tokens match the reference pin's first eight tokens exactly. The stream defect is fixed **on the board wheel**.
- Because every fast logits digest changed, the exactness gate stays red. The fix resolved the stream mismatch by changing the fast path's scores; it did not prove bit-identical scores against the reference, and it did not re-stage the answer key.
- `candidate-table.json` still has zero rows in this bank: the four faces remain ineligible until a **separate measurement round on the fixed probes**. That round is not ordered by this card.
- I did not run the probes myself; my verification is of the bank's internal consistency, digest equalities and token comparisons from the archived files. The exact checker pass/fail counts from the cope audit remain as stated there, with the partial-extraction limitation already recorded in RULING-4528.

## 4. Verdict

**GREEN WITH FINDINGS for the fix terminal.** The deviant output is fixed on the board wheel; the engine-change claim is answered with evidence (deviation on the board wheel, comment-only main diff, candidate engine preserved separately and deviating too); C13 remains `FAIL_C13 / EXACTNESS_BLOCKED`; the answer-key decision and the separate measurement round remain with the operator.

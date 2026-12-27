VERDICT: BROKEN

Audit began at hosted record head 6c0f12ae369d9d4e69cb40f63fc4753bbff9bcbe. Hosted advanced to 7161946c0d7fa849288a542ee55a7fe46d984a02 during the review; the later FIXBRIEF-deviant-output.md was read from a separate archive extraction, and this card is rebased onto that tip. Reads came from isolated git-archive extractions; the lane worktree was not edited. No build, benchmark, or model load was run. The cited raw banks have zero blob diffs from their named heads (9ab17ff0, fe969d82, d9f84d05); later record commits add the ruling/brief files.

PER ASSERTION

A1 — NO as a general claim; the observed refutations DO follow.
Sources read: r454-g11/PRE-REGISTRATION.md and TERMINAL.md at 312cf22b (blob-identical to HEAD), raw/*.json at 9ab17ff0, scripts/r454_g11_probe.py lines 100-152, and tests/test_r454_g11_probe.py.
What the sources say and the recomputation: four faces × two paths × two repeats give 16 top-2 observations. For each of the eight face/path pairs, the two margins are bit-identical, so max-minus-min spread is 0.0 score units; the implemented tested spread is max(spread, 1e-12) = 1e-12. The observed median margins are gemma graded 0.07897377014160156 and fast 0.00289154052734375; nemotron 0.12421798706054688 and 0.30710792541503906; qwen35 0.03768730163574219 and 0.0024471282958984375; llama32 0.003749847412109375 and 0.0059490203857421875. Every observed margin is greater than 1e-12, so every observed near-tie condition fails.
Why the blanket claim does not follow: the pre-registration explicitly says that a zero spread uses a 1e-12 guard so an exact tie remains testable. The implementation also requires top-2 pair match, different chosen words, and chosen words from the pair. The existing test_exact_tie_uses_zero_guard returns NEAR_TIE_CONFIRMED for exact ties. Thus zero spread makes the observed nonzero cases fail; it does not make the whole test vacuous, and a nonzero margin below the guard can pass.

A2 — YES.
Sources read: r454-g11/TERMINAL.md raw top-2 table and raw/*.json at 9ab17ff0.
What the sources say and the recomputation: all 16 stored margins equal abs(score[0]-score[1]) from the raw float32 scores. Gemma graded has top-2 ids [3756,5663] and scores [24.75214385986328,24.67317008972168], while fast has [5663,12167] and [24.52324104309082,24.520349502563477]. The pair itself changes. Qwen35 has the same pair [2716,6365] but different scores: graded [21.05453872680664,21.0168514251709], fast [21.07256507873535,21.070117950439453]. Different scores at the same step are not merely a tie-break rule. The raw data prove different score values at the probed step; they do not prove a full logits vector or a whole-stream mechanism.

A3 — CANNOT TELL for the strong necessity claim; the current exclusion DOES follow.
Sources read: r454-g10/TERMINAL.md at fe969d82, r454-g9b/RULING-4526.md section 4, and the raw Gate 10 token arrays (raw blob diff from fe969d82: zero files).
What the sources say and the recomputation: 35 result files are present. Four faces have five present files each but zero valid steady samples; candidate-table.json has three eligible rows and four ineligible faces. In the steady sample0 records, first differing token indices are gemma 110/512, nemotron 11/512, qwen35 20/512, and llama32 384/475; the graded and fast arrays are not equal. Phi4-mini is equal throughout its 512 tokens.
The raw rejoin wording needs correction: in every retained steady qwen35 sample0-4 record, the fast array at the divergence and following positions is [2716,6365,314,58655], while graded is [6365,314,58655,318]. The fast array has an extra 6365 at index 21, so an immediate rejoin at the next position is not shown. Gemma and nemotron do rejoin immediately; llama32 does not, as RULING-4526 already says.
Why the strong claim cannot tell: the mismatch proves that the current rows fail the registered stream-identity condition and the operator's parity demand. It does not prove that sharing one per-step path is the only possible repair. No alternative post-processing/tie-break design or shared-path measurement was run. BRIEF-GATE12's statement that one shared path makes streams match "by construction" is a design assertion, not a measurement.

A4 — NO as written at the ruling's printed precision; the medians and two of three gaps reproduce.
Sources read: all 35 r454-g10/raw/*/*/*-unprofiled.json files, r454-g10/candidate-table.json, BOARD-MANIFEST.json at fe969d82 (blob-identical to HEAD), and RULING-4525.md section 3.
Method and denominators: for each face I selected the one non-cold, error-free rep per sample, required gate10_valid and stream_match, and took medians over valid steady samples. The three eligible rows each have n=5 samples. Published-row gap percent = (recomputed graded median tok/s / published BOARD-MANIFEST decode_tok_s - 1) × 100; the denominator is the published decode rate in tok/s, not the frozen pin. Frozen-pin percentages use decode_anchor_tok_s as denominator.
Recomputed rows (rates in tok/s; gaps in percent):
- llama31-8b: graded 70.44129548461865, fast 72.38703275260008; published row 70.5369; gap = (70.44129548461865/70.5369-1)×100 = -0.13553830035251124%. RULING-4525 section 3 prints -0.135539%, while the correctly rounded six-decimal value is -0.135538% (the terminal and candidate table carry -0.135538%). Frozen-pin percentages are 67.79720450877636% and 69.66990640288746% of 103.9 tok/s.
- mistral-7b: graded 85.33663546646592, fast 88.43156138607247; published row 86.3763; gap = -1.2036455990058426%, which rounds to -1.203646%. Frozen-pin percentages are 78.29049125363846% and 81.12987283125915% of 109.0 tok/s.
- phi4-mini: graded 72.36782306515465, fast 74.16530039290109; published row 72.5113; gap = -0.1978683803012138%, which rounds to -0.197868%. Frozen-pin percentages are 64.78766612815994% and 66.3968669587297% of 111.7 tok/s.
The four stream-defect faces have valid n=0, so they contribute no candidate median or published-row gap. The single llama31 printing discrepancy is small in absolute terms but is a real stale-number/rounding defect under the strict-board rule.

A5 — YES for the reference figures; the broader comparability and disposition claims are not independently proved.
Sources read: all five r454-g9b/raw/start*.json at d9f84d05 (raw blob diff: zero files), PRE-REGISTRATION.md, TERMINAL.md, raw/leg-b.json, and RULING-4526.md.
Recomputation from absolute eval_tok_s and prompt_tok_s values (all rates in tok/s):
- Decode values are 110.95724461954885, 111.42570495256791, 111.08772675890708, 111.10219014532254, 111.2325303010882. Median 111.10219014532254; min 110.95724461954885; max 111.42570495256791; spread 0.46846033301906687. Excluding start 1: median 111.16736022320538; spread 0.33797819366083104. Against frozen 111.7 tok/s, median deviation = (111.10219014532254/111.7-1)×100 = -0.5351923497560085%. Frozen 111.7 is above the measured maximum 111.42570495256791.
- Prefill values are 8773.661074728627, 9468.486784780715, 9453.842435959401, 9435.600578871201, 9458.413926499032. Median 9453.842435959401; min 8773.661074728627; max 9468.486784780715; spread 694.8257100520877. Excluding start 1: median 9456.128181229216; spread 32.88620590951359. Against frozen 9609.1 tok/s, median deviation = (9453.842435959401/9609.1-1)×100 = -1.6157347102288444%. Frozen 9609.1 is above the measured maximum 9468.486784780715.
These reproduce RULING-4526's displayed figures to its precision. The pre-registration defines the 1.0% disposition using decode only. It does not define a prefill disposition, so ONE_SAMPLE_MISS does not clear the measured prefill miss. RULING-4526 itself says the reference engine source was not re-read; raw/leg-b.json is a quote bank, not an independent source read. Therefore its comparability YES is UNSUPPORTED beyond the quoted source evidence.

A6 — YES for the classification below; the file-only rule has no operator-line source in the supplied orders.
See the dedicated A6 section. The strict-board implementation mismatch and the stream defect are additional technical blocks found by this audit, not operator rules.

A7 — YES for the requested scoped comparison and wheel identity; NO for an unqualified whole-repo no-code-change statement.
Sources read: git diff 5708a0027ab31b2afe987d608d0153f8447451f5..a6840962 for mlx/ and harness/, the changed hunks, r454-g10/PROVENANCE.json, all 35 raw wheel_so_md5 values, BOARD-MANIFEST.json, and FIXBRIEF-deviant-output.md at 7161946c.
Scoped diff: four mlx files have 10 added and 10 deleted lines (20 changed lines total); every changed line is a comment. harness/ has no diff. Thus no executable code line changed in the requested mlx/ or harness/ scope between the named main commits. Outside that scope, a6840962 adds scripts/board_manifest_check.py and scripts/p7_overlay.py, so it is false to say that no code line anywhere changed. FIXBRIEF's sentence "No code line changed on main after the board wheel" is correct only with its mlx/harness scope.
Identity: Gate 10 provenance records repo_head 5708a002 and wheel_md5 7561f76800808802b65e8e639e4d7b42. All 35 raw files carry that wheel_so_md5. All 10 BOARD-MANIFEST rows carry generation_wheel 7561f76800808802b65e8e639e4d7b42, so the probe wheel equals the published generation wheel. It does not equal every wheel in a published row: all 10 rows have mixed_builds=true; the seven AR rows name prompt wheel 30e46526, and the three MTP rows name the old 12-14 board build. No a6840962 wheel/build provenance was read, so the probe wheel is not proved to be a6840962's wheel.

A6 — BLOCK OWNERS AND FIRST REMOVAL

| Block | Owner | Source and reason |
|---|---|---|
| Frozen anchor table | (a) operator rule | harness/pins/llama-anchors-9070xt-1209.json says banked by op order; RULING-4524 says the operator's 12-02 freeze; operator-orders/2026-12-24.md and 2026-12-26-cope-and-dnd.md say anchors remain the operator's act. The gatekeeper's separate 1.0% decode disposition is (b), not the freeze itself. |
| Strict-board order | (a) operator rule; implementation defect is (c) | Operator id 1586225398612631656: "Use the strict board anything that fails fails" (operator-orders/2026-12-26.md). The record checker passes 10/10 rows, but the a6840962 strict checker, run against this record checkout and manifest, fails 3/10 rows (3/10×100=30%): three MTP prompt wheels are old and no current wheel is declared. The operator did not order that relaxation. |
| Answer-key exactness block | (a) operator rule for no re-stage, (c) technical defect, with (b) gatekeeper C13 label | r454-g8/TERMINAL.md records token pins 12/12 but logits pins 0/12 and FAIL_C13; r454-g10/TERMINAL.md retains FAIL_C13. FIXBRIEF-deviant-output.md at 7161946c explicitly says "No answer-key re-stage" and marks any digest move FAIL_C13 for the operator's decision. The technical mismatch and the operator's freeze are different owners. |
| Requirement that every ruling be a file | (b) gatekeeper self-imposed record rule | The record branch stores rulings as files, while the supplied operator orders require verbatim banking of gating orders, not a file for every ruling. No operator line creating this rule was found; its attribution as an operator rule is UNSUPPORTED. |
| Pre-registered test design | (b) gatekeeper self-imposed rule; design defect is (c) | BRIEF-GATE11 says it was ordered by the gatekeeper, with no operator tap needed. Gate 9B PRE-REGISTRATION names Cloudy RULING-4524 as its source. The Gate 11 zero-spread comparator is the gatekeeper's design, not an operator gate. |
| Choice not to order machine runs | (b) at RULING-4527; current execution order is (a) operator rule plus (c) technical defect | RULING-4527 says no new run is ordered; BRIEF-GATE12 says the measurement order is the gatekeeper's after operator approval. Later FIXBRIEF-deviant-output.md records the operator line "In the meantime get Jimmy to fix the deviant output no?" (id 1586319087695298563) and calls it execution work. That later order supersedes a gatekeeper-only no-run choice; it does not approve the same-path change or answer-sheet re-stage. |
| Four stream-defect faces / dual-ruler block | (c) technical defect | Raw Gate 10 arrays differ at the named positions; Gate 11 raw scores show different values at the probed step. The operator's parity line makes the failure blocking, but does not create the code defect. |

Remove first: the gatekeeper's self-imposed Gate 11 near-tie test design, replacing it with a pre-registered exact-tie and sub-guard control. It is wholly gatekeeper-owned and the existing unit test already supplies a non-vacuous counterexample. The strict-board checker mismatch is the first technical repair required before any board publication; the operator's strict-board order itself stays.

COPES FOUND

- Footnote that does the void's job — PRE-REGISTRATION.md's 1e-12 zero-spread guard and the extra pair/choice conditions survive inside a headline claim that the near-tie test "could not have confirmed a near-tie." The exact-tie unit test disproves the blanket statement.
- Stale number — RULING-4525 section 3 prints llama31 published-row gap -0.135539%; raw absolutes give -0.13553830035251124%, which rounds to -0.135538%.
- Mechanism story told as a measurement — BRIEF-GATE12 and FIXBRIEF say "GATE 11 proved the cause" / different score vectors and that no design can make streams match with different paths. The raw probe covers one divergence step and top-2 scores, not full score vectors, all per-step paths, or a shared-path control.
- Label that clears a failure — Gate 9B's ONE_SAMPLE_MISS / "anchor stands unchallenged" uses a decode-only 1.0% disposition while prefill median deviation is -1.6157347102288444% and the frozen value is outside the measured range. The label does not clear that prefill failure.
- Invented gate — the 1.0% anchor disposition and the near-tie run-to-run-spread test are gatekeeper-created rules; none of the quoted operator lines creates either threshold. They are not operator rules merely because they are pre-registered.
- Self-graded pass — the record branch's lenient checker reports PASS (10/10 rows), while the a6840962 strict checker run against the record checkout and manifest reports FAIL (3 faults; 3/10 rows = 30%). Gate 10/11 also call themselves GREEN WITH FINDINGS while C13 remains FAIL_C13 / EXACTNESS_BLOCKED.
- Wrong denominator / rounded denominator — Gate 9B grades against printed 111.7 and 9609.1 tok/s, while the anchor absolutes recompute to 111.67450024025285 and 9609.149325001474 tok/s (512/4.584753 and 978/0.101778). RULING-4526 names the printed divisor, so this is a denominator caveat, not a hidden arithmetic error; it is not exact anchor identity.
- Stale identity / mixed-base claim — the probe and all board generation_wheel fields match 7561f76800808802b65e8e639e4d7b42, but every published row is mixed_builds=true; AR prompt rows use 30e46526 and MTP rows use the 12-14 build. A claim that the probe equals "the published-row wheel" without the generation qualifier is wrong.
- Unsourced status — RULING-4526 accepts Leg B on the doer's quoted file-and-line evidence and expressly says it cannot re-read the reference source, yet publishes comparability YES. The independent source read is absent.
- Regression named as a follow-up — RULING-4525 names the published mistral gap -1.2036455990058426% and still accepts GREEN WITH FINDINGS; under the operator's strict-board wording, the gap is a named failure, not a pass.

REFUTED BY EXAMPLE

The known-good-source exemplar a6840962 does not refute the raw path difference, but it does refute the inference that an executable engine/harness code change after the board wheel explains it: the named 5708a002..a6840962 diff has zero non-comment changed lines under mlx/ or harness/. The reference anchor file also supplies exact timed absolutes (phi4 512 tokens / 4.584753 s and 978 tokens / 0.101778 s); Gate 9B's raw rates use the same token-count/time form, so the anchor is not shown to be arithmetically miscomputed. The measured non-reproduction remains a separate finding.

THE GAP

No full logits vectors, no whole-stream top-k trace, no shared-path control run, no independent reference-engine source read, no a6840962 wheel provenance, and no current-wheel declaration in BOARD-MANIFEST.json were available. The exact operator source for a universal "every ruling must be a file" rule was not found in the supplied durable orders. These gaps limit the rulings' general claims; they do not erase the raw observations above.

CHEAPEST NEXT TEST

The cheapest next test is the read-only engine diff required by FIXBRIEF, not another model run: compare `git diff --unified=0 5708a0027ab31b2afe987d608d0153f8447451f5 <working-tree> -- mlx harness` with the working tree's wheel/build provenance.
- If there are zero non-comment changed lines and the measured wheel is 7561f76800808802b65e8e639e4d7b42, the engine-change claim is refuted for that branch; the deviation exists on the board wheel and the minimal fix can proceed.
- If a non-comment line or a different wheel is present, name the commit/file and treat the branch-built wheel as a confound; use a same-wheel control before attributing the deviation to main.
The subsequent decisive measurement is one shared-path gemma probe at index 110. Matching token streams and answer-key logits support the fix; different streams keep the face ineligible, and any logits move keeps C13 EXACTNESS_BLOCKED.
The immediate file-only control is to keep both checker results beside any future board claim: current expected result is record checker rc=0 / strict checker rc=3 with three faults.

GATES

gates: ruff check ✗ (targeted existing Python sources; EXE001 executable-bit and I001 import-order findings; no source fixes made)
gates: ruff format --check ✗ (existing scripts would be reformatted; no source fixes made)
gates: targeted tests ✓ (board differential PASS: record rc=0, strict rc=3 with three faults; Gate 11 evaluator 5/5 tests OK with an import-only NumPy stub; the unstubbed run had a missing-NumPy ERROR)

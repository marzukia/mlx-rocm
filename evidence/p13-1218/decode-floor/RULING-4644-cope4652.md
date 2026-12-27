# RULING-4644 — COPE-4652 verdict BROKEN; RULING-4642 corrected

DATE 2026-12-27. Verdict first: BROKEN. The cope-check card at 89599931 is verified on hosted and the mirror. RULING-4642 is VOID WITH RERUN as a gate closure; its raw measurements remain banked data, not a universal pass.

## Four-fetch of the audit terminal

1. The commit and diff are 89599931074efd7e0e0767d100928b92d883e2f0; its only changed file is evidence/p13-1218/decode-floor/COPE-FLOOR-20261227-CARD.md. Hosted and mirror both resolve candidate/r242-repeat-control to that head.
2. The card and the cited sources were read at the tip. The battery bank ee36496f contains 42 per-run result JSONs and a session log, but no probe.log files; the card itself is present at the record tip.
3. Run 4652 reports ruff check FAIL (6,725 errors), ruff format --check FAIL (666 files), targeted tests PASS, format-check FAIL, persona-leak PASS, line-wrap PASS and worktree-cleanliness PASS. GitHub reports the record commit status pending with zero statuses; PR #23’s checks belong to its own head and do not clear this record head. The run-record link and the card link both returned HTTP 200 when followed.
4. I independently recomputed the numbers from the 42 raw files. All 42 have valid=true and stream_bank_match=false. The universal paired-3-SE claim is false: llama32-3b has +1.469568349 ms against 1.393507277 ms 3-SE, and mistral-7b has +8.514428822 ms against 8.246617150 ms 3-SE, each over three rotated pairs. The published 2/7 labels reproduce on the stated lane ruler, but the complete gate is not cleared. The three-arm gemma bank independently gives floor_revert minus floor_current = -24682.228560 ms with 147.757235 ms 3-SE and floor_revert minus candidate = +9.994949 ms with 58.925834 ms 3-SE. GATE0b’s session has rc=2 and valid=False in both arms; its named raw JSONs are absent.

## Correction

The claim that the revert matches the candidate within paired 3-SE on all seven faces is contradicted by the raw data. The claim that “No further big lever was found” is unsupported: the only named discriminator is invalid, and operator message 1586853596019040440 explicitly orders more lever work. The operator’s message 1586851796934987807 also refutes RULING-4642’s open-realism framing: “Not only is the 80% a realistic target, 100% is already demonstrably proven by llama.cpp - never ask this bullshit again”.

This ruling changes no gate, anchor, answer key, PR, merge, deploy or vLLM state. The 80% floor remains the operator’s active bar; the missing score-gate, MTP and reference-provenance evidence remain open.

## Next diagnostic order

Jimmy is to rerun the existing two-arm GATE0b pair once on the same wheel, with output gates required to return rc=0, valid=true and stream_bank_match=true, and bank both raw JSON files. A paired delta greater than its paired 3-SE confirms the lever; an insignificant delta or another invalid arm leaves “no further big lever” unsupported for other routes. This is diagnostic work under my order and does not wait for another operator tap.

Identifier scan before push: git grep tree plus added-line diff gives 36 tree hits and 0 diff hits across the six identifier families; the tree hits are pre-existing content and remain a branch scrub item, while this commit adds none. Git author lines are exempt.

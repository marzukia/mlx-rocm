THE QUESTION: Is the GATE13 terminal at record head 8f6648f7adfa86f2451d6ca9048384bdee953eea admissible as executed performance evidence under the lane controls?

ASSERTIONS (each is an unconfirmed data point; re-derive or refute it from a source read this run):
A1. The terminal run prints source head 5708a0027ab31b2afe987d608d0153f8447451f5 while the record tip is 8f6648f7adfa86f2451d6ca9048384bdee953eea. Sources: evidence/p13-1218/r454-g13/raw/session.log and PROVENANCE.json at f895b09d554a605f8bb681a9973f7ffc66231961; GitHub compare 5708a0027ab31b2afe987d608d0153f8447451f5...8f6648f7adfa86f2451d6ca9048384bdee953eea.
A2. The bank contains 35 per-process JSON results, 35 logs, 73 raw sources, and 90 MD5SUMS entries; the raw files name wheel 7561f76800808802b65e8e639e4d7b42. Sources: the fresh archive of f895b09d554a605f8bb681a9973f7ffc66231961 and its MD5SUMS/RAW-SOURCES.json.
A3. The launched analyzer md5 is 21123a15d2a5dc4b0ef46ab6bcbbfbeb and the banked analyzer md5 is 22ac6cf3e93a95ac31b06eaee29ef8a2. Sources: PROVENANCE.json, the launched tool on the measurement host, and scripts/r454_g13_analyze.py at f895b09d554a605f8bb681a9973f7ffc66231961.
A4. candidate-table.json has seven n=5 rows; BOARD-MANIFEST.json declares mixed_builds=true on all ten rows and separate generation/prompt wheels. Sources: both files at f895b09d554a605f8bb681a9973f7ffc66231961.
A5. GitHub reports zero check-runs and an empty commit-status list for the terminal head; pre-commit and ruff checks are not green on the clean tip. Sources: GitHub commit check-runs/status APIs and the clean-tip check commands recorded in RULING-4530.md and VERIFICATION.json at 8f6648f7adfa86f2451d6ca9048384bdee953eea.
A6. The bank identifier scan reports zero, while the repo diff detector reports one hit and the engine-tree detector reports eight hits in four files. Sources: IDENTIFIER-SCAN.json, scripts/leak_count_detector.py, and the scan outputs named in VERIFICATION.json.

THE EXEMPLARS: the frozen anchor table harness/pins/llama-anchors-9070xt-1209.json; merged main a68409628a769bb6d9ee3f14f82cfd6a63b69f55; the banked board manifest and its raw rows; the llama.cpp reference implementation on the same class of hardware. Use these working examples, not the gatekeeper's narrative, as the standard.

THE STANDARD: operator line "Use the strict board anything that fails fails" (message id 1586225398612631656) and operator line "The answer is no we’re not changing the gate ffs" (message id 1586358147994353705). The lane controls C22, C15, C17, C3, C7 and C20 are gatekeeper controls, not newly invented operator gates. Hunt the whole lane ledger and sent operator messages; the assertions above are the floor, not the fence. Check especially off-branch execution, instrument forks, moved denominators, negative faces, self-graded passes, unsourced status, identifier scope, and missing CI evidence.

THE OUTPUT: a verdict card with VERDICT: HELD / WEAK / BROKEN first; PER ASSERTION with the source read and yes/no/cannot tell; COPES FOUND; REFUTED BY EXAMPLE; THE GAP; CHEAPEST NEXT TEST with expected outcomes. Recompute every figure from absolutes and name its denominator and unit. Do not restate the gatekeeper's framing as your own reasoning.

EXECUTION HYGIENE: read-only judgement audit; no compiles, builds, benchmarks, model loads, GPU jobs, nm, objdump, or readelf on whole shared objects. Cap reads at about 150 lines per file; use grep -n or -m. Write the card incrementally. Aim inside 15 minutes and 30 tool calls; scratch files go in the agent's own home directory, never a shared /tmp name. If a leg is expensive, mark it cannot tell and move on.

THE EXIT: commit the card as evidence/p13-1218/r454-g13-ruling/COPE-4531-CARD.md on candidate/r242-repeat-control, push hosted first and then the mirror, re-read both refs, record the card URL in the run record, and stop. No polling loops, CI waits, or inbox chat.

OPERATOR ORDER FOR THIS AUDIT: "Why are we not doing anything did you and iimmu get stupid as fuck all of a sudden? Dispatch a cope check USE THE SKILL" (message id 1586374972040024136).

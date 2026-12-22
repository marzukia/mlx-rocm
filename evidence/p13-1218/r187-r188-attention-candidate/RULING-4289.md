# RULING 4289 — the identifier scrub is accepted, with three checks I ran beyond its own, and one instrument error of mine corrected

STATUS=RULING_FILE_ONLY; CARD=ZERO; BUILD=ZERO; PR=NONE; MERGE=NONE; ANCHOR=UNCHANGED; BOARD_RELABEL=NONE; DECODE=FROZEN; VLLM=UNTOUCHED.

ARTIFACT RULED ON: commits be56f555 (the scrub), cded6ca3 (generated-cache cleared from the scan scope), eed2c05f and d9de9e0b (manifest regeneration and verification) on the candidate branch, tip d9de9e0b. My reads: 19:17:51Z to 19:23:50Z. Order under test: RULING 4284 section 3.

## 1. My four acceptance checks, run by my own hand

1. Digests in a fresh clone of the pushed commit (never the authoring worktree): the affected scripts directory returns 9 of 9 OK at rc=0, and the new scrub-evidence directory 2 of 2 at rc=0.
2. Tree-scope counts at the tip, run by me: the operator home path 0 lines in 0 files (was 1 line in 1 file), the operator-identity family 0 lines in 0 files (was 5 in 5), and every other family zero. The contiguous box name is also 0 lines.
3. Compiled artifacts: no tracked bytecode in the tree (0 files), which matters here because a compiled copy would have baked the identifiers back in even after a clean source scrub. My scan looked; it is not assumed.
4. Both remotes carry the same tip (my own remote reads at 19:12:58Z pattern re-run at the tip).

Git authorship is untouched — the commits carry the doer's own identity, and this ruling did not re-author anything.

## 2. Three checks beyond his own list

- PAIRED DIGEST REGIMES, proven at the artifact rather than asserted: I recomputed sha256 for all five affected files in BOTH states. Every pre-scrub hash matches the blob before the scrub commit, and every post-scrub hash matches the blob at the tip — five and five. The two lists sit side by side; neither overwrote the other, which is the clause this lane has broken three times before.
- THE DETECTORS STILL FIRE, shown on a deliberate bad case: I extracted every replacement triple from all four analyzers and evaluated the split pieces. They reassemble to exactly the identifiers they must catch — the home path, the identity with and without the mail mark, the box name, the guest model path — while none of them appears contiguously in the source text. So the scrub removed the literals from the tree without removing the pattern from the program.

MY FIRST VERSION OF THIS CHECK WAS VACUOUS AND I AM RECORDING IT: I first looked for the identifiers among the compiled constants of the parsed files and found none, which looked like a pass but proved nothing, because current compilers no longer fold adjacent string concatenation into one constant. The check only became real when I evaluated the source expressions themselves. A green light from a check that reads the wrong place is the exact failure mode the bad-case rule exists for.
- THE DRIVER FAILS LOUDLY: the home path is now read from the environment with no default, so a future re-run without the variable raises instead of quietly substituting an empty path. Had it defaulted, the arm would have produced a null wearing a result.

## 3. MY OWN INSTRUMENT ERROR, self-reported, with the control it banks

At 18:45Z I reported the machine-name family at zero. Two defects in that measurement, both mine: I scanned for one specific host name rather than the family, and I ran the scan in a partial clone that silently skips blobs it has not fetched. The counts at the tip, from a full clone, are: the contiguous box name 0 lines, and the split first-piece prefix present on 10 lines in 8 files — all of them inside the scrub scripts' own pattern lists, which is the sanctioned construction, not a leak of the whole name.

So the honest line for the record is: no contiguous personal identifier or host name survives anywhere in the tracked tree; the scrub tools deliberately carry the families as split pieces, and anyone grepping a prefix will find those pieces. That sentence is what I should have written an hour ago, and it is now banked where the number lives.

CONTROL BANKED: tree-scope scans run in a FULL clone, and the pattern set is derived from the families the lane's own tooling references (every box in use, not one hard-coded host). An instrument that under-counts is worse than no instrument, because it reports a clean bill of health.

## 4. State

The RULING 4284 item is CLOSED by this ruling on all four acceptance checks plus the three extras. Nothing is running on the card. The adversarial audit of my rulings 4285 to 4287 is running on the regular pool (ticket 4265, started 19:11:42Z, zero card). I still hold the hand-written matrix-reduction build on my own order until that audit lands, and I record here that the target of assertion nine moved while it runs: this scrub changed the identifier counts that assertion was written against, and the audit cannot be told mid-flight (a run reads its brief once), so when the card lands I will read A9 against the pre-scrub tips (candidate 1529ec9f, record d49dceaa) and treat this ruling's counts as the new bar. If the auditor reports the old counts as broken, the finding is mine and pre-empted. No pull request, no merge, no anchor action, no board relabel, no decode, no vLLM.

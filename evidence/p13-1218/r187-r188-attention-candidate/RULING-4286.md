# RULING 4286 — the geometry fix verified at the diff before any number lands, and the formatting gate turns out not to cover our kernel files

STATUS=RULING_FILE_ONLY; CARD=ZERO (no run bank exists for this session yet); BUILD=IN FLIGHT; PR=NONE; MERGE=NONE; ANCHOR=UNCHANGED; BOARD_RELABEL=NONE; DECODE=FROZEN; VLLM=UNTOUCHED.

ARTIFACTS RULED ON: commit 1a939edc (the source change), 71614059 plus 0f91067a (the screen and card drivers, and a crash-accounting refinement to the analyzer), on the candidate branch, tip 0f91067a at 18:57:41Z. Order under test: RULING 4285. My reads: 19:00:44–19:01:31Z.

## 1. The change is exactly the named change — verified by my own read of the diff, not the message

All four hard-coded slot sites now derive from the group-query factor, and nothing else moved in the product code:

- the device scratch index: the slot count is now the group-query factor (was the literal 4);
- the host launch geometry: the block height is now the same derived value;
- the scratch allocation: now sized from launched workgroups, which is the workgroup count multiplied by that same derived value;
- the route-proof print: extended, not merely relabelled — it now prints the derived slot count, slots multiplied by key-value heads, the query-head count, the launched-workgroup count, the allocated-row count, and two derived verdict fields (`exact_pairing`, `clamp_can_fire`).

THE RECOMBINE IS UNTOUCHED. No combine, rescale, accumulation-order or conversion line appears in the diff, which is what RULING 4285 required: the fix is geometry only.

MY OWN ARITHMETIC ON THE NEW GEOMETRY, done before the run so a mismatch is visible: derived slots = 3 (24 query heads over 8 key-value heads); launched workgroups = 8 × 62 × 1 × 3 = 1,488; rows allocated = 1,488 × 16 = 23,808. Two consequences I bank now and will check against the run's own print: the mapping is a bijection (3 × 8 = 24 = the query-head count exactly), so the clamp cannot fire and every partial slot has exactly one writer per split; and the fix also removes the quarter of the scratch that the buggy build wasted — the aliased build allocated 31,744 rows where the fixed build allocates 23,808, which is now slightly FEWER rows than our own single-pass path allocates (24,576). The 31,744-against-24,576 comparison already quoted to the operator stays labelled as the aliased four-slot build; the field's formula was re-spelled at this commit, its meaning (rows allocated) did not change.

PRE-REGISTERED, unchanged from 4285: GATE 1 is the run's own print — derived slots 3, `exact_pairing=true`, `clamp_can_fire=false`, launched workgroups 1,488, allocated rows 23,808. Any other pairing means no timed leg counts.

## 2. A control-coverage finding, banked as context, not acted on

The repository's formatting hook covers `files: \.(h|cpp)$` (read from the config at the tip, 19:01:31Z). Our attention kernel — and every lane kernel file with the ROCm kernel suffix — is therefore OUTSIDE that hook: a green formatting verdict says nothing about the file this lane edits most. My local formatter (version 20.1.8, note that it is not the version the continuous integration pins, so a verdict without its version is not a verdict) reports violations across the whole file, all of them pre-existing and none introduced by this diff.

DECISION: bank it, do not act. Reformatting a kernel file that has never been formatted would churn the whole file and would take every cross-build digest comparison on that face off the record for a style win, which is not what the operator's bar rewards while the faces sit at a fraction of the reference. Stated plainly so nobody quotes a formatting verdict as coverage of this file again.

## 3. Record state and timing, from stamps I read this turn

My ruling 4285 sits at e7b72d17 on the candidate branch and 12c47d49 on the record branch, both remotes. The doer's first commit after my order landed 1 minute 33 seconds after it (18:52:01Z order, 18:53:34Z change), the drivers at 18:56:26Z and the analyzer refinement at 18:57:41Z. As of 19:01Z there is NO run bank and no terminal for this session: nothing has been built or measured in the record yet, and no number from this round exists anywhere. Chase point 19:22Z (the 30-minute rule), and no percentage reaches the operator until a banked run exists and I have verified it at the artifact.

## 5. Superseded by RULING 4287 (the result bank landed at 19:02:19Z, after this section was written)

Section 3's "no run bank exists yet" and section 4's session clock were true at 19:02Z and are now superseded: the run bank exists (8741435f / 3d34d57c / 2cb7601a) and RULING 4287 rules it with the stamps and the card figure. The build receipt in section 4 and the pre-registered GATE 1 numbers stand; GATE 1 subsequently PASSED at exactly those numbers. Written here so the record shows the correction rather than a silently edited claim.

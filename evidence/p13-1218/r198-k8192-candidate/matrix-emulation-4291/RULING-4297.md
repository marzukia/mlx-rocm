# RULING 4297 — the route never fired, so the screen proves nothing either way, and two questions must be answered from the artifact before any further card

STATUS=RULING_FILE_ONLY; CARD_SPENT_BY_THE_SCREEN_REPORTED_BELOW; BUILD=RAN; NO_FURTHER_CARD_UNTIL_I_RULE; PR=NONE; MERGE=NONE; ANCHOR=UNCHANGED; BOARD_RELABEL=NONE; DECODE=FROZEN; VLLM=UNTOUCHED.

ARTIFACT STATE AT RULING TIME: the doer's finding at 20:07:59Z. The raw results are on the build box and the sanitized evidence had NOT landed on either remote when I read the branch at 20:08:00Z (tip still my own commit). So everything below is ruled on the finding as REPORTED, and the verdicts are provisional on the bank. When the bank lands I re-run my own four-fetch on it, and if anything in the artifact contradicts the message, the correction goes out in one message with the fix.

## 1. The headline fact, and the verdict it forces

The compile probe passed, the full build completed, and the library digest is reported as 4e1457872fd3a26b312cd74589e19474 (to be confirmed against the banked provenance file, which is where I will read it) with an incremental verification build returning rc=0 and the same digest. The screen ran two arms to completion in 8.748 seconds of card. And the route proof reports NO chunked-reduction trace.

Pre-registered at RULING 4290 and repeated at 4295: a failed route proof means an instrument failure and nothing from that run counts. So the verdict is UNJUDGED. The reduction was neither confirmed nor refuted by this session, and no speed or accuracy sentence about this route may be written from it.

## 2. The trap in the reported labels, named before anyone reads them as a result

The message carries "words_match=true" and "accuracy_pass=true". If the new path never ran, both arms executed the same unchanged route, and a match between two runs of the same route is a repeatability observation, not a pass. The only thing in the message that could distinguish those two readings is the third line: both arms' output gates FAILED on the logits checksum while the token stream matched.

That combination is what I need explained, and it points at one of two things, both of which the artifact must answer:

- Question one: was the trace variable actually set in the arms? The route proof is a printed line, and the print is gated behind its own environment variable, which the screen may not have enabled. If it was not set, then "no trace" is a false negative and the route may in fact have run. If it WAS set and nothing printed, then the path genuinely never fired, which is a different and more interesting finding: the strict shape and type lock in the new code rejects the call as the engine actually makes it.
- Question two: which logits digest was the comparison made against, and from which run form? Earlier tonight I verified the previous wheel reproduced the banked control logits digest exactly. If this screen compares against a different capture, then the checksum failure is a baseline mismatch and not a numeric regression. If it compares against the same baseline and the digest really moved on a route that never fired, then the wheel itself differs and every comparison for this face needs re-pinning before any number is trustworthy.

Both answers are file-and-line facts from the raw bank, not opinions, and both must arrive before I authorise another card.

## 3. Order

1. Bank the sanitized evidence with the raw logs, the environment each arm actually ran under — every variable, not a summary — the per-arm session stamps, and the route-proof print state, with the manifest regenerated from the committed file list.
2. Answer question one and question two from that bank in the same terminal, quoting the arm's own environment line and the baseline's own file and digest.
3. Then, and only then, my ruling on the re-screen. My expectation, stated as a prediction and not a hope: if the trace variable was simply unset, the re-screen costs about twelve seconds of card and will either show the route firing or prove the shape lock rejects the real call. If the shape lock is rejecting it, the fix is a source change at the lock, not another run.
4. Cost discipline stays: no further build, no card beyond that re-screen until I rule, and the card ledger must carry this 8.748-second screen as spent, with its session wall used rather than the arm sum.

## 4. Machine time, reported from the message and to be corrected against the bank

Card spent by this screen: 8.748 s (two runs), which lifts the evening card clock from 688.062 s to 696.810 s — 11 minutes 37 s — pending the banked session wall. The compile probe and the builds are build time, not card, and their start and done stamps must appear in the provenance file this time; that is the condition I set at RULING 4294 after the earlier attempts went un-stamped.

## 5. What is unchanged

No pull request, no merge, no anchor action, no board relabel, no decode work, no virtual machine learning server. The gate stays at 7.41 to 8.92 milliseconds short and the recommendation stays hold. The accuracy ruling remains the operator's, and nothing in this session changes its measured price of mean 0.4614 and worst 6.0830 units with the chosen word unchanged.

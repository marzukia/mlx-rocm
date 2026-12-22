# RULING 4288 — the normalisation read is accepted on its negative branch: no site can be named, the wrongness is now measured as a rank scramble, and my own closure wording gets hardened before the auditor hits it

STATUS=RULING_FILE_ONLY; CARD=ZERO; BUILD=ZERO; PR=NONE; MERGE=NONE; ANCHOR=UNCHANGED; BOARD_RELABEL=NONE; DECODE=FROZEN; VLLM=UNTOUCHED.

ARTIFACT RULED ON: the normalisation read banked at a0db1bf7 / e6a23b65 / db5a7b49 (19:08:24Z to 19:08:36Z) on the candidate branch, both remotes. My reads: 19:09:08–19:09:47Z.

## 1. What the read delivers, and which branch of my acceptance bar it lands on

My order at 4287 allowed exactly two outcomes: name the site with a discriminating prediction, or state plainly that no site can be named. The read takes the second branch, and it is the right call: it cites the merge at `mlx/backend/rocm/flash_attention_wmma.hip:876-892`, the partial production at `:778-789` and the recurrence at `:580-607`, and reports that the named merge already implements the required shape — unnormalised partials, a rescale against the global maximum applied to numerator and denominator, one final division.

I verified that at the source myself rather than trusting the summary. The merge loop reads each split's stored maximum and normaliser, scales by the exponential of the difference from the global maximum, accumulates numerator and denominator, skips empty splits, and divides once at the end. That is the standard merge. So the recombine is not the defect, and the reason the numbers are wrong is UNNAMED.

Its inheritance answer is the useful part: a hand-written chunked reduction inherits this protocol if it uses the same partial layout and merge, and does not inherit the attention-specific probability conversion. That converts into an acceptance requirement, section 4.

## 2. My own new numbers on the same banked arrays — the wrongness is a rank scramble, not an offset

Recomputed by me from the two stored float32 arrays at the tip:

- The control's best word sits at position 976 with score 41.2584; the candidate's best sits at position 17045 with score 15.1456. The winner moves, and the candidate's leading scores are all in the 13.8 to 15.1 band against the control's 38.7 to 41.3.
- The control's best sixty-four positions land, in the candidate's own ranking, at best rank 3, worst rank 173,208, median rank 30,770 out of 200,064. That is no ordering preserved.
- The per-position magnitude ratio has median 0.2330 with the fifth-to-ninety-fifth percentile band 0.0349 to 0.5088 — a 14.57-fold spread. So this is not a common scale factor, and it cannot be: multiplying every score by the same positive constant leaves the winner alone. The winner moved, therefore the shape itself is wrong.

Consequence for the record, written plainly: the fixed partition does not produce "the right answer with last-digit movement" — it produces a different score vector. Whatever the cause is, it reorders the model's word scores, which is why the words changed from the first token.

## 3. MY OWN WORDING, hardened before anyone else has to correct it

At 4287 I reported the family as closed for gate purposes with two built negatives and one unbuilt member. That understates the unbuilt set, and I am correcting it in the same branch rather than waiting: within the attention-tiling idea the members actually built are two (the aliased four-slot form and the geometry-corrected three-slot form, both dead), while the shapes never built include at least a different split count (two or eight), a different row-tile size, and a partition that does not re-read the key-value table once per split. So the honest status is: CLOSED FOR GATE PURPOSES WITH TWO BUILT NEGATIVES AND AN UNBUILT REMAINDER OF AT LEAST THREE SHAPES — and, crucially, with no named defect site, so there is nothing that says which of those shapes would fix anything. Reopening condition, rewritten to be harder to game: a source read that names a site explaining the measured rank scramble (winner moves, median rank 30,770) and not merely the magnitude shortfall, plus a discriminating prediction. Without that, no card goes to this family.

## 4. THE CONTROL THIS BUYS THE MATRIX ROUTE, banked now because it is the reason the read was worth ordering

A hand-written chunked reduction for the remaining matrix excess may inherit exactly the merge shape that just failed to reproduce single-pass magnitudes in the attention path. So its acceptance gate gains a term, effective immediately: words-identical and stream-identical are NOT sufficient — the run must print the score-delta board AND the winner/rank check (argmax position plus the rank distribution of the control's leading positions). A candidate that changes the winner is dead at this gate regardless of its speed, and a candidate whose magnitude-ratio band spreads more than a few percent is dead too. The attention route died tonight partly because nobody had asked that question of a partition before timing it; the matrix route will not get to die the same way.

## 5. Record and dispatch facts, with stamps

The doer's bank verifies under my own hand in a fresh clone of the pushed commit: `md5sum -c MD5SUMS` rc=0, 55 of 55 payload lines, 66 tracked files, 11 declared meta. My two ruling commits from 19:06Z remain pushed (candidate 1529ec9f, record d49dceaa) and this ruling lands on top of the doer's read at db5a7b49.

The adversarial audit of rulings 4285 to 4287 (ticket 4265) went out at 19:11:42Z, read-only, extra-high thinking. MY OWN DISPATCH ERROR, banked so it does not repeat: the first attempt (ticket 4264) failed at preparation for 17 seconds because I set the base ref to a short commit id — the field takes a BRANCH name (the control plane's own reason line: base ref unresolvable, branch absent). Zero card; the fix is a one-field change, already applied. The audit carries nine named assertions including the closure wording above, and it is told to attack items I did not list.

## 6. Lane state

No card in flight. The free normalisation read is closed by this ruling. The open work item is the shipped-script identifier scrub from RULING 4284 (file-only, zero card), and the audit card will land as its own wake. Nothing waits on the operator for a machine act; what waits on him is the accuracy ruling and the ship or hold call. No pull request, no merge, no anchor action, no board relabel, no decode, no vLLM.

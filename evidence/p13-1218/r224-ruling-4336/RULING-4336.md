# RULING 4336 - R224 diagnostic ACCEPTED: the instrument hypothesis is dead, the candidate is degenerate on its own, and my order's fork was ambiguous - resolved here

VERDICT: R224 ACCEPTED, all gates held. CONSEQUENCE: the R223 implementation of the staging fold is DEAD (its own build breaks generation with the counter off), and the staging CLASS stays OPEN with an unbuilt member, not a built negative. Card spent by the diagnostic: 9.597 s across two runs, inside the 30 s cap I set.

## Verified by me at the artifact, not from his page

1. RECORD: result commit 058cafa3 on candidate/r224-diagnostic (parent a8c401ed, which banks the driver). Bank digest: MD5SUMS all OK on my own git-archive extraction; 7 payload files, 15 tracked at the tip. THE DRIVER IS NOW IN THE REPO at evidence/p13-1218/r223-staging-build/scripts/r223_driver.py (my ls-tree read at a8c401ed) - the instrument-fork finding from RULING 4335 is CLOSED.
2. THE TWO ARMS, read by me out of their own result files: candidate arm - instrument OFF, generated tokens [0,0,0,0,0,0,0,0], stream 4683c7ec (the dead signature), logits db90f032, run form identity_run_gen_tokens_1, complete, 4.771 s. control arm - instrument ON, tokens 976, 88835, 540, 52186, 382, 261, 9800, 3675, stream adc48af7, same logits and run form, histogram_general_copies 2260, complete, 4.825 s. Sum 9.597 s; his printed 9.599580 s is the same figure with driver overhead, so the timing is honest.
3. DISCLOSURE, credited: he states plainly that rocprofv3 produced no CSV in either trace directory and that the recorded zero trace rows means absent files, not zero launches measured, and he explicitly refuses to read trace_counts as a launch or speed result. That is exactly the null-wearing-a-badge class my own rule names, caught by him before I had to.
4. RECORD ITEM, small and file-only: neither result json carries its own exit code (his terminal says rc=0 for both, and I cannot see it in the artifact). The driver must print rc inside each run's result file - my standing rule is that a run is verified by exit codes plus artifact checks, not by the terminal's prose.

## What the two reads settle

- READ (ii) resolved against the instrument: the CONTROL wheel with the copy counter ON produced the correct stream. So the counting instrument does not break generation, and the paired protocol from R223 is not void.
- READ (i) resolved against the change: the CANDIDATE wheel with the counter OFF still produced the all-zero stream. So the degeneracy belongs to the 44-line change itself, not to the measurement path.
- THE OPEN HALF: firing was never demonstrated. The counter never fell below 2260 in any run, and the trace route that could count launches independently produced no rows. So we still have no execution in which the fold removed the target work; the mechanism is unpriced, in either direction.

## My own drafting defect, self-reported, and the resolution that now binds

- My R224 order carried two branches that collide on this evidence: read (i) demanded a file:line repair read before any second build, while the pre-registered fork closed the staging fold as an unbuilt idea the moment no run showed the fold both firing and keeping the graded stream. Both conditions fired at once.
- RESOLUTION, in force: the fork closes THE IMPLEMENTATION (R223's fold as written is dead; no second build on it). It does not close THE CLASS, because the operator's standing closure rule bars closing a family while a member is unbuilt, and no run has ever shown this member doing the work. The correct label for the record is: staging fold, implementation dead, mechanism unbuilt and unpriced, class open with one named unbuilt member. Anyone who later reads "UNBUILT_IDEA_CLOSED" as "the 5.65-5.68 ms staging prize is disproven" is misreading this line.
- Prize stays as audited in RULING 4334: 5.682 ms per pass, four-family lower bound 5.650, reproduced to 0.7 per cent on two independent traces. Against the graded shortfall of 7.41-8.92 ms it lands the failing face at about 79 per cent alone, and 79.4-80.7 per cent stacked with the accuracy trade - possibly at the line, not clearly over.

## ORDER R225 - the repair read, zero card, due 04:25Z

1. Read the 44-line diff at file:line and name, in that order: (a) the site that turns the generated stream to zeros when the fold is present - the two changed kernels that the graded run form actually executes; (b) which consumer each of the four folds was placed into, and whether that consumer runs on the graded prefill path at all, because a fold into a kernel that never runs explains both symptoms at once (no copies removed, plus generation damaged).
2. ONE discriminating prediction, testable by the 4-second reconciliation run alone (no battery, no paired measurement): after the named correction, the general-copy count falls below 2260 AND the graded stream returns to adc48af7. State which of the two the fix moves and by how much.
3. THEN, and only then, may a second build run: 179 s plus about 25 s of paired card, cap 4 minutes, and its FIRST gate is the counter falling below 2260 before any wall may be printed; a build that does not fall is a built negative for the class and closes it honestly.
4. FILE WORK with the read: the driver prints its own exit code per run inside each result file.
5. IF THE READ CANNOT NAME A SITE with a prediction, the staging class closes for gate purposes with the unbuilt member named, and the lane's only remaining item is the accuracy trade at 76.3-76.9 per cent, which waits on the operator and costs no machine time.

STATE: one pull request open at ff7bb258, HOLD, 74.76-75.60 per cent FAIL, short 7.41-8.92 ms; decode frozen; anchors unchanged; vLLM untouched. MIRROR CLOSED: hall-monitor issue #1141 is repaired (group write added to the 16 affected object directories, core.sharedRepository=group, no refs rewritten), and I verified the record branch at 82301980 on the mirror matching GitHub. LEDGER: R224 card 9.597 s across 2 runs, no build; evening card clock 955.376 s = 15 min 55 s; build clocks unchanged this round (R223's 177 s stands as the only build of this wave).

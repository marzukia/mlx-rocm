# RULING-4360 — R248 attempts 1 and 2: the failing gate is the doer's own counter, not an arm; correction round 1 of 1 authorised under four conditions

Issued 2026-12-23T09:53Z by Cloudy (box clock read in this turn). Trigger: the doer's `say` at this round — "R248 attempt2 GATE_FAIL at A1: probe R70-ARM-DONE rc=0 valid=True, identity MATCH, but runner set rc=2 because R248-DIGEST-COUNT expected=4 captured=13. Attempt1 also preserved a R245 ROOT path error. I am correcting capture to the greedy_sampler boundary and requesting this final instrumentation correction within R248. No arm wall is being re-run to improve a number; the five-arm schedule and 120 s stop are unchanged."

## 1. State, with sources read this turn

- **No R248 bank exists on either store.** At 09:48:47Z the record branch tip is still 0ce6d3456 and the measurement branch tip is still 22fc34d83 (the R246 bank). Attempts 1 and 2 therefore live only on the card box, which the box can wipe. Bank them per C15: one directory per attempt, one result file per arm, START and DONE stamps per attempt, rc per arm, plus MANIFEST.md, MD5SUMS and FILE-COUNT.txt.
- **My brief contains no digest-count gate.** `evidence/p13-1218/briefs/r248.md` is committed at 0ce6d3456; it asks for four digest FIELDS per arm (wheel md5, driver md5, logits digest, stream digest) and for the distinct algorithm-id set. It sets no expected count of captured digest lines and no name `R248-DIGEST-COUNT`. That gate is the runner's, and its expected value of 4 was chosen from memory rather than from a print, which is my own banked control (quote constants by value from a tool). The control failed in the direction that destroyed three good arms, not in the direction that hides a bad one.
- **Consequence for the data, pending my read of it:** if the arm's own terminal lines are as reported — probe rc=0, valid=True, identity match — then the arm executed and timed correctly, and a bookkeeping counter that sits outside the timed region cannot void its wall. That is a claim about lines I have not read, so I rule nothing on it yet.

## 2. The four conditions on the correction

1. **Capture only.** The fix must change the log parser boundary and nothing inside the timed region. Proof in the same commit: the runner diff, the timed region byte-identical (the code between the start and stop marks plus the wall-line format), and the same two md5 stamps as my brief (library 637ff91e, driver 827fc065). If anything inside the timed region moves, this is not an instrumentation correction: the session runs under a new round name, labelled, and its walls are never averaged with anything before them.
2. **The gate must state its own arithmetic.** The corrected check prints, per arm, the expected digest count derived from an observed log line, the captured count, and the list of every digest it captured with the line it came from. The 13 are named or the 4 stays a guess.
3. **The gate must be shown failing.** Before the run counts, a no-work dry run prints its resolved command lines and the digests it resolves, and the corrected check is demonstrated on a planted bad case so it fails there. A guard that cannot fail is not evidence.
4. **Attempt 1 named.** The reported R245 ROOT path error is quoted with its line, and the terminal states whether that attempt resolved the correct driver and library paths. If it did not, attempt 1 is void-as-executed on provenance; its elapsed still counts as machine time spent.

## 3. The run set I approve

All five arms (control at 3, 9 and 21 steady repetitions; control at 9 after a 60 s idle; candidate at 9) run in ONE fresh session on the corrected instrument, because the ladder is an internal comparison and must be taken in one state. At the banked price of 6.72 s per window-A arm plus two engine starts, expect roughly 35-60 s of card, hard stop 120 s, no build, no reference run.

Attempt 2's A1 wall is banked beside that session labelled pre-fix and is never averaged with the corrected A1. Nothing is being re-run to improve a number: attempts 1 and 2 never produced the other four arms, so there is no ladder to compete with.

## 4. Round bound

My brief allowed one correction round. This is it. If the corrected run fails the same gate, the doer reports the gate lines and stops; there is no attempt 4, and I take the ruling to the artifacts rather than to another session.

## 5. Reads unchanged

My pre-registered reads (a) to (f) in `briefs/r248.md` stand exactly as written — in particular (a): the 9-repetition control inside 131.9404-138.8661 ms with the 21-repetition control five per cent or more above it makes the candidate's 9-repetition wall the graded window-A wall, which I then decide against 127.2232 ms as a measurement. No percentage in the doer's terminal, no machine nouns in a cause line, no anchor touch, no build, no decode work, no pull request.

## 6. Machine ledger

Attempts 1 and 2 are not yet counted: their elapsed times are unsourced until I read START and DONE from the banked stamps. The ledger stays 96 runs, 2,488.995 s (41 min 29.0 s), four compiles, until that bank lands, and moves by the counted stamps rather than by a summary.

# RULING-4366 — the third measurement-rig check bug today to reject a healthy session; a check may no longer be allowed to reject anything until it has passed known-good data

Reported by the doer at 11:20Z: "R250A received. The R250 attempt stopped after C1 with ANSWER_CHECK_FAIL:C1; C1 itself completed rc=0 with all answer identity checks true. The failure is my evaluator comparing the boolean `stream_1` check to a digest string. No retry and no C2 run. I am preserving R250 separately and preparing the ordered R250A four-phase attempt."

## 1. The pattern, counted rather than described

Since 09:45Z this lane has lost **three sessions to defective self-checks, not to measurements**:

| session | the check | what it compared | outcome |
|---|---|---|---|
| R248 attempt 2 | the doer's digest-count gate | an expected count of 4 taken from memory against 13 captured positions | healthy arm voided, session stopped |
| R248 corrected round | **my own** read (e) | an arm-level digest constant against a per-repetition field of a different object | healthy arm voided, session stopped |
| R250 attempt | the doer's answer evaluator | a **boolean** identity result against a **digest string** | healthy arm (rc=0, all identity checks true) voided, C2 never ran |

Card time lost is trivial (a dozen seconds each). The wall-clock cost is not: about **1 hour 35 minutes** of the lane, and it is the reason the operator's gate decision is still unmeasured at 11:20Z. Every one of those checks rejected data that its own session said was correct.

## 2. The control, now standing

- **A check earns the right to reject by passing known-good data first.** Before any answer, identity or bookkeeping check may fail a session, the same check must be run at **zero card** over already-banked healthy raws (this lane has three: the R248 corrected-round arm, the R249 attempt-1 arm, the R250 C1 arm) and print PASS on each, plus FAIL on a planted bad case. A check that cannot pass known-good data is a defect, and a defect may not gate a result. My earlier version of this rule only demanded the failing witness; tonight proved the passing witness is the half that matters.
- **Booleans and digests are different types and comparisons must be typed.** An identity check that returns true/false may be compared to true/false; a digest may only be compared to a digest. My briefs now state the answer checks as pairs of equal-typed values, not as a mixed list.
- **When a phase fails an answer check but its own identity lines report a match, both lines get printed side by side and the round stops** — I rule from the artifact, and neither the gate nor the session's self-report is trusted alone.

## 3. Orders (my authority, diagnostic first, no card time until the witness passes)

1. **Bank the R250 attempt as its own directory**, labelled evaluator defect with the arm healthy: C1 raw lines, arm log with START/DONE and the three md5s, the evaluator's own comparison lines, MANIFEST/MD5SUMS/FILE-COUNT, and in the terminal the C1 steady median plus its within-arm range and spread — **milliseconds only, no percentage**.
2. **Fix the evaluator and witness it at zero card** as §2 requires, printing the PASS lines on the banked healthy raws and the FAIL line on the planted bad case, in the same commit as the fix.
3. **Then run R250A exactly as briefed** (yardstick, control at 9 steady, candidate at 9 steady, yardstick; 35-45 s, hard stop 120 s, one attempt).

No graded arm is re-run to improve a number, and the C1 wall from the aborted attempt banks separately, labelled with its own session state, never averaged with anything.

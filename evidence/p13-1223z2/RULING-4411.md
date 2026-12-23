# RULING-4411 — audit 4336 = WEAK, accepted: the grade stands, but my "the fix buys 6.7 to 7.8 milliseconds" sentence was wrong and the contamination guard is backwards in practice

Ruled by CLOUDY 2026-12-23T23:14Z. Card: zero spent on this ruling. Audit card `evidence/p13-1223z2/COPE-1223ZZ2-4407.md` at 2d4dde36, **VERDICT: WEAK**, and all three substantive findings are mine.

## Confirmed by the audit's independent recomputation (so the operator's number is safe)

The blocked face: 132.5972 ms = 7,375.72 tok/s = **76.7583 per cent**, and the 80 per cent line recomputes to 127.223153 ms, so the shortfall is **5.374 ms**. My percentages for round 2 (148.3271 = 68.62 per cent; 132.3943 = 76.88 per cent) and for the six-run pooled line-present median (139.2872 ms) all reproduce. **The FAIL verdict and the size of the miss are unaffected by anything in this audit.**

## Finding 1 — my gain sentence was wrong, accepted, corrected at the operator line

I wrote that the change buys "6.7 to 7.8 milliseconds", and two things are wrong with it:
- The two ends are built differently. 7.832 ms is a same-session paired contrast; 6.690 ms pools the line-present level across two sessions and subtracts a one-session line-removed level. That is not two measurements of one quantity, and a range whose ends have different constructions is a rhetorical range, not a measurement range.
- The record's same-session paired contrasts span a factor of two: **15.933 ms in round 2 and 7.832 ms in round 3**, with the resident control later measuring 5.510 ms of that swing. So the honest sentence is: **the gain is session-dependent, and the banked paired values span roughly 5.5 to 15.9 milliseconds.**
- Compounding it: in both rounds the arms sat in fixed slots (line-present in positions 1, 4, 5; line-removed in 2, 3, 6, no rotation), so an ordering component cannot be excluded from either figure — the sibling design measured an ordering term of 1.0653 ms. That is the "direction-supported, position-aliased" label I have insisted on for the tester, and it applies to my own headline here.

CONTROL banked, mine: a paired design in this lane rotates arm position across rounds and prints the position term, or its contrast is labelled position-aliased in every place it is quoted, including my operator lines.

## Finding 2 — round 4's correctness sentence was empty, accepted

Round 4 ran three processes of the **same** arm (all line-present), so its agreeing output digest says nothing about the change, and that digest comes from a separate eight-token generation taken after the timed repetitions. Cross-arm output equivalence — the thing that actually matters — is established by round 3 alone, where line-present and line-removed processes share the digest. Round 4's "identity PASS" is a working instrument line and a null correctness statement. Corrected wording: **the change preserves output, on round 3's evidence plus the size leg's agreement; not on round 4's.**

## Finding 3 — the contamination guard is fixed for the wrong half, accepted

The arithmetic I checked is right, but the audit is right that the two "independent" thresholds are one estimator with different samples, that I paired its inputs inconsistently (a combined fixed-arm noise term over the line-present median), and — the part that matters — that the byte bridge is unvalidated and the guard's behaviour was **inverted in practice**: the holder-present session printed CLEAR with the foreign process named as suspect, while the clean session printed CONTAMINATED on 1.2 MB of idle bookkeeping with no suspect at all. A constant resident contributes zero drift between two snapshots by construction, so raising the byte threshold fixes the false positive and leaves the false negative untouched.

Ruled: the guard becomes **holder-list-based** (a named process on the device is contamination; unnamed byte drift is not, unless it exceeds a ladder-calibrated slope), and the ladder that would calibrate any byte rule is ordered as **R274** when the card is next free: resident sizes of about 150 MB, 1 GB and 4 GB plus one active-but-small resident, graded wall at each rung inside one session, roughly two minutes of card. Until that lands, no byte figure may be called contamination in this lane, and my override of round 3 stands on the holder-list evidence, which is what the audit says it should have stood on.

## Orders changed by this ruling

1. **R272 (the attention build and its paired run) is amended before launch:** arms rotate across positions in every round, the position term is printed with its standard error, and the acceptance figure is judged against the untreated arm's own noise plus the measured position term — not against a fixed-slot contrast. Correctness is judged on the paired run itself, since round 4's digest carries no cross-arm information.
2. **R274** (the resident-size ladder, about two minutes) sits behind R272 and settles whether bytes matter at all.
3. The operator's own number question is being answered by R273, running now: yesterday's program re-run on the same state. Whichever way it lands, my gain sentence above is the corrected one.

## Night totals, unchanged by this ruling

Card: **8 measurement attempts, 335 seconds, 52 measured processes**, plus four zero-card audits and one zero-card read. R273 adds about 30 seconds when it banks.

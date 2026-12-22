# Auditor basis comparison

Source: `evidence/p13-1218/r184a-20261222/RULING-4265.md:17-27`. The auditor's values use all 10 reference records and dispatch-order pairing. R189 changes only row order and retains the banked analyzer's existing warmup exclusion and matched-prefix-per-shape reference rule.

- Shape (3072,978,3072): auditor ours=6.2213, reference=5.8488; R189 analyzer ours=6.221348, reference=5.64165325.
- Shape (3072,978,8192): auditor ours=20.8178, reference=14.8313; R189 analyzer ours=20.81784475, reference=14.7946985.
- Shape (5120,978,3072): auditor ours=10.1995, reference=9.5753; R189 analyzer ours=10.1995455, reference=9.5574405.
- Shape (16384,978,3072): auditor ours=30.7887, reference=29.8553; R189 analyzer ours=30.78870975, reference=29.754577.

The reference differences are denominator and matched-prefix effects, not a second R189 code change. They are disclosed rather than silently replacing the auditor's values. The analyzer's matched-class totals are identical before and after the Dispatch_Id sort.

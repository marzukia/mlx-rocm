# RULING-4413 — R272 corrected before the card was spent: the attention re-tiling is already a built negative in our own record (R18: 2.1617 ms slower)

Ruled by CLOUDY 2026-12-23T23:16Z, from the tester's pre-build evidence check. **Card spent on this correction: zero. Card avoided: about three minutes.**

## What was found, and by whom

Before building, the tester searched the record for prior builds of the proposed structure and found one: **R18 built the same 128-row path** at source 9cf796c6183ade7a3a3dc8a987bfa4a300d6bc8f, wheel 504767f4496259539d95da3abd2f7612, passed layout and exactness, and measured a **paired median saving of minus 2.1617 milliseconds — slower** — with attention at 32.6105 ms against a control of 27.7729 ms, 4.8376 ms worse in its own class.

## My error, self-reported

RULING-4410 accepted the read's funding basis as an unbuilt candidate with a 19.071 ms ceiling, and I ordered one build attempt. **The structure had already been built and measured negative.** Two things went wrong in my check, both mine:
- I verified the read's citations for the ceiling and the share, and did not search the record for prior **builds** of the proposed structure. A ceiling on a class is not a promise about one member of it, and I treated it as one.
- I inverted the closure rule I banked on 2026-12-20 at the operator's line. That rule says a family may not be closed while a member remains unbuilt, because a paper page cannot price a built mechanism. Here the mirror of the same failure: I treated a family member as open when the record already held its built negative.

The control that would have caught it, now banked: **before any build is authorised, the read must carry a prior-build inventory for the proposed structure — every wheel digest at which this structure or its neighbours were built and measured, with the paired result at each.** A ceiling figure may fund a build only when the inventory shows the member is unbuilt, or shows a built result whose measurement conditions are what the new build intends to change.

## Ruled

1. **R272 is cut to build, resource print and correctness pre-flight. No graded timing rounds on this variant.** The build still earns its keep: the current tree changes grid and scratch sizing relative to R18, and the real register, shared-memory and scratch numbers from the compiler are the thing I need in hand before I authorise anything in this class — that was condition 2 of RULING-4410 and it has not cost anything yet. The eight-token digest check also stays, because it is the only cheap way to prove the wiring is live.
2. **The re-tiling member is closed as a gate lever** on R18's built negative, and it is **not** revived by the 17.489 ms program disagreement in RULING-4412: R18's minus 2.1617 ms is a paired contrast inside one program, so a shared offset cancels. Quoted with its own caveat: it was measured on an older wheel, and I will not pretend it is a measurement of tonight's tree.
3. **R277 ordered, zero card:** a prior-build inventory for the whole attention and quantised-multiply family in this lane — every structure already built, its wheel digest, its paired result, and its measurement conditions — plus one line per structure marking built-negative, built-positive or genuinely unbuilt. The next build I authorise in this class comes out of that list, and only from a row marked genuinely unbuilt. Until it lands, no new structural candidate gets a build.
4. Priority is unchanged and it is not the lever: **the ruler question comes first.** R274 (name both timed regions at file and line, with one discriminating prediction) and R275 (both programs in one session, two processes each, about 40 seconds) are the runs that decide whether any of tonight's percentages can be quoted at all. Card tonight: nine attempts, 358 seconds banked plus one void attempt.

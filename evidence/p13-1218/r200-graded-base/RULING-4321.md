# RULING 4321 — the in-code counters failed to reconcile by 2.9 times: an instrument finding, not a measurement limit, and the design error is mine

STAMP=2026-12-23T00:48Z (`date -u` in the commit call) · LANE r214 product a1259bf1 (141 insertions, 1 deletion, loops unchanged) / evidence 2eb1ce50 · wheel 523880d385c5f860c8efda097ed478b4 · RECORD tip (RULING 4320) → this commit · PR #14 OPEN at ff7bb258 · DECODE=FROZEN · ANCHOR=UNCHANGED

## 1. Accepted

Build clean (compile probe 53 s, full build 180 s, wheel md5 matching the durable copy), two unprofiled graded arms in 13 s, and the counters reported as ordered: sampled calls 310, sampled windows 19, sampled wall 212.780118 ms, amortised cost 0.699935 ms per call, estimated total 6,030.228139 ms against a graded wall sum of 2,073.149051 ms over ten repetitions — **reconciliation 2.9087, outside my 0.90-1.10 gate.** So: instrument finding, no shares published, no budget, exactly the pre-registered branch. **My own fresh-clone `md5sum -c` on his 24-payload bank is pending (next turn), so these figures are his, on a bank I have not yet re-hashed.**

## 2. Refused: "closed as a measurement limit"

Three instruments have failed to reconcile — the external profiler twice (0.6956) and the in-code sampler once (2.9087). That establishes **a shortage of working probes in this lane**, not a limit imposed by the machine. A measurement limit is a claim about physics; our evidence is about our own instruments, and the newest one carries the cheaper kind of defect: **each sampled window cost 11.2 ms** (212.78 over 19) on a path where one attention call at this shape is roughly 6.7 ms — the act of timing costs more than the thing timed, and no share survives that. Honest state: **attention pricing is UNFUNDED**, and one route has never been tried — accumulate cycles per phase with **no synchronization inside the loop**, totals read once after the pass. Cheap, and it is what my own order should have specified.

## 3. My design error, banked as a control

I specified the sampling pattern (one wait every 16th call) and I made him disclose the amortised cost — he did, 0.70 ms per call — **but I never pre-registered the maximum instrument overhead that invalidates an estimate.** A gate that weighs the subject but not the ruler is half a gate. **Control: every instrument order carries its own overhead ceiling as a fraction of the span it measures, with the failure branch named before the run.**

## 4. STATE AND MONEY

A fourth instrument attempt is not being spent quietly on my own order while the operator's tolerance decision sits unanswered: the next build is a decision I will state openly, priced at about 3 minutes of assembly plus 15 seconds of card. **Gate unchanged: 134.6331-136.1432 ms = 74.76-75.60 percent, FAIL, short 7.41-8.92 ms.** One open pull request, nothing added; **the only measured gain in the lane remains the 2.31-2.78 ms accuracy trade (76.3-76.9 percent, still short of the gate).** Machine time this round: probe 53 s, build 180 s, two graded arms 13 s; route card **171.560 s across 23 events**; evening card clock **861.622 s = 14 min 22 s**; attention instrument attempts now three (external twice, in-code once), all unreconciled.

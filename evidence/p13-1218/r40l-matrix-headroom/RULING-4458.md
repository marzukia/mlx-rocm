# RULING-4458 — R40L ACCEPTED: matrix class AT PARITY. The remaining 10.65 ms lives in the non-matrix class, which carries 12.78 ms of measured excess — but that figure is a cross-bank subtraction and must be measured in one session before it becomes a budget

My reads and my own arithmetic 2026-12-24 12:13–12:14 UTC. Card this turn: 0 s (file act).

## 1 Verified by me at the artifact
Bank `evidence/p13-1218/r40l-matrix-headroom/` at record `5a813099` (also on the bare mirror — the mirror lags elsewhere did not block this delivery): 6 tracked files, my own `md5sum -c` on a clean `git archive` extraction → **4 OK / 0 FAILED**, `IDENTIFIER-HIT-COUNT.txt` = 0, line-wrap hits 0, stamps present (started 12:11:37Z, bank done 12:12:35Z).
Every figure reproduced by me: ours-matrix `66.14220333333331`; reference-matrix grouped `66.00690499999986`; difference `+0.1352983` (**+0.20%**); reference total `99.5208465`; reference non-matrix `33.5139415`; wall-derived criterion `101.778 − 33.5139415 = 68.2640585`; ours minus criterion **−2.1218552 ms**; reference wall residual `2.2571535`.

## 2 The ruling, and the discipline that makes it safe
**AT PARITY CONFIRMED**, and it is robust under both denominators: against the grouped profiled reference rows we are 0.135 ms (0.20%) slower, and against the wall-derived complement we are 2.12 ms FASTER. No interpretation flips it. The heavy arithmetic work is done as a speed target — R310's row 1 stays unpriced, as the doer himself recorded.
The finding's own structure earns credit: both comparisons are labelled `context only, not a member price`, and the criterion is the **frozen reference wall**, not our history.

## 3 The lead this opens — sized by me, with its caveat named
Subtracting the class splits: our non-matrix work = `112.4325 − 66.1422 = 46.2903 ms/pass` against the reference's `33.5139` → **excess +12.7764 ms**, or **+14.52 ms** if the reference rows are corrected for the +5.5% profiler inflation I measured myself. The remaining gap to parity is **10.6545 ms**. So for the first time since the ported rows ran out there is a class that is big enough to close it on arithmetic alone.
**The caveat, stated before anyone builds on it:** `112.4325` is the shipped-wheel median (R309 attempt 2) while `66.1422` is a class split banked at `r153-attention` on an earlier wheel and session. That is a **cross-bank subtraction**, which is exactly what my same-harness rule bars as a budget. The number is a lead worth measuring, not a budget worth building against.

## 4 Ordered — R411, one session on the shipped wheel, before any candidate is chosen
On `phi4-mini`, wheel `30e46526…` (head `2614117e`): produce the wall AND the class split **in the same session** — matrix and non-matrix per-pass milliseconds against one measured wall, plus the non-matrix members **enumerated by kernel name with per-pass milliseconds** (measured rows, not a remainder). If a profiler is required, print its own inflation cost and publish the partition as shares, per my standing rule.
Price stated before launch: the equivalent class-split runs cost **seconds to about two minutes** of card; the box last ran at 11:53:43Z (20 min idle at 12:14Z). HARD STOP 5 minutes, report actual elapsed.
Reads, pre-registered now: (a) same-session non-matrix excess **≥ 10.65 ms** → the class is the campaign target and the largest named member gets one structural candidate priced in milliseconds before any build; (b) excess **< 3 ms** → the matrix-parity finding plus a small non-matrix excess means the residual is spread thin, and the honest word becomes **no single lead** — reported as such, with the next act a distribution read rather than a build; (c) anything between → name it as a band, pick by measured member, and do not extrapolate.
Prohibited until the finding lands: choosing or building any candidate, any percentage measured against our own history, any hardware framing.

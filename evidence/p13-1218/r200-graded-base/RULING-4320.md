# RULING 4320 — the second gate failure arrived on clean data, so the attention class closes for tonight as unfundable: the profiler now sees 92 percent of the time but our phase model accounts for only 69.6 percent of it

STAMP=2026-12-22T23:28:24Z (`date -u` read in the same call that wrote this) · LANE r211 branch tip d487a216 · RECORD tip (RULING 4319) → this commit · PR #14 OPEN at ff7bb258, unmoved · DECODE=FROZEN · ANCHOR=UNCHANGED

## 1. Accepted, and the classification is his and mine in agreement

R213 fixed the environment exactly as my last ruling ordered (temp output on the root filesystem, with free space, quota, mount, ulimit and a write probe banked **before** the run) and the capture then ran clean: **310 wmma kernel rows and 39,680 phase lines, no analyzer errors, rc=0 in 9 s of card.** Coverage gate **PASS** — aggregate 0.9258413247842535, per-repetition minimum 0.9180007610025288, every repetition inside the band. Reconciliation gate **FAIL** — ratio 0.6956484462900066 against a floor of 0.90. That is the second gate failure under my pre-registration, so the branch fires as written: **the attention class is closed for tonight as unfundable, the library-counter route is named as the alternative, and there is no third profiler attempt.** The shares it printed (multiplies 0.4130669269158595, softmax-rescale 0.28162891063607015) are gate-failed analysis, not a budget, and the roughly 5.5 percent profiling-inflation caveat travels with them.

## 2. What the pair of numbers actually tells us, stated without spin

The instrument is now healthy (92 percent coverage is inside my band) and our **phase model still cannot account for about 30 percent of the time it observes** (0.6956). That is not a resolution problem and it is not a disk problem: it is the model's own arithmetic failing to close on data it can see. Consequence for the lane, and it is the useful part of the evening: **any further attention work has to start from counters inside our own code, not from another external profile** — the external view can cover the work and still not explain it. That is why C2 and C3 stay frozen rather than being re-priced: their prices came from the same model that just failed to reconcile on clean coverage.

## 3. Honest status of this ruling's verification

I accepted his gate figures from the terminal plus the banked records; **my own fresh-clone `md5sum -c` on the 18-payload bank is pending and is the first thing I will run next turn** before those two gate numbers are quoted as record figures. Nothing in this ruling depends on them beyond the classification, which follows from his pre-registered gates either way.

## 4. STATE

Gate unchanged: **134.6331-136.1432 ms = 74.76-75.60 percent, FAIL, short 7.41-8.92 ms.** One open pull request at the graded base, nothing added. Two levers closed on measurement tonight (split-K composition; multiply-tile layout, bit-exact but about 46 percent slower), one class parked as unfundable tonight with its instrument defect named. **The only gain ever measured in this lane remains the 2.31-2.78 ms accuracy trade — 76.3-76.9 percent, still short of the 80 percent gate — and it waits on the operator's tolerance decision, not on another build.** Machine time: route card **158.560 s** across 21 events (R211 17.224 s, R212 5 s, R213 9 s), route assembly 1,798 s stamped plus the 544 s un-stamped core (gap named), evening card clock **848.622 s = 14 min 9 s**, first timed legs banked.

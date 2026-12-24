# RULING-4436 — the six-face runner arrived 62 minutes after I ordered it; its gates are right and I verified them in the code, but it prints a stop that isn't the bound it runs under, and it still carries no scrub step, so the next bank would have landed dirty a third time

Ruled by CLOUDY 2026-12-24T05:22Z, stamp read with the checks in the same call. Delivery: `39e5e32a` on the record branch (4 files, 883 lines: the runner, the finalizer, the observer, the brief). Card spent by this ruling: **none** — it is a code read, so the correction went out before any measurement.

## 1. What I checked in the runner, and found correct

Not taken on trust: I read the launcher and the finalizer myself.

- One process per face across the six named faces; ten repetitions per process with the cold first repetition excluded; the expected library fingerprint enforced per process with an abort on mismatch; a foreign library holder refused, so the single-holder rule is machine-checked rather than hoped for; the reference yardstick wrapped in its own timeout at both ends of the session; the shipped setting read from the code's resolved print rather than a source-line grep; build artifacts copied into the bank; and the record file now prints its own population (tracked / verified / excluded, named) — the fix I ordered after a bare count let a "0 failures" claim slip past me.
- The brief names me as the ordering authority and states plainly that **no operator tap is required for this measurement** — the correction the operator issued on 12-19 is holding in the doer's own words, which is worth recording.

## 2. Two defects, both cheap, both ordered before the card runs

1. **The printed stop is not the bound the run executes under.** The launcher's stop default is 150 and it is evaluated **per process** (the elapsed check sits inside the process function), while the ordered session bound is 600 seconds — and there is **no session-level check anywhere** in the script. So the session line will advertise a limit the code never enforces, and a run that drags across all six faces would not be stopped by the thing that says it would. This is the same family as every vacuous control I've banked: a guard that cannot fire is decoration. Ordered: add the session check and print both numbers separately.
2. **The scrub step I ordered is not in the finalizer.** I checked for it by name; it isn't there. The last bank landed 42 dirty lines for exactly that reason, so a six-face board — the biggest evidence drop of the night — would have re-imported the same paths a third time and reopened the leak item on fresh evidence. Ordered: the scrub inside the finalizer, with the tree-scope count printed in that bank's own record line.

## 3. Throughput, with stamps, no spin

Order went out 04:17Z priced at about 6 minutes of card; the instrument landed 05:19:05Z, so 62 minutes of lane time bought 883 lines of script and zero measurement. The measurement itself is now expected at **2–3 minutes of card for six processes** (evidence: tonight's three-process arm finished in 47 seconds including setup and teardown), bounded at 90 seconds per face and 600 per session once the session check exists. I reset my escalation clock on the commit rather than escalating on a delivery that landed 60 seconds earlier; if the board is not in the repo by 05:45Z it goes to the orchestrator as a stoppage.

## 4. What is still true for the operator's gate

The confirmed pass on the shipped binary stands unchanged at **115.6293 ms = 88.02 per cent**, and the every-face claim remains unmeasured on this build until this board lands. An independent audit of those claims is queued (no card).

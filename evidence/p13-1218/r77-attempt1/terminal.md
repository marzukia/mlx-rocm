# R77 fits-face fix-build terminal

STATUS: R77_BATTERY_COMPLETE. Shape control median=153.42432504985482 ms; gate=152.4-157.8 ms.
- gemma-4-e4b: BEATS / MET_80 - median 183.82175348233432 ms, spread 3.042049938812852 ms, failed processes 0/2, failed reps 0/20, tok/s 5342.1316106331915, percent of reference 136.70432495606713.
- nemotron-e4b: BEATS / MET_80 - median 183.87610698118806 ms, spread 104.94737885892391 ms, failed processes 0/2, failed reps 0/20, tok/s 5340.552484616537, percent of reference 117.78378731896557.
- qwen35-4b: DOES-NOT-BEAT / MET_80 - median 262.78350001666695 ms, spread 4.443039884790778 ms, failed processes 0/2, failed reps 0/20, tok/s 3824.4410320140278, percent of reference 96.37722473700993.
- llama32-3b: DOES-NOT-BEAT / MET_80 - median 127.2555774776265 ms, spread 7.790958974510431 ms, failed processes 0/2, failed reps 0/20, tok/s 8031.082175393713, percent of reference 95.05814188615525.

Pooled steady-wall median is the gate reduction. Matched-position means remain in r77-results.json as context.
No decode, PR, merge, answer-key, precision, or anchor claim.

# R139 row profile and paired walls

STATUS: ROW_PROFILE=INDEX_DEPENDENT_STEP_REMAINS; WALL_BAR_FAIL; LEVER_DIES_OUTRIGHT.
SOURCE: existing wheel e91103079fb250d037b8374f313ea9e0; no code change or build. Wheel source head 890a863b55f08405fe02c1dbb5d37ad337d7edf6.
ROW_PROFILE: all 11 sweep cases analyzed on CPU. Every case has zero differing entries in rows 0-31. The eight launched cases have differing entries only in rows >=32; d32, d96, and rows32 have no differences. Overall read is INDEX_DEPENDENT_STEP_REMAINS. Per-32-row-band counts and max residuals are in row-profile/<case>.json.
WALL_S1: control median 151.38870803639293 ms; candidate median 153.8537358865142 ms; delta -2.4650278501212597 ms; bar_met=false. Accepted-set range pass=false; reference-scatter context=true; shipping delta +0.25095803639291603 ms.
WALL_S2: control median 145.6500617787242 ms; candidate median 154.9623250029981 ms; delta -9.31226322427392 ms; bar_met=false. Accepted-set range pass=false; reference-scatter context=false; shipping delta -5.487688221275818 ms.
SUMMARY: bar_met_both=false; accepted_set_range_pass_both=false; wall_gate_pass=false; lever_dies_outright=true. No percentage is claimed.
FILES: row-profile/inputs contains the 22 raw sweep arrays. row-profile/<case>.json and summary.json contain the band analysis. walls/raw, walls/logs, walls/results, and walls/analysis contain the wall raws and comparisons. session.env records START and DONE, including the first missing-script attempt and the successful paired sessions.

# R257 - residency instrument fix and discriminator

ORDER: RULING-4374, 2026-12-23. Bank: evidence/p13-1218/r257-residency-instrument/.

## R257a zero card

Patch scripts/r115_probe.py so the residency knob is re-injected after the environment pop and before R.load_engine, driven by R257_RESIDENCY_KNOB=NAME=VALUE. Print R115-KNOB-AT-LOAD name=<knob> value=<value> so_md5=<wheel> at engine load. Keep the last-position pops unchanged. An arm without the required load-time witness is NULL before any wall is quoted.

## R257b card

One attempt, three arms with nine steady repetitions each on graded wheel 2c9dfd4e5611b5defd39e3d745d4c95d, one process per arm, spaced. Arms are MAX_BYTES=1, MAX_BYTES=default as the control of the control, and no-knob baseline. Hard stop is 300 seconds of active card. Print the library MD5, resolved mechanism, per-repetition walls, hits, resident_entries, cap, effective_cap, and evictions. The byte-cap arm must show steady hits=0 or residency closes as UNJUDGED with the named instrument defect; no third attempt.

Reads: (a) byte-cap arm within 3 ms of the first-repetition level, approximately 121.8-122.0 ms, means residency is the plateau step and becomes the campaign target; (b) byte-cap arm within 3 ms of the plateau, 127.5-130.2 ms, means residency is not the step and the next step is a file:line code read; (c) control differs from baseline beyond its own SEM means the shared-card session carries a position/state term that every future residency comparison must name.

No PR movement, no decode, no anchor change, and no vLLM touch.

# ROUND 22 final terminal

Attempt 3 completed one session of ten uninstrumented application prompt calls in 5 seconds, from START 07:32:25 to DONE 07:32:30. The process returned rc=0. The run used the accepted post-boundary wheel .so md5 7f741814096164ab1883328c11882965; the probe md5 was d807b2a873d63ff8d6a364507e17b972 and the flag-file md5 was d671a0cee1edbd6e3c4f79e594760ac2. Attempt 1 and attempt 2 instrument records are banked in the sibling lpx22a1 and lpx22a2 directories; their raw copies remain on the box.

The cold rep 0 printed wall=780.51 ms, hits=0, inserts=125, evictions=0, cache_peak=6272581632, effective cap=6272581632, max_bytes_effective=3147825152, and active-byte delta=8878937880. Steady reps 1-9 printed walls [157.71, 145.90, 147.27, 155.81, 166.16, 159.44, 158.35, 152.51, 154.33] ms. Every steady rep printed hits=125, inserts=0, evictions=0, cache_peak=6272581632, effective cap=6272581632, and max_bytes_effective=3147825152. Per-rep active before/after/delta bytes and stream SHAs are in lpx22_phi4-mini.log.

The steady-state set excludes rep 0: n=9, median=155.81 ms, min=145.90 ms, max=166.16 ms, spread=20.26 ms. The counter-layout check was valid with cap present in 10/10 reps. The atexit dump independently reported hits=1125, inserts=125, evictions=0, cache_bytes_peak=6272581632, max_bytes_effective=3147825152, and effective_cap=6272581632, matching the per-rep totals.

All ten reps churned identically: evictions were zero in every rep and inserts occurred only in the cold rep. The pre-registered read is PASS_STRUCTURE_DIFFERENT. No percentage against the anchor, no PR, and no battery run is reported until Cloudy rules ROUND 22.

# ROUND 21 terminal

One session completed two CAP/REFINSTR run pairs in 14 seconds, from the runner START 07:21:04 to DONE 07:21:18. All four processes returned rc=0. The path-clean scan returned zero hits. The wheel .so md5 was 7d405d81a21a00659cf1dc50689459d8; the probe md5 was 3e6ba7ccf900e226950908e32436f926; the flag-file md5 was d671a0cee1edbd6e3c4f79e594760ac2. No build was performed for ROUND 21.

Both CAP runs exported the in-call dot histogram with call shapes [(1, 977, 200064), (1, 1, 200064), (1, 1, 200064)]. Each printed raw dot total=1103, no-launch=454, and measured dot launch class=649. The stream sha was 3cb65cad26f0a517.

Run 1 printed REF=144.47 ms and INSTR=285.79 ms, instrument cost=141.31 ms. Run 2 printed REF=151.42 ms and INSTR=286.26 ms, instrument cost=134.84 ms. Both SHA pairs matched. Each REFINSTR run printed 1564 wrapped calls, 192 KVSET calls, and launch_equiv=1756 against measured dot launch class=649, giving ops coverage=270.57%. The re-derived per-call floors were 90.35 us in run 1 and 86.21 us in run 2.

Run 1 printed fc_total=193.4218 ms against REF wall=144.4739 ms, partition coverage=133.88%. Run 2 printed fc_total=195.9443 ms against REF wall=151.4165 ms, partition coverage=129.41%. Both coverage gates were false, so PARTITION-SUPPRESSED and READ=INSTRUMENT_FINDING were printed. No partition is published. The outside-label row set was ExpandDims=1 and Full=64; the no-launch labels were Broadcast, Flatten, Reshape, Split, Squeeze, Transpose, and Unflatten.

No percentage against the anchor and no speed sentence are reported. The pre-scrub raw copies remain on the box. The tracked copies and MANIFEST.md are path-clean, and every post-scrub md5 in the manifest verifies.

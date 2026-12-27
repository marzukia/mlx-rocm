# ROUND 20 terminal

One run completed. The runner START was 07:12:46 and DONE was 07:12:53, seven seconds. The process rc was 1 because the output gate failed. REF and FIX each printed rc=0 and survived 5/5 timed reps. The wheel .so md5 was 7d405d81a21a00659cf1dc50689459d8; the flag-file md5 was d671a0cee1edbd6e3c4f79e594760ac2; the probe md5 was b3cc4434c5081af78b79be29b9c4c52a. No build was performed for ROUND 20.

The output gate generated the same eight token ids in both arms: [976, 88835, 540, 52186, 382, 261, 9800, 3675], count=8, with matching timed stream sha adc48af7fc0a03dc. The last-position logits checksums did not match: REF d2f51eeedc58d24621b7dbfdd06088393b057167a423ec70fdeff7956f4f293c versus FIX db90f0326f0b0c001bde9c943805ac8646ecc875015cd7b23486d16c145c2fc4. The output gate therefore did not pass, and the logits are not claimed to be bit-identical.

The paired savings in ms were [19.22, -8.14, 6.22, -3.72, 6.72]. The paired median saving was 6.22 ms and the sem was 4.75 ms. Under the pre-registered thresholds this is NO EFFECT on the graded region, with no regression pairs. This classification does not clear the failed output gate.

Every REF rep printed flag=<absent> and returned shapes [(1, 977, 200064), (1, 1, 200064), (1, 1, 200064)]. Every FIX rep printed flag=1 and returned shapes [(1, 1, 200064), (1, 1, 200064), (1, 1, 200064)]. The per-rep walls and allocator active-byte before/after values are in lpx20_phi4-mini.log. No percentage against the anchor is reported. The pre-scrub raw copies remain on the box; the tracked copies and MANIFEST.md are path-clean and their post-scrub md5s match.

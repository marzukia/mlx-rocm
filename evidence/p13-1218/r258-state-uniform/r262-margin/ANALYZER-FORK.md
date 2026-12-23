# R262 analyzer fork

Launch record tip 3d8b58cac20e96adb354607d11f0e91f70ef02ab carried r262_eval.py md5 fd188dc8ddbba11175cdcd5ab73e58b8. The merged record at 2c6577338978bedc10580d23795a55bbc6d0ad6e, reconciled from 3379f06aaa5b16070a2e8dea0cd6af0b45c69bf9, carries r262_eval.py md5 ebe7c9ad8752b3d06bf3af1c72580691. Neither copy was overwritten.

The bank-time merged analyzer was run by path on label-normalized copies. The original raw JSON and logs remain preserved. 105 per-process plateau, raw-median, slope, slope-SE, t, stall-count, and stall-index fields were compared; zero differences were found.

Session 1's launch pool was PENDING_OTHER_SESSION with n=18. The merged analyzer completed the n=25 pool after session 2 arrived. Session 2's launch pool and the merged pool are identical: mean 126.81111914105713 ms, SD 1.0672054138126283 ms, SEM 0.21344108276252566 ms, margin -0.41203391194287065 ms = -1.9304339474387842 SEM against 127.223153053 ms. Verdict: UNRESOLVED.

Session-shift quantities printed by the merged analyzer: difference_of_session_means_ms=1.4043353730812669; extreme_cross_session_span_ms=4.661903600208461; condition_met=true; verdict_application=NONE. Cloudy retains verdict application.

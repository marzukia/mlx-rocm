# R35-R40 governance records

Cloudy's 13:2xZ governance finding is preserved: 11 GPU sessions, 239 seconds in-session, and 126 seconds yielding nothing. The per-attempt rows below are the doer's raw-stamp records; missing DONE values are marked absent rather than inferred.

- R35a attempt 1: START 12:42:51; N=420/500/978 ARM DONE rc=0 at 12:42:58/12:42:59/12:43:00; session DONE and runner rc absent. Prompt contamination; later N=420 timing is 9 tokens.
- R35a attempt 2: START 12:43:29; DONE 12:43:36 rc=1; 7 seconds. Attempt 3: START 12:43:53; DONE 12:44:00 rc=1; 7 seconds. Attempt 4: START 12:44:19; DONE 12:44:26 rc=1; 7 seconds. Attempt 5: START 12:44:41; DONE 12:44:47 rc=1; 6 seconds.
- R35a attempt 6: START 12:45:14; DONE 12:45:21 rc=0; 7 seconds. This is the accepted single-method reference session in Cloudy's re-issued ruling: N=420 60.55 ms, N=500 58.19 ms, N=978 101.61 ms.
- R33 attempt 1: START 12:49:12; DONE 12:49:23; analyzer rc=0, finalization rc=2, runner rc=1; 11 seconds. R33 attempt 2: START 12:51:32; DONE 12:51:42 rc=0, finalization rc=0; 10 seconds.
- R37 attempt 1: START 12:53:07; DONE 12:53:48 rc=1; 41 seconds. Cloudy accepted the attempt as VOID.
- R35B38 attempt 1: dry-only output-directory abort; no START and no GPU job. Attempt 2: START 13:05:36; DONE 13:05:50 rc=1; 14 seconds. Attempt 3: START 13:06:53; DONE 13:07:06 rc=0; 13 seconds. R35b's bank row remains attempt 2 at 54.14 ms; attempt 3's 51.52 ms is a separate repetition.
- R38c attempt 1: START 13:14:00; DONE 13:14:09 rc=1; 9 seconds. R38c attempt 2: START 13:14:35; DONE 13:14:55 rc=1; 20 seconds. Both are struck for the same N=420 no-cache/no-pin reason. Per-rep environment provenance is in `r38ca2/per-rep-env.json`.
- R38 attempt 3: START 13:06:53; DONE 13:07:06 rc=0; 13 seconds. Cloudy's re-issued ruling accepts it within the stated scope: one shape, one prompt, one wheel, n=1 per arm. Cold PATH_COLD hits=0 inserts=125; warm PATH_WARM hits=125 inserts=0; streams and logits match.
- R38d, R39c, and R40 are file-only. R38d records a source control; R39c records the banked timestamp/kernel join; R40 records ENGINE CHANGE REQUIRED and the prediction. No new GPU session was started for these items.

Cloudy's accepted comparison pair is ours r33a2 N=420 at 266.94 ms over reference r35aa6 N=420 at 60.55 ms: 4.41x and 22.7% of the reference rate, as computed and supplied by Cloudy. Every quoted figure above carries its attempt id and rc or an explicit missing-field mark.

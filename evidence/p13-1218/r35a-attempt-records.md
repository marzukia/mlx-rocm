# R35A per-attempt records

Source: tracked `r35aa1` through `r35aa5` session and terminal files. Missing fields are marked absent; no value is inferred.

- Attempt 1: START 12:42:51. ARM DONE N=420 rc=0 at 12:42:58; N=500 rc=0 at 12:42:59; N=978 rc=0 at 12:43:00. Session DONE and runner rc are absent. The attempt has prompt contamination; the later N=420 log timing is 9 tokens at 12.30 ms.
- Attempt 2: START 12:43:29 with closed stdin and single-turn. N=420 ARM DONE rc=134 at 12:43:36. GATE pass=False; ANALYZE-RC rc=0; DONE 12:43:36 rc=1. Terminal records N=500 and N=978 rc=99 with prompt timing missing.
- Attempt 3: START 12:43:53 with closed stdin and single-turn disabled. N=420 ARM DONE rc=134 at 12:44:00. GATE pass=False; ANALYZE-RC rc=0; DONE 12:44:00 rc=1. Terminal records N=500 and N=978 rc=99 with prompt timing missing.
- Attempt 4: START 12:44:19 with one empty stdin line. N=420 ARM DONE rc=134 at 12:44:26. GATE pass=False; ANALYZE-RC rc=0; DONE 12:44:26 rc=1. Terminal records N=500 and N=978 rc=99 with prompt timing missing.
- Attempt 5: START 12:44:41 with `/exit` stdin. N=420 ARM DONE rc=134 at 12:44:47. GATE pass=False; ANALYZE-RC rc=0; DONE 12:44:47 rc=1. Terminal records N=500 and N=978 rc=99 with prompt timing missing.

No percentages are printed. Attempt 6 is preserved separately and is not substituted for these records.

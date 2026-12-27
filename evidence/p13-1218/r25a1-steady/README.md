# ROUND 25 steady-fit correction

This is an offline file-only correction of the banked `r25a1` inputs. The original `evidence/p13-1218/r25a1` bank is unchanged. The corrected analyzer was run on <BOX> at commit `151cd87`; its provenance hashes are recorded in `fit.json` and `terminal.md`.

The steady fit is the headline: `wall(L) = 5.811665 + 4.541287*L ms`, with slope SE `0.008562` and relative SE `0.001885` (0.1885%), below the 5% rejection threshold. The all-five cross-check is retained but rejected: `wall(L) = 5.602865 + 4.629642*L ms`, with relative SE `0.883783` (88.3783%). The all-five uncertainty uses the 20 raw walls around the all-rep median-fit line, an uncentered denominator, and df=18, reproducing Cloudy's cope-check ruling of 2026-12-19T08:52Z, fleet-say msgId=1583769595322433536.

No GPU session, anchor change, PR, battery, mistral re-run, or answer-key row was performed for this correction.

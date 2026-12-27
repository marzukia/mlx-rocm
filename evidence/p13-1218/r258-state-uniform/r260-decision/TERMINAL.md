# R260 terminal evidence

- Run root /var/tmp/r260-runs-20261223; START 2026-12-23T17:29:11Z; DONE 2026-12-23T17:29:42Z; status COMPLETE; process count 2; executed order R260-B then R260-A; wall and active-card elapsed 30.750197265064344 seconds; matching process count 0 at inspection.
- Record tip 32c56d5d9355e76d67806b06fdc96e69d006eda3; stage /var/tmp/r260-lane-32c56d5; candidate head 17b7e4953e37187595d783d51704f4fb879998e1; wheel 2c9dfd4e5611b5defd39e3d745d4c95d; executed-md5 table 12/12 match=true.
- R260-B: rc=0, identity=MATCH, last-15 median 130.3678520489484 ms, last-5 median 130.3678520489484 ms, last-15 slope 0.026233081007376313 ms per repetition, slope SE 0.03279823339363857, last-15 versus last-5 difference 0 ms, settled=true.
- R260-A: rc=0, identity=MATCH, last-15 median 130.41324797086418 ms, last-5 median 130.7804628740996 ms, last-15 slope 0.05751518183387816 ms per repetition, slope SE 0.03070545827811599, last-15 versus last-5 difference 0.3672149032354355 ms, settled=true.
- Cold closure: R260-B rep=0 closure_residual_ms=2.6211508084088564; R260-A rep=0 closure_residual_ms=2.4389459285885096.
- Convergence: both_settled=true; last-15 median difference 0.04539592191576958 ms; read_a condition_met=true outcome=STATE_UNIFORM_LEVEL; read_b condition_met=false outcome=NOT_MET; read_c condition_met=false outcome=NOT_MET.
- Protocol answer: level_ms=130.3905500099063; distance_from_line_ms=3.1673969569062876; adoption=NOT_ADOPTED. REFERENCE_LICENCE_WITHHELD.
- Reconciliation: requested 2 processes and delivered 2; expected phase order R260-B, R260-A; invalid_arms=[], missing_arms=[], null_arms=[].
- Failure lines: opening diagnostic R255-QUOTA_REPORT rc=127 with quota and getquota not found. No current phase failure, traceback, md5 mismatch, death, or contamination line was found.
- The R260 measurement made no vLLM, anchor, decode, PR, or record-branch change. Controlled sync for RULING-4383 and this bank is requested through hall-monitor #1164; no direct record-branch push is made.

# R262 decision round terminal

Session 1: 8 processes completed with rc=0 and identity=MATCH in 83.277882 active-card seconds. Session 2: 7 processes completed with rc=0 and identity=MATCH in 73.093868 active-card seconds. Both sessions used cap_s=450 and 90-second launcher spacing.

Pooled n=25 result: mean 126.81111914105713 ms, SD 1.0672054138126283 ms, SEM 0.21344108276252566 ms, margin -0.41203391194287065 ms = -1.9304339474387842 SEM against 127.223153053 ms. Verdict: UNRESOLVED.

The launch and merged analyzers produced identical per-process values for all 105 compared fields. Session 1's launch pool was pending until session 2 arrived; the merged analyzer completed the pool. See ANALYZER-FORK.md and normalized/session1/TERMINAL.md and normalized/session2/TERMINAL.md for the full per-process records.

The pre-amendment cap-300 attempt is preserved separately in pre-amendment-cap300/PRE-AMENDMENT.md. Its measured arm is excluded from the n=25 pool and its machine time is counted as spent.

Record surfaces must be synced through the controlled hall-monitor path after this bank. No direct push is made while a checkout holds the record branch. REFERENCE_LICENCE_WITHHELD.

R262-RECONCILIATION payload_files=137 manifest_lines=137 match=true

# R262 decision round terminal

Session 1: 8 processes completed with rc=0 and identity=MATCH in 83.277882 active-card seconds. Session 2: 7 processes completed with rc=0 and identity=MATCH in 73.093868 active-card seconds. Both sessions used cap_s=450 and 90-second launcher spacing.

Pooled n=25 result: mean 126.81111914105713 ms, SD 1.0672054138126283 ms, SEM 0.21344108276252566 ms, margin -0.41203391194287065 ms = -1.9304339474387842 SEM against 127.223153053 ms. Verdict: UNRESOLVED.

## Session-level reads

- Session 1 (8 processes): plateau mean 127.1090014197398 ms; SD 0.4037490184476735 ms; SEM 0.1427468344208812 ms; stall count 0.
- Session 2 (7 processes): plateau mean 127.18042661435902 ms; SD 0.7279820821603278 ms; SEM 0.27515136404388824 ms; stall count 0.
- R262 combined 15 processes: mean 127.14233317722876 ms; SD 0.5567691352209986 ms; SEM 0.14375717255954884 ms; margin -0.08081987577124039 ms against the line.
- R259 (5 processes): plateau mean 125.77609124127775 ms; stall count 3.
- R261 (5 processes): plateau mean 126.85250493232161 ms; stall count 1.

## Session-shift quantities

- Merged analyzer fields: difference_of_session_means_ms=1.4043353730812669; extreme_cross_session_span_ms=4.661903600208461; verdict_application=NONE.
- Pairwise difference-of-session-means in ms: R259/R261=1.0764136910438538; R259/R262-S1=1.3329101784620434; R259/R262-S2=1.4043353730812669; R261/R262-S1=0.25649648741818964; R261/R262-S2=0.3279216820374131; R262-S1/R262-S2=0.07142519461922348.
- Pairwise extreme cross-session spans in ms: R259/R261=4.661903600208461; R259/R262-S1=4.661903600208461; R259/R262-S2=4.661903600208461; R261/R262-S1=1.6598430229350924; R261/R262-S2=2.006088965572417; R262-S1/R262-S2=1.8259468488395214.
- All-session extreme cross-session span: 4.661903600208461 ms. Cloudy retains verdict application.

The launch and merged analyzers produced identical per-process values for all 105 compared fields. Session 1's launch pool was pending until session 2 arrived; the merged analyzer completed the pool. See ANALYZER-FORK.md and normalized/session1/TERMINAL.md and normalized/session2/TERMINAL.md for the full per-process records.

The pre-amendment cap-300 attempt is preserved separately in pre-amendment-cap300/PRE-AMENDMENT.md. Its measured arm is excluded from the n=25 pool and its machine time is counted as spent.

Record surfaces must be synced through the controlled hall-monitor path after this bank. No direct push is made while a checkout holds the record branch. REFERENCE_LICENCE_WITHHELD.

R262-RECONCILIATION payload_files=137 manifest_lines=137 match=true

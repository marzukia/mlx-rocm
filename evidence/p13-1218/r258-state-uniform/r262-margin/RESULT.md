# R262 decision round result

Status: COMPLETE for both ordered sessions. The pooled 25-process read is UNRESOLVED.

Pooled mean=126.81111914105713 ms; SD=1.0672054138126283 ms; SEM=0.21344108276252566 ms; margin=-0.41203391194287065 ms; margin_sem=-1.9304339474387842; line_ms=127.223153053.

Session-level means and stall counts: R259 mean=125.77609124127775 ms, stalls=3; R261 mean=126.85250493232161 ms, stalls=1; R262 session 1 mean=127.1090014197398 ms, stalls=0; R262 session 2 mean=127.18042661435902 ms, stalls=0. R262 combined 15-process mean=127.14233317722876 ms, SD=0.5567691352209986 ms, SEM=0.14375717255954884 ms, margin=-0.08081987577124039 ms.

Session-shift quantities: difference_of_session_means_ms=1.4043353730812669; extreme_cross_session_span_ms=4.661903600208461; verdict_application=NONE. Pairwise mean gaps in ms: R259/R261=1.0764136910438538; R259/R262-S1=1.3329101784620434; R259/R262-S2=1.4043353730812669; R261/R262-S1=0.25649648741818964; R261/R262-S2=0.3279216820374131; R262-S1/R262-S2=0.07142519461922348. Pairwise extreme spans in ms: R259/R261=4.661903600208461; R259/R262-S1=4.661903600208461; R259/R262-S2=4.661903600208461; R261/R262-S1=1.6598430229350924; R261/R262-S2=2.006088965572417; R262-S1/R262-S2=1.8259468488395214.

Session 1 mean=127.1090014197398 ms; session 2 mean=127.18042661435902 ms. R259 mean=125.77609124127775 ms; R261 mean=126.85250493232161 ms. The merged analyzer's session-shift quantities are difference_of_session_means_ms=1.4043353730812669 and extreme_cross_session_span_ms=4.661903600208461; verdict_application=NONE.

Original raw analyses are preserved in session1/analysis.json and session2/analysis.json. Merged-analyzer terminals and recomputation records are in normalized/session1 and normalized/session2. Analyzer digests and the zero-difference comparison are in ANALYZER-COMPARISON.json and ANALYZER-FORK.md.

R262-RECONCILIATION payload_files=137 manifest_lines=137 match=true

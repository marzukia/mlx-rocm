# R110 primary and analyzer repair

STATUS: R110_GATE_FAIL remains unchanged. The repaired r110-analysis.json now populates arms for control and candidate, preserves per-arm unprofiled and profiled result summaries, and names every kernel in each class row.

BASIS: class_values, mechanism, and class_gate use the same clean nine-pass population. all_trace_mechanism is a separate 12-window provenance rollup and is not used for the class bar. Cold records and decode rows are excluded from the clean basis.

REPAIRED CLEAN CLASS ROWS: control matrix has 125 launches per pass and 69.243594 ms/pass; control unpack has 1 launch per pass and 0.032702 ms/pass. Candidate matrix has 125 launches per pass and 445.024516 ms/pass; candidate unpack has 1 launch per pass and 0.031943 ms/pass. Candidate combined is 445.056459 ms/pass versus control combined 69.276297 ms/pass, so the fixed 66.00 ms/pass bar remains NOT_MET.

ALL-TRACE PROVENANCE: control matrix has 1503 launches and candidate matrix has 1503 launches. Control unpack has 295 launches and candidate unpack has 42 launches. These counts remain in all_trace_mechanism and are not mixed into the clean class bar.

PRIMARIES: results and raw contain all four arm result JSONs, env files, and rc files. Logs, session stamps, both canonical kernel traces, and scrub-manifest.json are tracked beside the repaired analyzer. MANIFEST.md and FILE-COUNT.txt verify the bank.

R110-REPAIR-SESSION-DONE failed=0 card_minutes=0

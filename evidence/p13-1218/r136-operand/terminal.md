STATUS: R136_DIAGNOSTIC_COMPLETE; STAGED_V_MATCH=YES; ACCUMULATOR_MAPPING_BEYOND_FLOOR=YES; NO_PRODUCT_CORRECTION_STARTED.
PROVENANCE: instrument_tip=f34a367edfef5f1b8f8a3a831570c5f4662a7524; wheel_md5=d7e88bad436b8f602df346a668089f75; build_rc=0; run_rc=0; analysis_rc=0.
COMMANDS: R136_EXPECTED_HEAD=f34a367edfef5f1b8f8a3a831570c5f4662a7524 <HOME>/r136-build2.sh; <HOME>/r136-run2.sh. Raw outputs are in candidate-build.log and run/*.log; local paths are scrubbed to <HOME> in the bank.
CONTROL_GATE: flag=0 is byte-identical to R124 for heads_single and rows64; instrument_void=false. Fragment-to-tile unmatched_count=0 for both cases. Staged V mismatch_count=0 for both cases.
HEADS_SINGLE: V records=1280, mismatches=0. Tile records=40960, beyond_floor=20865, floor=0.0078125. First beyond-floor residual=0.008162975311279297 at global_row=112, k=0, col=0.
ROWS64: V records=9216, mismatches=0. Tile records=12288, beyond_floor=2356, floor=0.015625. First beyond-floor residual=0.018559515476226807 at global_row=49, k=0, col=2.
ATTEMPT_RECORD: attempt1 built in 181 s and passed the control gate, but its first analyzer failed with IndexError and its tile dump had a 16-column indexing defect. Attempt2 built in 27 s with complete tiles and passed all gates. attempt1/analysis.log and attempt1/harness-note.md preserve the failure.
PRIMARY_EVIDENCE: run/comparison.json, run/flag0.log, run/flag1.log, run/analysis/<case>.json, run/analysis/summary.json, session.env.
CLOUDY_NOTIFIED: fleet say with the control gate, staged-V result, and accumulator-mapping result.

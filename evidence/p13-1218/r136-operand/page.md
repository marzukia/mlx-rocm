# R136 staged-value and accumulator-mapping diagnostic

STATUS: diagnostic complete; staged V matches the exact reference in both cases, while the accumulator tile remains beyond the banked floor. Candidate read is FRAGMENT_OUTPUT_MAPPING.
INSTRUMENT: branch instrument/r136-operand at f34a367edfef5f1b8f8a3a831570c5f4662a7524. Wheel MD5 d7e88bad436b8f602df346a668089f75; attempt 2 build 27 s and run 10 s.
CONTROL: flag=0 output is byte-identical to uninstrumented R124 output for heads_single and rows64; instrument_void=false. Every fragment value matched its materialized tile; unmatched_count=0 for both cases.
HEADS_SINGLE: staged V records=1,280 with zero mismatches. Accumulator tile records=40,960; beyond_floor_count=20,865 at floor 0.0078125. First beyond-floor record is global row 112, k=0, col=0, residual 0.008162975311279297.
ROWS64: staged V records=9,216 with zero mismatches. Accumulator tile records=12,288; beyond_floor_count=2,356 at floor 0.015625. First beyond-floor record is global row 49, k=0, col=2, residual 0.018559515476226807.
FILES: run/comparison.json records the control gate. run/flag1.log retains every V, ACC, and TILE line with iteration indices. run/analysis/<case>.json and summary.json record the CPU comparison. attempt1 preserves the initial analyzer failure and harness note. session.env carries START and DONE records.

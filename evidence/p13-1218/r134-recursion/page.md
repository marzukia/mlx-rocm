# R134 recursion-state diagnostic

STATUS: diagnostic complete; first beyond-floor divergence is partial O at iteration 0. No correction or rewrite build was started.
INSTRUMENT: branch instrument/r134-recursion at c009083a9ced3c988d4b251e9aee1c2f921dceb0. Wheel MD5 c3c8167efe165f97ae84b8f4220a4c69; build 181 s; run 2 s.
CONTROL: the flag=0 arm is byte-identical to uninstrumented shipped output for heads_single and rows64. instrument_void=false. The dump arm produced 6,656 records with iteration indices.
HEADS_SINGLE: partial O value first exceeds the floor at k=0 with residual 0.009885549545288086 versus floor 0.0078125. Running max, sum, and scale have zero beyond-floor records; value has 2,431.
ROWS64: partial O value first exceeds the floor at k=0 with residual 0.018559515476226807 versus floor 0.015625. Running max, sum, and scale have zero beyond-floor records; value has 263.
FILES: run/comparison.json and run/flag*.log record the arms and control gate. analysis-attempt2/<case>.json and summary.json record the CPU comparison. analysis-attempt1 and logs preserve the analyzer serialization failure. session.env files carry START and DONE records.

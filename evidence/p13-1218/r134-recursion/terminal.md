STATUS: R134_DIAGNOSTIC_COMPLETE; FIRST_DIVERGENCE=PARTIAL_O_VALUE_AT_K0; NO_CORRECTION_STARTED.
INSTRUMENT_TIP=c009083a9ced3c988d4b251e9aee1c2f921dceb0; WHEEL_MD5=c3c8167efe165f97ae84b8f4220a4c69; BUILD_ELAPSED_S=181; RUN_ELAPSED_S=2.
CONTROL_GATE: flag=0 output is byte-identical to uninstrumented shipped output for heads_single and rows64; instrument_void=false. Dump arm records=6656.
HEADS_SINGLE: first value divergence at k=0, y=2, wave=0, row=1, d=0, col=0; residual=0.009885549545288086; floor=0.0078125. Beyond-floor counts: max=0, sum=0, scale=0, value=2431.
ROWS64: first value divergence at k=0, y=1, wave=1, row=17, d=0, col=2; residual=0.018559515476226807; floor=0.015625. Beyond-floor counts: max=0, sum=0, scale=0, value=263.
READ: running max, running sum, and rescale remain within the banked floor; the first beyond-floor quantity is the partial O accumulator. This is a diagnostic result, not a correction or a wall verdict.
ATTEMPT_RECORD: analyzer attempt1 failed JSON serialization of float32 residuals; analysis-attempt1/session.env and logs preserve it. Attempt2 completed with gpu_used=false and session.env DONE.
PRIMARY_EVIDENCE: run/comparison.json, run/flag0.log, run/flag1.log, analysis-attempt2/<case>.json, analysis-attempt2/summary.json, session.env.
CLOUDY_NOTIFIED: fleet say with the control gate and first-divergence result.

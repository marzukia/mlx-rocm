# Operator decision card — R45 diagnostics

- Status: SUPERSEDED BY CLOUDY R45 RULING 22:43Z; Cloudy delivers the decision.
- Decision requested: choose the next structural lane; no engine change has been made.
- The graded 978 face is predicted to ride BF16 pipe, not true-quantized arithmetic. A true-quantized witness at 978 is still absent.
- At 419, old fused WMMA has CPU-f64 mean_abs 0.05660729498283299; corrected pipe has 0.06546096856297538, a 15.6405% higher error. Dequant-disabled QMV has 0.039672200351152105 and is the most accurate 419 path measured.
- At 978, pipe has CPU-f64 mean_abs 0.10216368153559285; QMV has 0.06014170605702292. Cloudy's comparison labels 978 pipe 80% worse than 419 WMMA and 978 QMV more accurate than the graded face at its own length.
- The QMV screen is SCREEN_ONLY_NEVER_GRADED: 10 reps, rc=0, median 1878.2355315 ms per 8 tokens, min 1859.371249 ms, max 1883.371443 ms. QMV is accurate but slow in this screen; no structural speed win is claimed.
- Choices: (a) investigate QMV as an accuracy-first structural lane, (b) name a BF16-pipe precision buy explicitly under C13, or (c) hold pending a true-WMMA route experiment. Operator approval is required for landing an engine route change and for the merge gate.

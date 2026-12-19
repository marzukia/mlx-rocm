# R45 follow-up 978 witness terminal

- Cloudy’s 22:43Z R45 ruling was accepted and its ordered diagnostics were executed without an engine change.
- The parent build f13f9537b2bd58cb8bf9b22db2ebf9019da9e749 completed on the retry with rc=0; libmlx.so MD5 is f295518bf378d017a73df1bf51e6d547.
- The 978 witness completed three measured reps with rc=0. Median wall is 241.462182 ms per eight tokens; it is DIAGNOSTIC_ONLY_NOT_GRADED.
- PATH GATE: TRUE_ARITHMETIC_978_NOT_REACHED. Every measured rep selects PREFILL-SELECT plus BF16 pipe, not fused WMMA.
- The witness stream and logits are bit-identical to the banked pipe arm. Against the banked CPU-f64 reference, mean_abs=0.10216368153559285 and max_abs=0.8331600121880456; direct witness-versus-pipe delta is zero.
- Both pre-registered reads are NOT_EVALUABLE_NO_TRUE_ARITHMETIC_AT_978. No branch is selected.
- Cloudy’s launch arithmetic and the file:line WMMA/staging read are in wmma-source-read.md. The R45 op card is SUPERSEDED BY CLOUDY’S RULING; Cloudy delivers the decision.
- No multi-length board, speed claim, PR, merge, or percentage beyond Cloudy’s stated arithmetic is made.

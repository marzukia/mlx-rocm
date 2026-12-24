# R422 identity-skip candidate

- Verdict: `GATE_FAIL` as executed. No retry or post-hoc exclusion is used in the primary statistics.
- Source and build: `13c05219d95845b0e63198d6a872dfa76ccd0a63`; build completed in 177 s with rc 0 and config, symbol, and import gates PASS. Wheel MD5 is `fbe106973d1d6bae75e9039c95fc4724`.
- Session: start `2026-12-24T20:11:33Z`, timed session `20:11:48Z`, done `20:12:47Z`. Four pairs with 20 steady repetitions per arm completed; all eight timed arms exited 0.
- Primary paired mean saving: `-4.0868888376280665 ms`; pair SEM `5.6496458690303895 ms`; untouched OFF between-process SEM `0.4673724279328608 ms`. The ordered 2.0 ms mean bar is not met.
- Pair mean savings in pair order: `2.6696519926190376`, `-20.886353484820575`, `-0.6014877231791615`, `2.4706338648684323 ms`. Sign agreement is 2/4 on the mean basis, below the required 3/4. The median-basis count is 3/4 and is reported only as context.
- Outlier retained in the primary statistics: `run3-on` rep 18, steady index 17, wall `564.2719520255923 ms`, paired difference `-450.5434150341898 ms`. Sensitivity without that repetition gives pair 2 `+1.7271760704093857 ms` and overall `+1.5664935511794236 ms`, still below 2.0 ms; it is not a gate exclusion.
- Output, layout, and flag gates: 15 regenerated comparisons PASS. The incomplete session capture is preserved as `OUTPUT-GATE-SESSION.txt`. Maximum `dynamic_smem` is 19,712 B, below 32,768 B. Each gate arm has 94 correctly valued flag lines and each timed arm has 714.
- The dequant counter block is not a cited input. See `ASSUMPTIONS.md` for the cost-uniformity and `o_tmp = KV_sh` barrier-dependency checks.

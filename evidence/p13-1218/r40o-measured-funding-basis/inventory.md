# R40o measured funding basis — COPE-4238 median correction

STATUS: CORRECTED_MEDIAN_BASIS; COPE_4238_BROKEN; R40O_AND_R40P_FUNDING_ANSWERS_VOID; CLOUDY_CORRECTED_DECISION=STACK_NOT_NEW_DESIGN; OPERATOR_DECISION=PENDING; ANCHOR=UNCHANGED; VLLM=UNTOUCHED.

## Basis and sources

The R153 control-prefill table in `evidence/p13-1218/r153-attention/r153-analysis.json` prints mean and median side by side. The prior R40o table mixed our mean with reference medians and is VOID. This record prints both statistics and keeps the reference-attention vehicle conflict open. The frozen reference face and anchor are unchanged.
- Our mean/median profiled-GPU-ms/pass: matrix mean=66.14220333333331, median=66.39897399999997; attention mean=55.309909000000005, median=34.041868; copies_staging mean=6.376390000000003, median=6.319390000000004; other mean=5.724740333333334, median=5.683222; weight_unpack_dequant mean=0.03308033333333333, median=0.03328.
- Reference medians in profiled-GPU-ms/pass: matrix=62.09478400000002, attention=9.444851000000002, other=15.0526345; sum=86.592269500000022.
- Attention spread: (55.309909000000005 - 34.041868) / 34.041868 * 100 = 62.476127925764835 percent, displayed as 62.5 percent.
- Our mean class sum=133.586323; our median class sum=112.476734; reference class sum=86.592270; matched excess=25.884464 ms.

## Per-class result on the median basis

- Matrix: mean=66.14220333333331, median=66.39897399999997, reference median=62.09478400000002, median excess=+4.304190 ms. Basis=UNRESOLVED_BETWEEN_VEHICLES; disclosed range=+0.2 to +6.9 percent.
- Attention: mean=55.309909000000005, median=34.041868, reference median=9.444851000000002, median excess=+24.597017 ms. The reference vehicle remains unresolved.
- Copies staging: mean=6.376390000000003, median=6.319390000000004; no reference excess is fabricated.
- Other: mean=5.724740333333334, median=5.683222, reference median=15.0526345, median delta=-9.3694125 ms.
- Weight unpack dequant: mean=0.03308033333333333, median=0.03328; no reference excess is fabricated.

## Corrected funding arithmetic

- Required division: 101.779 / 0.80 = 127.22375 ms. Against the graded 152.8635 ms wall, Cloudy's ordered need display is 25.63977 ms; the source-precision subtraction is 25.63975 ms, and the ordered display is retained with that rounding disclosed.
- Attention parity: 34.041868 - 9.444851 = 24.597017 ms; landing=128.266483 ms; 101.779 / 128.266483 * 100 = 79.34964584629641 percent, displayed as 79.35 percent.
- Attention plus matrix parity: excess=24.597017 + 4.304190 = 28.901207 ms; landing=123.962293 ms; 101.779 / 123.962293 * 100 = 82.10480585414788 percent, displayed as 82.10 percent. This clears the bar on Cloudy's median basis.
- One measured route: saving=14.528370 ms; landing=138.33513 ms; 101.779 / 138.33513 * 100 = 73.57422514440114 percent, displayed as 73.57 percent.
- Corrected decision: STACK, not new design. The operator's ship/fund/re-point decision remains pending.

## Open items and matrix vehicles

- Reference-attention vehicle conflict remains OPEN: current prefill=3.5688 ms/pass versus superseded prefill-plus-decode mixture=9.4449 ms/pass. Until one vehicle is chosen, quote attention excess as the range 24.6 to 30.5 ms. The median-basis arithmetic above is conditional on the R146 reference vehicle and does not resolve this conflict.
- Matrix is UNRESOLVED_BETWEEN_VEHICLES, not AT PARITY. Endpoint calculations: R87 66.01 against current mean 66.14220333333331 gives +0.2003 percent; R146 62.09478400000002 against current median 66.39897399999997 gives +6.9315 percent. The disclosed range is +0.2 to +6.9 percent; no single parity claim is made.
- R40r is banked separately at `evidence/p13-1218/r40r-paired-2x2/`; its primary gain is 7.511114003136754 ms, below the 12 ms threshold, with all output gates passing.

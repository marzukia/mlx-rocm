# R40o measured funding basis

STATUS: NO_CARD_FILE_ONLY; R40O_MEASURED_TABLE; R40L_PROJECTION_DERIVED_SUPERSEDED; OPERATOR_DECISION=SHIP_VERSUS_FUND; NO_BUILD_GPU_RUN_PR_MERGE; VLLM=UNTOUCHED; ANCHOR=UNCHANGED.

## Ordered basis and sources

Cloudy's R40o ruling retires the typed candidate constants 33.24 and 19.45 as funding inputs. This table uses measured class tables only. Our side is the R153 control-prefill class table in `evidence/p13-1218/r153-attention/r153-analysis.json`; the reference side is the R146 median table in `evidence/p13-1218/r146-reference/analysis.json`. The frozen reference face remains the banked anchor. Cloudy's 101.779 ms is the rounded display face for this ordered arithmetic, not an anchor change.
- Arm trace: `evidence/p13-1218/r153-attention/r153-analysis.json` -> `clean_trace.control-prefill.classes[0].gpu_ms_per_pass` and `clean_trace.control-prefill.exact[0].gpu_ms_per_pass`; label=`PINNED_CONTROL_ARM_NOT_FUSED_UNPACK_CANDIDATE`; class=`attention`; value=`55.309909000000005 profiled-GPU-ms/pass`.

## Measured class reconciliation

- Our R153 control-prefill classes in profiled-GPU-ms/pass are matrix=66.14220333333331, attention=55.309909000000005, copies_staging=6.376390000000003, other=5.724740333333334, and weight_unpack=0.03308033333333333. The source-precision sum is 133.58632299999998533; Cloudy's rounded-input display is 133.586322.
- The R146 reference medians in profiled-GPU-ms/pass are matrix=62.09478400000002, attention=9.444851000000002, and other=15.0526345. Their sum is 86.592269500000022.
- Total measured excess is 46.99405349999996333 profiled-GPU-ms/pass, displayed as 46.9941. The wall difference is 152.8635 - 101.779 = 51.0845 ms.
- Our class sum is 87.38928717450535 percent of our 152.8635 ms wall, displayed as 87.4 percent. The reference class sum is 85.07871908743456 percent of the 101.779 ms frozen reference face, displayed as 85.1 percent. These are the like-for-like aggregate percentages ordered by Cloudy.
- The matched class excesses are matrix +4.04741933333329, attention +45.865058000000003, and other -9.327894166666666 profiled-GPU-ms/pass. Our-only copies_staging and weight_unpack are disclosed separately and are not assigned fabricated reference excesses.

## Per-class result

- Matrix: 66.14220333333331 / 62.09478400000002 = 106.51813094854036 percent, displayed as 106.5 percent; excess +4.04741933333329 ms, displayed as +4.047 ms.
- Attention: 55.309909000000005 / 9.444851000000002 = 585.6091218379199 percent, displayed as 585.6 percent; excess +45.865058000000003 ms, displayed as +45.865 ms. This is 97.59757795738995 percent of the total measured deficit, displayed as 97.6 percent.
- Other: 5.724740333333334 / 15.0526345 = 38.03148434470613 percent, displayed as 38.0 percent; we are BETTER by 9.327894166666666 ms, displayed as 9.328 ms.

## Wall-basis outcomes

Both outcomes are labelled with Cloudy's measured instrument inflation of plus 5.5 percent. Percent means frozen reference face divided by landing wall times 100; it is not a relative pre/post delta. The inflation is an annotation, not a second measurement or an anchor change.

- Best measured attention route: saving=19.071 ms; landing=152.8635 - 19.071 = 133.7925 ms; 101.779 / 133.7925 * 100 = 76.07227609918344 percent, displayed as 76.07 percent; FAIL against the 80 percent floor.
- Attention driven all the way to the reference level: saving=45.865058000000003 ms; landing=106.998441999999997 ms, about 107 ms; 101.779 / 106.998441999999997 * 100 = 95.12194579431353 percent, roughly 95 percent. This is the full-reference hypothetical, not a measured route; no measured route has reached it.

## Numeric ask

To clear the floor the lever must deliver 24.595 to 25.836 ms. The best measured ceiling in the only class with that much headroom is 19.071 ms. The fund branch is an instruction to beat our own best measured route by 29 percent at the low end, not to polish it; the exact low-end requirement is 28.96544491636516 percent and the high-end requirement is 35.47270725184836 percent.

OPERATOR_DECISION=SHIP_VERSUS_FUND. No build, card, GPU run, PR, or merge is authorized by this record.

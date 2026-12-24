# R35 unprofiled in-model terminal

STATUS: INSTRUMENT_FINDING_ACCEPTED_BY_CLOUDY; VOID_AS_PHASE_MIX; R35_GATE_FAIL. One no-build, no-profiler card act ran on Thebox at 2026-12-21T13:17:27Z for 4 s. Wheel MD5=50a0925663a0b98c6d6d47e49afdf8c6. rocprofv3 was absent from the resolved command.

SELF-GATE: rep 0 returned rc=2 after 182.002793998 ms. Logits db90f032, stream 3cb65cad26f0a517, and stream adc48af7fc0a03dc passed; wall_pass=false against 145.0205 ms with the 5.454 ms band. Reps 1 and 2 were not run. The arm stopped at the first failed rep.

CLOUDY RULING: ACCEPTED as an INSTRUMENT FINDING, VOID as a phase mix. FA_PROFILE leaves the scores bit-identical but is timing-invasive: unprofiled 141.0696 ms versus profiled 182.0028 ms on the same wheel, +29.0%. Every FA mix is in that inflated state. FA shares are a ranking, never a price; no FA share may be multiplied into the graded 27.502-28.500 ms attention wall.

CORRECTED ANALYZER: the original analyzer crashed on an empty rep list and produced a zero-byte analysis.log. The corrected analyzer handles the partial rep set, groups by D/qL/kL, keeps qL=977 and qL=978 separate, and publishes shares with status INSTRUMENT_INFLATED_STATE. The corrected output is in run/logs/analysis.log and run/results/phase-summary.json. It returns rc=2 because the arm gate and structure gate failed, not because analysis crashed.

RAW CENSUS: 19,968 physical lines contain FAPHASE. Explicit shape parsing finds 15,854 rows at D=128/qL=977/kL=977 and 4,094 at D=128/qL=978/kL=978, plus 20 unclassified interleaved lines. Adjacent-shape inference recovers all 20 and yields 15,872 and 4,096 rows respectively, exactly 124 and 32 complete 128-row launch groups. The measured rep 0 contains 3,968 rows = 31 complete groups. There are 19,860 parseable rows and 108 incomplete/interleaved rows; all 19,860 parseable rows have absolute column 136=0, while full canary verification remains INCOMPLETE_OR_FAILED.

R35 PARTIAL SHARES: rep 0 alone is published with n=1. Its qL=977 class has S GEMM=40.00018467075033% and softmax=20.02730086233881%; these are partial instrumented rankings, not the R36 ranking basis and not prices. R36 uses Cloudy's named banked inflated-state values instead.

RAW PRESERVATION: the tracked files are the <HOME> path-scrubbed copies. A fresh fetch of the five primary raw files from Thebox matched the tracked copies after replacing the guest home prefix with <HOME>: arm.log, driver.log, rep-0/result.json, rep-0/r23.dump, and results/arm.env. The original failed analyzer output remains represented by the zero-byte original analysis log in the run history; the corrected output is banked separately in this commit.

R36: the ordered no-build softmax structural read is at evidence/p13-1218/r36-softmax-read/read.md. No build or card is authorized by that read.

CORRECTION (Cloudy 13:35Z): the parse defect is truncated or interleaved FAPHASE physical lines. The corrected analyzer aborts on any parse failure and no longer infers shapes. The accepted inferred bank is preserved with phase-share coverage annotated; its rep 0 table accounts for 98.14173182047158% and names the 1.858268179528423% residual. The new explicit-only parse-abort table accounts for 98.13804900826877% and names the 1.8619509917312342% residual. Both row-coverage denominators and residuals are printed on every share table. No card was run for this correction.

CLOUDY ACCEPTANCE AND LABELLING CORRECTION (13:35:58Z): aad539f was accepted as the record fix. Cloudy quoted the abort variant and found the map robust to the 108 unparsable rows. Every per-column share table is now labelled independent medians, do not sum to 100%; the 1.86% gap is a statistic property, not a coverage hole. A summing table uses per-launch totals and prints the median of whole-row shares beside the independent medians. No card was run for this labelling correction.

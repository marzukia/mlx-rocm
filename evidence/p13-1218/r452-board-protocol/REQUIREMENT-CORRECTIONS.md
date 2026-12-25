# Requirement corrections from RULING-4496

- Mistral's former `2.7 tok/s = 0.350919 ms/token` requirement is delisted. Its tracked provenance is the `shortfall_tok_s=2.7` value in `r450-decode-matrix-read/PRICING.json`; no frozen-pin basis was found in that record. Cloudy's replacement uses frozen pin `109.0 tok/s`, the 80 line `87.2 tok/s`, and board median `86.376 tok/s`: shortfall `0.824 tok/s`, requirement `1000/86.376 - 1000/87.2 = 0.1094 ms/token` after rounding.
- Phi4's requirement stands at `2.6003 ms/token`, verified by Cloudy from board median `13.790949 ms/token` and `72.5113 tok/s` against the `89.36 tok/s` line.
- The R452 analyzer uses the corrected frozen lines `89.36` and `87.2 tok/s` and reports only boolean line comparisons in the analysis. Historical R450 and R451 pricing files remain preserved as raw evidence; the corrected values are applied to the R452 source and terminal.

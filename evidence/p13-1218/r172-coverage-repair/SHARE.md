# R172 family-share table

STATUS=SHAPE_ONLY; BUDGET=NOT_PUBLISHED; LABEL=CANDIDATE_DENOMINATOR_NOT_YET_GRADED
R35_LABEL=independent medians, do not sum to 100 percent
REP1_COVERAGE=0.8297140709067459 OUTSIDE_BAND=0.85-1.0; POOLED_COVERAGE=0.8696580983453631; MEDIAN_PER_REP_COVERAGE=0.8753081730230077

The six rows are independent medians from harness rep windows. They are not a coverage total and do not sum to 100 percent. The summing column is supplied separately for audit; it is not a gate denominator.

| family | median kernel ms per steady rep | median launches per steady rep | sum of kernel medians ms | share of session unprofiled wall |
|---|---:|---:|---:|---:|
| tensile_gemm | 69.03296200000001 | 125 | 68.488843 | 0.4538280891364585 |
| attention | 34.87198599999996 | 97 | 34.865102 | 0.22925116223136002 |
| mlx_quantised_path | 13.089162000000007 | 259 | 13.097129 | 0.08604917428948722 |
| dense_matvec | 7.6992899999999995 | 2 | 7.6992899999999995 | 0.05061573438508176 |
| staging | 7.6494909999999905 | 736 | 7.624563 | 0.05028835186583088 |
| other | 7.38736900000001 | 675 | 7.384731 | 0.048565141345317246 |

SUM_OF_FAMILY_INDEPENDENT_MEDIANS_MS=139.73026; SUM_OF_KERNEL_MEDIANS_MS=139.159658; neither is a coverage total.

Raw analyzer output is preserved in analyzer-analysis.json and analyzer-terminal.md. The raw trace MD5 is unchanged. No card, build, PR, merge, anchor change or vLLM change is made.

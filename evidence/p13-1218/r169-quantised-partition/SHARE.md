# R169 corrected class-share table

STATUS: BANKED_FOR_CLOUDY_REVIEW; LABEL=CANDIDATE_DENOMINATOR_NOT_YET_GRADED; ABSOLUTES=INSTRUMENT_SESSION
SESSION_UNPROFILED_WALL_MS=152.1125810686499; GRADED_PR_WALL_MS=136.46441895980388; DIFFERENCE_MS=15.648162108846009

The dense_tensile row is the accepted R168 matrix_dense rollup relabelled. The mlx_quantised row contains only affine_dequantize_packed_kernel. Staging is reduced by that kernel so each value has one class. Shares use the session's own unprofiled wall; the per-rep column uses each rep's own wall.

| class | median kernel ms per pass | median launches per pass | share of session unprofiled wall | median share of own unprofiled wall |
|---|---:|---:|---:|---:|
| dense_tensile | 90.14502500000012 | 383 | 0.5926204418247087 | 0.5930069450290255 |
| mlx_quantised | 0.036719999999999996 | 3 | 0.00024140015074379615 | 0.0002395930102735818 |
| attention | 34.871985999999964 | 97 | 0.22925116223136005 | 0.22730327660004385 |
| dequant_staging | 7.649490999999997 | 736 | 0.05028835186583092 | 0.050022475633854376 |
| other | 7.3873690000000085 | 675 | 0.04856514134531723 | 0.048545248115468106 |
| total_kernel | 139.7805360000001 | 1894 | 0.9189281716080787 | 0.924102435468497 |

Full CSV census, separate from the per-rep denominator:

| kernel family | rows | GPU ms | share of full-session GPU ms | percent |
|---|---:|---:|---:|---:|
| Cijk_ | 1503 | 830.6791309999995 | 0.45005119093847773 | 45.00511909384777 |
| affine_dequantize_packed_kernel | 295 | 86.25772400000001 | 0.04673331731243714 | 4.673331731243715 |

Wall difference banked: session unprofiled=152.1125810686499 ms versus graded PR=136.46441895980388 ms; difference=15.648162108846009 ms. Cross-session absolutes are not graded-wall measurements.

Cloudy card-total correction: 6 min 18 s (378 s). Raw CSV and R168 digests are unchanged.

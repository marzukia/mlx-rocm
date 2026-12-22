# R169 provenance

Source: Cloudy's R168 partial ruling b1f104d1fadd51608856349fc51b66bedcc97827 and its R169 file-only order.

Raw CSV: /tmp/r116-record-consolidation/evidence/p13-1218/r168-pr-partition/traces/profiled/node-a/2558677_kernel_trace.csv. Raw CSV MD5=f270384c62b11371198b58098833d195; R168 MD5SUMS MD5=67121d525c3b450ce1cf56951c707388. Both are unchanged after analysis.

Session unprofiled wall=152.1125810686499 ms; profiled wall=159.42679601721466 ms; graded PR wall=136.46441895980388 ms from evidence/p13-1218/r166-host-allocation/analysis.json. Difference=15.648162108846009 ms. This is cross-session face variation, not a new graded measurement.

The full CSV census contains 26847 kernel rows and 1845.7436570000186 GPU ms. Cijk_ has 1503 rows and 830.6791309999995 GPU ms; affine_dequantize_packed_kernel has 295 rows and 86.25772400000001 GPU ms.

Cloudy card-total correction: 42 + 86 + 13 + 222 + 15 = 378 s = 6 min 18 s. No card was spent for R169.

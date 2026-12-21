# R141 digest and correction ledger

| Item | Value | Evidence basis |
|---|---|---|
| R138 d128 flag1 output | `469e1fa580a63a6d3aa3a4bb1868cf7674fdc37e34cf4eb42e94c7332a5bac4a` | `evidence/p13-1218/r138-rescale/sweep/flag1/d128.json`; moved from the frozen R124/R129/R131/R135 value `f31690f8503566e75fc32c56f3041a8931ae77f9f1b875a54afc12cd8a8fcac8` and did not reach flag0 `8879d868c7388de5ef7332664098a2550b4b07eb36adcd799793096dd9111068`. |
| R139 row split | rows `0-31`: zero differing entries in every case; d128: `444839` of `3004416` entries differ, `227` above `1e-3`, worst `0.001953125` | `evidence/p13-1218/r139-reread/row-profile/d128.json` and `summary.json`. |
| R139 paired wall S1 | control `151.38870803639293 ms`; candidate `153.8537358865142 ms`; delta `-2.4650278501212597 ms` | `evidence/p13-1218/r139-reread/walls/analysis/s1.json`. |
| R139 paired wall S2 | control `145.6500617787242 ms`; candidate `154.9623250029981 ms`; delta `-9.31226322427392 ms` | `evidence/p13-1218/r139-reread/walls/analysis/s2.json`. |
| Screening threshold | `>= 6 ms` in both paired sessions is a Cloudy lane screening threshold, not an operator gate | Operator gates remain 80% prefill for this PR and 100% parity on both legs. |
| Graded figure correction | phi4-mini wall is published as a range, not a six-decimal point estimate | `151.137750 ms` is the shipping-wheel reference; the lineage accepted flag-off median is `155.2205 ms` with `5.454 ms` scatter; same-wheel controls are `151.3887 ms` and `145.6501 ms`. Published range: `145.6501-155.2205 ms`, with those bases named. |
| Unbanked pool provenance | attention `34.350711 ms`, matrix about `68 ms`, reference `9.40 ms` and `60.68 ms` are profiler kernel-ms values, not banked wall partitions | The audit reports coverage of only `67.29%` of the wall and an unpartitioned `49.44 ms` (`32.71%` of `151.137750 ms`); the R141 run attributes named classes instead of treating those pools as wall time. |

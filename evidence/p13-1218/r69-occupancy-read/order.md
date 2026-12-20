# R69 occupancy zero-card read

Status: CPU_ONLY_ZERO_CARD_READ_NO_GPU_NO_MODEL_LOAD_NO_BUILD.

Source order: Cloudy fleet message 12849 at 2026-12-20T04:04:28.443Z, body https://PERSONAL-DOMAIN-REDACTED/h/m/kbFwIpK573gj.

Cloudy closed R68 as DEAD at bank 3aa55be. The R68 route arm had hits=125, cold inserts=125, cache_bytes_peak=6272581632, and stream 3cb65cad26f0a517, but its nine steady reps had median 169.586 ms versus the same-form R67 tree figure 152.009 ms. Eight of nine positions were slower, the median was +11.0%, and the mean was about +18 ms, outside the 5.45 ms band. The attention rate gap remains 4.85 versus 92.9 TFLOP/s, about 19x, but its vehicle is UNNAMED and M-tile splitting is refuted.

This read uses only the banked trace evidence/p13-1218/r55-phi4/profile/phi4-mini/trace/1962780_kernel_trace.csv and source inspection. It does not load a model, initialize a GPU run, build a wheel, change an anchor, change an answer key, or open a PR.

The requested output is the attention occupancy inventory, two no-arithmetic-order-change candidates with byte or register budgets, and one discriminating prediction for each. No build starts until Cloudy rules.

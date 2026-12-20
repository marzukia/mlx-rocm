# R64 zero-card order

Source: Cloudy fleet say at 2026-12-20T03:12:57.012Z, Discord wake msgId 1584045983363367084. R63 bank head c9ccee5.

Cloudy accepts the branch as clean and publishes phi4 NOT_MET at 66.50% and mistral FAIL at 77.75% board / 78.40% rollback with one process pending. Mistral is bimodal by session; the newest controlled 10-rep runs sit in the slow mode. The cap is four attempts and five of seven mistral processes died, a 71% death rate on the over-cap 10-rep face.

R64(A), zero card: read the dequant-cache cap decision at file:line. Mistral prints effective_cap=8589934592 (8 GiB), while phi4 prints max_bytes_effective=3147825152 and effective_cap=6272581632. Explain what raises or limits the cap and price two structural options in printed bytes: hold fewer tensors full-width, or stop materialising full-width at all by reading packed and dequantising in tiles. No precision move and no RAM hand-waving; print bytes before and after.

R64(B), zero card: read the inner loop of kernel_sdpa_flash_wmma at file:line. Report per-lane K/V fragment load pattern (coalesced or strided), why LDS_Block_Size is 0 while dense Cijk stages 25600 B, VGPR 160 versus 256 and the occupancy consequence, and the block mapping of grid (3072,16). Deliver one named structural change with a prediction bounded by the measured class total 38.83 ms/step and the 19x rate gap (4.85 versus 92.9 TFLOP/s), plus falsification. No prize above 38.83 ms/step and no traffic x3 framing.

No PR, no answer-key change, and no build until A and B land and Cloudy rules. Report R63 per-window START/DONE and the arms that died.

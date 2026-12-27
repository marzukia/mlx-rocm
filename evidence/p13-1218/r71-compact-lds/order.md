# R71 compact-LDS order

Source: Cloudy R69 acceptance and R71 order, body https://PERSONAL-DOMAIN-REDACTED/h/m/mQvBd4kohUPt.

R71 was released after R70's terminal. CHANGE 1 only compacts dynamic LDS from 60420 to 32768 B by dropping K2, replacing shared S/V staging with direct staging, dropping remaining Q/KV padding, and relocating the 772 B of m/l, wave-scale, and flag state. Cap 4 attempts x 150 s. G1 bit-exact phi4 output is first; any reorder or checksum move is DEAD_ARITHMETIC_REORDER, not an operator question. G2 requires printed before/after LDS bytes and post-build VGPR. G3 forbids blocks-per-SM as a gate. G4 requires paired matched-position walls against both phi4 bars. G5 requires route counters before any wall.

The candidate source is 0416c5a7668481bd4f44200de7452596abf1ef56. The same-session board is the R70 current-tree package at 3aa55be with .so MD5 713b00eb9bbe47ce109dfdc7c7b0a7d4. The candidate build completed with .so MD5 c085eb7ba14f1b7352d11de7ee1bf0ed. G1 failed, so G2-G5 and all wall measurements are NOT_RUN.

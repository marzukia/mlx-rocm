# R68 BM=32 attention terminal

Verdict: R68_G2_FAIL_OPERATOR_QUESTION. G0 and G1 pass. G2 fails on both the token stream and the logits checksum. G3, G4, and G5 are NOT_RUN_AFTER_G2_FAILURE. No wall is scored.

G0 passes at source 7e44aa2aaff8de37bdb719df970d0c74ee9a9bd0 with .so md5 cc416e73da8901f89c5cf23ae3395d8f. Build START/DONE was 03:54:43/03:55:21 UTC and the smoke test returned R68-SMOKE 12. One attempt was used within the four-attempt cap.

G1 passes with MLX_ROCM_WMMA_BLOCK_M=32 and the printed [wmma-config] block_m=32 line. The candidate completed all 10 reps with valid route counters: cold inserts=125, steady hits=125, evictions=0, and cache_bytes_peak=6272581632. The per-rep stream digest matched 3cb65cad26f0a517. This is a route pass, not a wall or output pass.

G2 fails as an operator question. Candidate output tokens are [976, 2201, 5181, 14518, 316, 413, 261, 7526], stream sha ef2c736bce554072, and logits sha256 3d198579ac37a90b906d403c298543ce7645d00dae165df1f60293a89f053575. The same-session board output tokens are [976, 88835, 540, 52186, 382, 261, 9800, 3675], stream sha adc48af7fc0a03dc, and logits sha256 db90f0326f0b0c001bde9c943805ac8646ecc875015cd7b23486d16c145c2fc4. Token stream match is false and logits checksum match is false. The run stops here as ordered; no accumulation-order explanation or wall claim is substituted for the failed output gate.

G3 is not run because G2 failed. G4 is not run and wall_scored is false. G5 is not run; no other face was run and no pre-work baseline is claimed as a new measurement. The candidate config is MLX_ROCM_WMMA_BLOCK_M=32 and the board config is 64. No precision move, dtype change, answer-key change, or PR is claimed.

The companion CPU-only packed-read item is banked in evidence/p13-1218/r67-headroom/packed-read-design.md and packed-read-analysis.json. It names qmm.hip full-width allocation and cache-store lines and predicts PACKED_READ_CLASS_DELETE with zero resident full-width cache bytes and entries. Reproduction: run analyze_r68.py in this directory. Bank: evidence/p13-1218/r68-attention.

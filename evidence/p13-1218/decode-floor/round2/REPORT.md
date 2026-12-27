# 80% decode floor, ROUND 2 (re-measure + score gate)

## config named per arm
- candidate arm: candidate wheel 258678eab6483d3b2f47af7492474aee (0.32.3.dev20261227+c1a55be9), MLX_ROCM_PACKED_WORD_OUTPUT=1, wide route per the candidate code (8-bit admission only).
- floor_on arm: floor wheel f199ddcfb7237163a7bcc2d6e83432a1 (0.32.3.dev20261227+86ce8545), MLX_ROCM_PACKED_WORD_OUTPUT=1, wide route ON (bits 4 and 8 with !qmm_canonical plus the float32 dtype admission).
- floor_off arm: same floor wheel with MLX_QMV_NO_WIDE=1 (wide route opt-out).
- Board protocol: paired, 3 rotated pairs x 5 steady reps (6 reps, cold excluded), per-run result files, per-run wheel stamps, session START/DONE. 45/45 arms rc=0, 0 failures. Session 2026-12-27T13:06:40Z to 14:47:29Z on the card box.

## per-face results (graded lane ruler; 80 line = 0.8 x printed anchor)
- gemma-4-e4b (line 86.24): candidate 60.42 lane / 60.54 gen tok/s (56.05%); floor_on 14.85 / 14.88 (13.78%); floor_off 15.42 / 15.46 (14.31%). Paired floor_on-candidate +26040.93 ms (3-SE 3924.20); wide attribution floor_off-floor_on -1370.04 ms (3-SE 3991.61).
- nemotron-e4b (line 76.40): candidate 60.43 / 60.55 (63.28%); floor_on 15.41 / 15.44 (16.14%); floor_off 15.43 / 15.46 (16.16%). Paired +24699.09 ms (3-SE 129.91); wide attribution -33.51 ms (3-SE 265.38).
- qwen35-4b (line 106.56): candidate 94.53 / 94.72 (70.97%); floor_on 22.07 / 22.11 (16.57%); floor_off 22.81 / 22.86 (17.13%). Paired +17769.43 ms (3-SE 1522.60); wide attribution -775.76 ms (3-SE 1594.72).
- llama32-3b (line 152.40): candidate 148.96 / 149.27 (78.19%); floor_on 27.15 / 27.20 (14.25%); floor_off 27.10 / 27.15 (14.22%). Paired +14331.74 ms (3-SE 1990.14); wide attribution +26.73 ms (3-SE 77.51).
- phi4-mini (line 89.36): candidate 89.35 / 89.52 (79.99%); floor_on 14.75 / 14.78 (13.20%); floor_off 14.83 / 14.86 (13.28%). Paired +28929.95 ms (3-SE 261.73); wide attribution -195.40 ms (3-SE 436.96).

## headline
The floor wheel as merged is 4-6x SLOWER than the candidate wheel on all five faces; the wide on/off difference is within noise on every face. The regression comes from the PR #23-side engine changes merged on top of the candidate code (a6840962 repo cleanup and 9b04fa19 small-M dispatch fix), not from the candidate code. Round-2 first fix: bisect those two commits and restore the fast decode path.

## memory proof (12-20 format)
- Model file bytes byte-identical across arms for every face (gemma 5146448340, nemotron 4198750292, qwen35 3034147328, llama32 1807423488, phi4 4075960320).
- Cache-bytes peak (steady max): candidate arm 0 for gemma/nemotron/qwen35, 5.45 GB llama32, 6.27 GB phi4; floor arms 8.79 GB (gemma/nemotron/llama32), 10.71 GB qwen35, 8.90 GB phi4. The floor wheel's larger cache peak is part of the regression signature.

## score gate (artifacts in evidence/p13-1218/decode-floor/score-gate/)
- Method validated by controls: the original inline wheel in the original environment reproduces the banked 12-26 keys exactly (gemma stream 927a1216 + logits 202202b0 + tokens; qwen35 stream 7066bfef + tokens).
- Floor wheel, original environment, both wide configs identical for every face: prompt identity Y for all seven; generated tokens bit-exact vs the banked keys for six of seven (gemma, llama31, nemotron, llama32, mistral, phi4); qwen35-4b differs in tokens in both configs (inline-wheel control reproduces the banked key; model files unchanged since Dec 8); logits digests differ for all seven faces in both configs.
- Wide ON vs wide OFF outputs identical for every face: the wide route is numerically neutral in the floor wheel.
- comparison.txt holds the per-face per-config comparison against the banked 12-26 keys.

## artifacts and wheel stamps
- round2/raw/: 45 per-run result files + session.log; round2-analysis.json with per-arm stats and paired diffs.
- score-gate/raw/: 14 score result files; comparison.txt with the banked-key comparison.
- LOG-MANIFEST.json in the parent decode-floor directory names all 46 raw probe logs with md5 and size; raw logs retained on the card box under /var/tmp/r453c-floor/.
- Wheel stamps: candidate 258678eab6483d3b2f47af7492474aee; floor f199ddcfb7237163a7bcc2d6e83432a1 (sha256 ecf50395e43cf390b5c2d7d49e1ddf04106a18104a8c9b639e5ed6769c504656); board rebuild d8806df4c69ca198c3c94381d1788bf5 (round 1).

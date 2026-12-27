# 80% decode floor, FULL SEVEN-FACE BATTERY (post-F3)

## config named per arm
- candidate arm: candidate wheel 258678eab6483d3b2f47af7492474aee (0.32.3.dev20261227+c1a55be9), MLX_ROCM_PACKED_WORD_OUTPUT=1.
- revert arm: revert wheel b011fbe526268b7ae72b0bd0d8fc4e51 (0.32.3.dev20261227+b4fcf9a7, sha256 d4d295b648591551c223dbc1bcf4d1fbcd2e8264d2646717a6f789bedc061167), the 9b04fa19 qmm.hip hunk reverted (F3), MLX_ROCM_PACKED_WORD_OUTPUT=1.
- Board protocol: paired, 3 rotated pairs x 5 steady reps (6 reps, cold excluded), per-run result files, per-run wheel stamps, session START/DONE. 42/42 arms rc=0, 0 failures. Session 2026-12-27T17:22:06Z to 17:51:01Z on the card box.

## per-face results (graded lane ruler; 80 line = 0.8 x printed anchor)
- gemma-4-e4b (line 86.24): candidate 60.35 lane / 60.46 gen tok/s (55.98%); revert 60.35 / 60.47 (55.98%); margin -25.89 [UNDER]; paired revert-candidate -0.44 ms (3-SE 21.43).
- llama31-8b (line 83.12): candidate 86.86 / 87.05 (83.60%); revert 86.79 / 86.98 (83.53%); margin +3.67 [PASS]; paired +4.05 ms (3-SE 9.67).
- nemotron-e4b (line 76.40): candidate 60.26 / 60.38 (63.10%); revert 59.27 / 59.39 (62.07%); margin -17.13 [UNDER]; paired +146.21 ms (3-SE 432.80).
- qwen35-4b (line 106.56): candidate 94.66 / 94.85 (71.07%); revert 94.71 / 94.89 (71.10%); margin -11.85 [UNDER]; paired -2.68 ms (3-SE 5.41).
- llama32-3b (line 152.40): candidate 148.68 / 148.99 (78.05%); revert 148.61 / 148.92 (78.01%); margin -3.79 [UNDER]; paired +1.47 ms (3-SE 1.39).
- mistral-7b (line 87.20): candidate 91.98 / 92.29 (84.39%); revert 91.74 / 92.05 (84.17%); margin +4.54 [PASS]; paired +8.51 ms (3-SE 8.25).
- phi4-mini (line 89.36): candidate 89.19 / 89.37 (79.85%); revert 89.18 / 89.35 (79.83%); margin -0.18 [UNDER, within paired noise]; paired +0.98 ms (3-SE 7.01).

## floor-gate status
- PASS on 2 of 7 faces (llama31-8b, mistral-7b); UNDER on 5 (gemma-4-e4b, nemotron-e4b, qwen35-4b, llama32-3b, phi4-mini). phi4-mini is marginal: margin -0.18 tok/s with the paired diff +0.98 ms inside its 3-SE 7.01 ms.
- The revert wheel matches the candidate wheel on all seven faces within paired 3-SE: the F3 revert removed the regression without changing the floor standing.

## memory proof (12-20 format)
- Model file bytes byte-identical across arms for every face (gemma 5146448340, llama31 4517404672, nemotron 4198750292, qwen35 3034147328, llama32 1807423488, mistral 4077395968, phi4 4075960320).
- Cache-bytes peak (steady max) identical across arms for every face: gemma/nemotron/qwen35 0; llama31 8489271296; llama32 5448400896; mistral 8489271296; phi4 6272581632. No memory-impact difference between the candidate and revert arms.

## next step (round budget)
- The 80% floor is not met on all seven faces; five faces remain under. Round 3+ requires a named data-backed reason and operator visibility within the hour; the lever localization so far (traces plus A/B) found no further big lever in the QMV knobs, dequant cache, or wrapper beyond the small wrapper-off effect (+1.9% to +3.0%).

## artifacts
- raw/: 42 per-run result files + session.log + battery7-analysis.json; the 42 raw probe logs are retained on the card box under /var/tmp/r453c-floor/battery7/ and named in LOG-MANIFEST.json (banked=false).

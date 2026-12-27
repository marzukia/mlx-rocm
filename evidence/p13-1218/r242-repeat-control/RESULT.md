# R242 repeatability control result

Status: COMPLETE. Executed phase order: R1, O, R2. The session started at 2026-12-23T08:08:23Z and ended at 2026-12-23T08:08:44Z; elapsed time was 20.157752 seconds. The driver returned 0.

The identity probe printed `prompt_n=978` and prompt sha256 `959d99f84f4fb30807e7cc42b3a0c3a5e4221875710801710baebb16e56200da`. Phase O reproduced the banked prompt, token streams, generated tokens, logits, source head, and control-wheel provenance; its identity status is MATCH.

- R1: COMPLETE; 11 measured repetitions after 3 discarded warm-ups; median 91.299 ms; spread 0.458 ms; MAD 0.058 ms; outliers 0.
- O: COMPLETE; 22 repetitions with one cold repetition excluded, leaving 21 steady repetitions; median 152.93719293549657 ms; spread 940.1924258563668 ms; MAD 6.3682058826088905 ms; outliers 2 at 1081.6489339340478 ms and 587.7921769861132 ms; outlier-cut median 151.77626512013376 ms.
- R2: COMPLETE; 11 measured repetitions; median 91.401 ms; spread 12.697 ms; MAD 0.111 ms; outliers 0.

The reference bracket differs by 0.102 ms, below the 3 per cent bracket threshold. Both reference phases are outside the frozen reference window, and O is outside both the bank window and the 10 per cent off-bank threshold. The pre-registered evaluation therefore selects `C_SURROUNDING_STATE_MOVED`. Reads (a), (b), and (d) are not met; read (e) passes. No anchor percentage is published and no anchor, decode, PR, or vLLM state is changed.

The configuration deviation is `--ctx-size 2048 -cram 512` plus `MLX_ROCM_QMM_DEQUANT_CACHE_MAX_BYTES=2147483648`. The cause line remains `CAUSE=UNNAMED`. Raw per-phase artifacts, device snapshots, memory samples, command lines, and digests are under `attempt1/`.

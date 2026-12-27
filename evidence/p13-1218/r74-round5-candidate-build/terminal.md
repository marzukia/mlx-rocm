# R74 round-5 GPU gate terminal

STATUS: DEAD_BROKEN_KERNEL. The first gate stopped the session; no wall was scored.

- Build: START 2026-12-20T05:54:12Z, DONE 05:54:47Z, rc=0, elapsed 35 s. Candidate head `9d7c19ed46f1b28ded3347c947fb9daeb1a9878c`; wheel version `0.32.3.dev20261220+9d7c19ed`; .so MD5 `a8d72b22c97f342b8291918fb2eb6f1d`.
- GPU: START 2026-12-20T05:57:15Z, DONE 05:57:26Z, elapsed 11 s. Active build plus GPU time was 46 s; the interval between the build and GPU session is not counted as active time.
- Board process 1: rc=0; wheel MD5 `7f741814096164ab1883328c11882965`; tokens `[976, 88835, 540, 52186, 382, 261, 9800, 3675]`; one-token stream `3cb65cad26f0a517`; full stream `adc48af7fc0a03dc`; logits `db90f0326f0b0c001bde9c943805ac8646ecc875015cd7b23486d16c145c2fc4`; route_line=present; layout_proof=missing as expected.
- Candidate process 1: rc=0; tokens `[0, 0, 0, 0, 0, 0, 0, 0]`; one-token stream `5feceb66ffc86f38`; full stream `4683c7ec07d165c4`; logits `a98347c4d4be5f0c4cba13b0db318bfd8139c987dfe745b223f880a71f193dd4`; route_line=present; layout proof `[wmma-layout] dynamic_smem=51200 scratch_bytes=17668`.
- Gate: `gates-only.json` reports `DEAD_BROKEN_KERNEL`, reason `degenerate output on candidate process 1`. No second pair or wall run followed.
- Pre-registered stop rule: with the stream still all-zero at 51,200 B, only state placement survives as the surviving suspect. The compact-attention class is PARKED; the board base stands. No further attention build is made unless the operator orders one or a <=32 KB correct configuration is evidenced. Round-5 PRIZE=ZERO remains pre-registered; no speed claim attaches.

No PR, answer-key change, precision move, anchor change, vLLM touch, or decode.

## COPES-CHECK 4164 NOTE re-stamp

- State term: 772 B = 256 + 256 + 256 + 4. Round-5 lineage floor: 51,972 B. Minimum surviving configuration, unpadded plus LDS state: 33,540 B. The earlier 51,988 B figure is not used.
- Suspect renamed GLOBAL-SCRATCH DATA PATH: V_global, sizing, lifetime, plumbing, and placement. Softmax-state-in-registers remains the untested <= 32,768 B family.
- Budget versus occupancy: the capacities are budget models per `r69-occupancy-read`, not measured occupancy. Unscored walls are class context only: candidates 138.52-144.28 ms versus same-session boards 151.38-154.21 ms; never a win sentence. `DEAD_BROKEN_KERNEL` and the stop rule are unchanged.

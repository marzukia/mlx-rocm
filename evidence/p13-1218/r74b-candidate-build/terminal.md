# R74b GPU gate terminal

STATUS: DEAD_BROKEN_KERNEL. Attempt 1 stopped at the first failed gate; no wall was scored.

- Build: START 2026-12-20T05:31:06Z, DONE 05:31:41Z, rc=0, elapsed 35 s. Candidate head `b2631f8737d94b7c31c783839ed83b644c948c60`; wheel version `0.32.3.dev20261220+b2631f87`; .so MD5 `40d1cdfbda136fa61dd1a3c0b97a6d92`.
- GPU: START 2026-12-20T05:31:41Z, DONE 05:31:53Z, elapsed 12 s. Total elapsed 47 s. Cap was 2 attempts x (150 s build + 90 s runs); attempt 2 was not run.
- Board process 1: rc=0; wheel MD5 `7f741814096164ab1883328c11882965`; tokens `[976, 88835, 540, 52186, 382, 261, 9800, 3675]`; one-token stream `3cb65cad26f0a517`; full stream `adc48af7fc0a03dc`; logits `db90f0326f0b0c001bde9c943805ac8646ecc875015cd7b23486d16c145c2fc4`; route_line=present; layout_proof=missing as expected.
- Candidate process 1: rc=0; tokens `[0, 0, 0, 0, 0, 0, 0, 0]`; one-token stream `5feceb66ffc86f38`; full stream `4683c7ec07d165c4`; logits `a98347c4d4be5f0c4cba13b0db318bfd8139c987dfe745b223f880a71f193dd4`; route_line=present; layout proof `[wmma-layout] dynamic_smem=32768 scratch_bytes=17156`.
- Gate: `gates-only.json` reports `DEAD_BROKEN_KERNEL`, reason `degenerate output on candidate process 1`. No second pair or wall run followed.
- Fallback: `s-global-read.md` records the S-global store and fence read. No round 4 build until Cloudy rules.

No PR, answer-key change, precision move, anchor change, vLLM touch, or decode.

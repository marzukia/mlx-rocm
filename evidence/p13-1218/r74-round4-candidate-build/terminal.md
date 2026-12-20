# R74 round-4 GPU gate terminal

STATUS: DEAD_BROKEN_KERNEL. The first gate stopped the session; no wall was scored.

- Build: START 2026-12-20T05:41:14Z, DONE 05:42:16Z, rc=0, elapsed 62 s. Candidate head `c82716d2ae82d97e0afba777a7b354278e9a6a96`; wheel version `0.32.3.dev20261220+c82716d2`; .so MD5 `7b48b6a07330c48ca9809d9c5e1117f0`.
- GPU: START 2026-12-20T05:48:12Z, DONE 05:48:25Z, elapsed 13 s. Active build plus GPU time was 75 s; the interval between the builds and GPU session is not counted as active time.
- Board process 1: rc=0; wheel MD5 `7f741814096164ab1883328c11882965`; tokens `[976, 88835, 540, 52186, 382, 261, 9800, 3675]`; one-token stream `3cb65cad26f0a517`; full stream `adc48af7fc0a03dc`; logits `db90f0326f0b0c001bde9c943805ac8646ecc875015cd7b23486d16c145c2fc4`; route_line=present; layout_proof=missing as expected.
- Candidate process 1: rc=0; tokens `[0, 0, 0, 0, 0, 0, 0, 0]`; one-token stream `5feceb66ffc86f38`; full stream `4683c7ec07d165c4`; logits `a98347c4d4be5f0c4cba13b0db318bfd8139c987dfe745b223f880a71f193dd4`; route_line=present; layout proof `[wmma-layout] dynamic_smem=49152 scratch_bytes=17156`.
- Gate: `gates-only.json` reports `DEAD_BROKEN_KERNEL`, reason `degenerate output on candidate process 1`. No second pair or wall run followed.
- Audit: `pad-state-audit.md` names the PAD-restoration discriminating change. No round-5 build until Cloudy rules; the attention class is parked and card time moves to R72.

No PR, answer-key change, precision move, anchor change, vLLM touch, or decode.

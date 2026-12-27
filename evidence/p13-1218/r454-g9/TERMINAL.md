# R454 Gate 9 terminal card

- STATUS: COMPLETE with `PROBE_NOT_MATCHED`. START `2026-12-26T04:03:31Z`; DONE `2026-12-26T04:03:41Z`; total elapsed about 10 s. Start 1 elapsed `6.304854` s and returned rc=0. Starts 2 and 3 were not run after the kill condition failed.
- Start 1 evaluation: `4694.84 ms / 512 tokens` = `109.055900 tok/s`; frozen printed rate `111.7 tok/s`; difference `-2.367144` per cent, outside the 2.0 per cent kill band. Prompt timing was `107.57 ms / 978 tokens` = `9091.754207 tok/s`.
- Publication: `PROBE_NOT_MATCHED`; comparability conclusion: `NO_COMPARABILITY_CONCLUSION`. The failed reproduction is not evidence about the frozen row, and no anchor change is claimed.
- Pre-flight passed before the timed start: reference CLI `f10ff3b`; GGUF MD5 `638ab78d9a60d636c768b0f0dbf9dcf7`; model size `4084611040` bytes; prompt SHA `d28eebdebd0506d676e1eda51a4d2638e4ec5769f18eb9fac5ac7199a1a0dbbc`. The exact command, version banner, help output, and raw log are in `raw/command.log`, `raw/session.log`, `raw/cli-help.log`, and `raw/start1.log`.
- Start 2 status: `NOT_RUN`, reason `PROBE_NOT_MATCHED`. Start 3 status: `NOT_RUN`, reason `PROBE_NOT_MATCHED`; no sampling-split start was launched.
- Bank regime: SCRUB-POST copies in `raw/`; raw originals remain outside the repository. `analysis.json` is the recomputed summary. No build was performed.
- Anchor table, board rows, answer key, and anchors are unchanged. No score pass, PR, merge, deploy, or vLLM change is claimed.
- Delivery requires hosted push, hosted re-read, mirror push, and mirror re-read. Both `ls-remote` lines will be printed in the terminal message after the bank lands.

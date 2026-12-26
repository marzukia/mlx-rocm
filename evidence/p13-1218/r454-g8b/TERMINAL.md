# R454 Gate 8B terminal card — ATTEMPT 2 RUNNING

- STATUS: IN_PROGRESS. Attempt 1 stopped at `2026-12-26T03:45:04Z` after two valid OS processes because its cumulative file count stopped the runner; its raw output is preserved separately. Attempt 2 START `2026-12-26T03:45:28Z`; Neon PID `3165431`; session bound 900 seconds.
- The attempt-2 runner counts the three expected arm files for the current process, not cumulative files across processes.
- Pre-flight PASS before the first timed process. Plain board wheel MD5 `7561f76800808802b65e8e639e4d7b42`; harness MD5 `d671a0cee1edbd6e3c4f79e594760ac2`; engine MD5 `d1a645aba96488dc8d6a3e27fb393397`; QMM MD5 `86c83c51074720d41b086d3c4b5b257d`; packed word output OFF.
- Design: 12 OS processes, each containing SUB, DB, and M1 with two cold/steady records; 36 arm-labelled result/log files expected. Faces phi4-mini and mistral-7b; windows 128, 256, 512; recipe index zero.
- The terminal verdict, DONE stamp, result count, analyzer result, and hosted and mirror `ls-remote` lines will replace this RUNNING card after the bank is complete.
- No board row, answer key, anchor, pull request, merge, or vLLM change is claimed by this running card.

# R244 region-paired board result

Status: COMPLETE. Board complete: true. Executed arms: 30 of 30. Elapsed: 269.363950 seconds. Start: 2026-12-23T08:16:21Z; done: 2026-12-23T08:20:50Z.

No build and no reference-engine run occurred. Decode is frozen, anchors are unchanged, vLLM is untouched, and PR state is unchanged. The cause line is `CAUSE=UNNAMED`.

## Executed order

EXECUTED_ARM_ORDER=["1:warmup-control-window-B-phi4-mini", "2:candidate-window-A-phi4-mini", "3:control-window-A-phi4-mini", "4:control-window-B-phi4-mini", "5:candidate-window-B-phi4-mini", "6:candidate-window-A-gemma-4-e4b", "7:control-window-A-gemma-4-e4b", "8:control-window-B-gemma-4-e4b", "9:candidate-window-B-gemma-4-e4b", "10:candidate-window-A-nemotron-e4b", "11:control-window-A-nemotron-e4b", "12:control-window-B-nemotron-e4b", "13:candidate-window-B-nemotron-e4b", "14:candidate-window-A-qwen35-4b", "15:control-window-A-qwen35-4b", "16:control-window-B-qwen35-4b", "17:candidate-window-B-qwen35-4b", "18:candidate-window-A-llama32-3b", "19:control-window-A-llama32-3b", "20:control-window-B-llama32-3b", "21:candidate-window-B-llama32-3b", "22:candidate-window-A-mistral-7b", "23:control-window-A-mistral-7b", "24:control-window-B-mistral-7b", "25:candidate-window-B-mistral-7b", "26:candidate-window-A-llama31-8b", "27:control-window-A-llama31-8b", "28:control-window-B-llama31-8b", "29:candidate-window-B-llama31-8b", "30:closing-control-window-A-phi4-mini"]

## Session gate

Session label: MILLISECONDS_ONLY. Percentage publishable: false. The terminal contains no percentage output.

- phi4-mini paired window-A control outside its band: median 144.480023 ms; allowed 131.940400-138.866100 ms.
- mistral-7b paired window-A control outside its band: median 255.703598 ms; allowed 244.457656-254.435520 ms.
- llama31-8b paired window-A control outside its band: median 236.662429 ms; allowed 225.311059-234.507429 ms.
- All other paired window-A controls are inside their bands.
- Closing phi4-mini control: median 137.148059 ms, inside the explicit 131.9404-138.8661 ms band; difference from the paired control -7.331964 ms; outliers 3; never averaged. The other control misses still force milliseconds only.

## Gated-face read

Candidate window-A median: 130.005003 ms; identity: MATCH. This is between 127.2232 ms and 134.6331 ms, so read (b) is met numerically: partial gain in the graded region. Read (a) is not met and read (c) is not met. Read (d) is met because the session is milliseconds only.

## Paired results

- phi4-mini window A: control 144.480023 ms; candidate 130.005003 ms; delta -14.475020 ms; identity control/candidate MATCH/MATCH; outliers control/candidate 0/0; wall quote MEASURED.
- phi4-mini window B: control 158.116101 ms; candidate 147.299269 ms; delta -10.816832 ms; identity control/candidate MATCH/MATCH; outliers control/candidate 0/0; wall quote MEASURED.
- gemma-4-e4b window A: control 165.469121 ms; candidate 165.150618 ms; delta -0.318503 ms; identity control/candidate MATCH/MATCH; outliers control/candidate 0/0; wall quote MEASURED.
- gemma-4-e4b window B: control 185.256215 ms; candidate 185.426017 ms; delta 0.169802 ms; identity control/candidate MATCH/MATCH; outliers control/candidate 0/0; wall quote MEASURED.
- nemotron-e4b window A: control 165.330379 ms; candidate 165.126793 ms; delta -0.203586 ms; identity control/candidate MATCH/MATCH; outliers control/candidate 0/0; wall quote MEASURED.
- nemotron-e4b window B: control 185.131489 ms; candidate 185.418622 ms; delta 0.287133 ms; identity control/candidate MATCH/MATCH; outliers control/candidate 0/0; wall quote MEASURED.
- qwen35-4b window A: control 247.960056 ms; candidate 246.535238 ms; delta -1.424818 ms; identity control/candidate MATCH/OUTPUT_MOVE; outliers control/candidate 0/0; wall quote NO_WALL_QUOTE_OUTPUT_MOVE.
- qwen35-4b window B: control 263.754890 ms; candidate 262.533869 ms; delta -1.221021 ms; identity control/candidate MATCH/OUTPUT_MOVE; outliers control/candidate 0/0; wall quote NO_WALL_QUOTE_OUTPUT_MOVE.
- llama32-3b window A: control 115.885031 ms; candidate 110.937784 ms; delta -4.947247 ms; identity control/candidate MATCH/MATCH; outliers control/candidate 0/0; wall quote MEASURED.
- llama32-3b window B: control 126.517262 ms; candidate 121.183444 ms; delta -5.333818 ms; identity control/candidate MATCH/MATCH; outliers control/candidate 0/0; wall quote MEASURED.
- mistral-7b window A: control 255.703598 ms; candidate 245.791852 ms; delta -9.911746 ms; identity control/candidate MATCH/MATCH; outliers control/candidate 0/0; wall quote MEASURED.
- mistral-7b window B: control 271.280708 ms; candidate 261.438555 ms; delta -9.842153 ms; identity control/candidate MATCH/MATCH; outliers control/candidate 0/0; wall quote MEASURED.
- llama31-8b window A: control 236.662429 ms; candidate 228.169039 ms; delta -8.493390 ms; identity control/candidate MATCH/MATCH; outliers control/candidate 0/0; wall quote MEASURED.
- llama31-8b window B: control 255.307016 ms; candidate 246.701115 ms; delta -8.605901 ms; identity control/candidate MATCH/MATCH; outliers control/candidate 0/0; wall quote MEASURED.

Read (e) fired on qwen35-4b in both regions. Candidate logits sha256 is `71739b43c540e8cb915964f782f0a8f87b0efe41f850435e4bc98518d2a0f610`, versus banked `64507d17e818d1e05ece675e2e32131e77a2b95d5fa235f70d904b8ba7bcf02c`. No wall quote is made from that face.

## Cross-window readings

- phi4-mini: window A 130.005003 ms; window B 147.299269 ms; delta 17.294266 ms; CROSS_WINDOW_NO_VERDICT.
- gemma-4-e4b: window A 165.150618 ms; window B 185.426017 ms; delta 20.275399 ms; CROSS_WINDOW_NO_VERDICT.
- nemotron-e4b: window A 165.126793 ms; window B 185.418622 ms; delta 20.291829 ms; CROSS_WINDOW_NO_VERDICT.
- qwen35-4b: window A 246.535238 ms; window B 262.533869 ms; delta 15.998631 ms; CROSS_WINDOW_NO_VERDICT.
- llama32-3b: window A 110.937784 ms; window B 121.183444 ms; delta 10.245660 ms; CROSS_WINDOW_NO_VERDICT.
- mistral-7b: window A 245.791852 ms; window B 261.438555 ms; delta 15.646703 ms; CROSS_WINDOW_NO_VERDICT.
- llama31-8b: window A 228.169039 ms; window B 246.701115 ms; delta 18.532076 ms; CROSS_WINDOW_NO_VERDICT.

Raw per-repetition walls, cache counters, device snapshots, driver MD5s, identities, and enriched per-arm JSON are under `attempt1/`. The dry-run-only record is under `dry-run-only/`.

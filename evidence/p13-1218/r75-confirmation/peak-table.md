# R75 peak-component table

Arithmetic residual = process_active_cache_peak - non_cache_active - dequant_cache_peak. It is unattributed, not a mechanism claim. Negative residuals mean the metrics are not additive.

| source | face | packed_B | noncache_B | dequant_peak_B | process_active_cache_peak_B | arithmetic_residual_B |
|---|---|---:|---:|---:|---:|---:|
| r63-cope-4157/attempt4/mistral-7b-board-process1-raw/mistral-7b-unprofiled.json | mistral-7b | NOT_RECORDED | 4684255976 | 8707375104 | 15412675584 | 2021044504 |
| r63-cope-4157/attempt4/mistral-7b-board-process2-raw/mistral-7b-unprofiled.json | mistral-7b | NOT_RECORDED | 4774335328 | 8707375104 | 16119514112 | 2637803680 |
| r63-cope-4157/attempt4/mistral-7b-rollback-process1-raw/mistral-7b-unprofiled.json | mistral-7b | NOT_RECORDED | 4785038200 | 8707375104 | 16119514112 | 2627100808 |
| r63-cope-4157/attempt4/mistral-7b-rollback-process2-raw/mistral-7b-unprofiled.json | mistral-7b | NOT_RECORDED | 4646474312 | 8707375104 | 16119514112 | 2765664696 |
| r63-cope-4157/attempt3/mistral-7b-rollback-process1-raw/mistral-7b-unprofiled.json | mistral-7b | NOT_RECORDED | 4705690392 | 8707375104 | 15412675584 | 1999610088 |
| r63-cope-4157/attempt3/mistral-7b-rollback-process2-raw/mistral-7b-unprofiled.json | mistral-7b | NOT_RECORDED | 4678279800 | 8707375104 | 16119514112 | 2733859208 |
| r63-cope-4157/attempt2/mistral-7b-board-process1-raw/mistral-7b-unprofiled.json | mistral-7b | NOT_RECORDED | 4625351224 | 8707375104 | 15412675584 | 2079949256 |
| r63-cope-4157/attempt2/mistral-7b-board-process2-raw/mistral-7b-unprofiled.json | mistral-7b | NOT_RECORDED | 4790494104 | 8707375104 | 16119514112 | 2621644904 |
| r63-cope-4157/attempt2/mistral-7b-rollback-process1-raw/mistral-7b-unprofiled.json | mistral-7b | NOT_RECORDED | 4785058696 | 8707375104 | 16119514112 | 2627080312 |
| r63-cope-4157/attempt2/mistral-7b-rollback-process2-raw/mistral-7b-unprofiled.json | mistral-7b | NOT_RECORDED | 4726518536 | 8707375104 | 16119514112 | 2685620472 |
| r63-cope-4157/attempt1/mistral-7b-board-process1-raw/mistral-7b-unprofiled.json | mistral-7b | NOT_RECORDED | 4787786632 | 8707375104 | 16119514112 | 2624352376 |
| r65-cache-residency/attempt3/mistral-candidate-process1-raw/mistral-7b-unprofiled.json | mistral-7b | 4077480215 | 4689625848 | 8606711808 | 16330179584 | 3033841928 |
| r65-cache-residency/attempt2/mistral-candidate-process1-raw/mistral-7b-unprofiled.json | mistral-7b | 4077480215 | 4614266888 | 8606711808 | 16338403904 | 3117425208 |
| r65-cache-residency/attempt1/mistral-candidate-process1-raw/mistral-7b-unprofiled.json | mistral-7b | 4077480215 | 4732498792 | 8707375104 | 16371713024 | 2931839128 |
| r67-headroom/attempt2/mistral-7b-board-output-process1-raw/mistral-7b-unprofiled.json | mistral-7b | 4077395968 | 4785165192 | 8707375104 | 16119514112 | 2626973816 |
| r67-headroom/attempt2/mistral-7b-candidate-output-process1-raw/mistral-7b-unprofiled.json | mistral-7b | 4077395968 | 4790416272 | 8606711808 | 16266576896 | 2869448816 |
| r67-headroom/attempt2/mistral-7b-board-process1-raw/mistral-7b-unprofiled.json | mistral-7b | 4077395968 | 4726088408 | 8707375104 | 16119514112 | 2686050600 |
| r67-headroom/attempt2/mistral-7b-board-process2-raw/mistral-7b-unprofiled.json | mistral-7b | 4077395968 | 4785050504 | 8707375104 | 16119514112 | 2627088504 |
| r67-headroom/attempt2/mistral-7b-candidate-process1-raw/mistral-7b-unprofiled.json | mistral-7b | 4077395968 | 4694975232 | 8606711808 | 16301491200 | 2999804160 |
| r67-headroom/attempt2/mistral-7b-candidate-process2-raw/mistral-7b-unprofiled.json | mistral-7b | 4077395968 | 4721173240 | 8606711808 | 16310322176 | 2982437128 |
| r70-board-battery/attempt1/mistral-7b-process2-raw/mistral-7b-unprofiled.json | mistral-7b | 4077395968 | 4742163200 | 8606711808 | 16270574592 | 2921699584 |
| r70-board-battery/attempt1/llama31-8b-process2-raw/llama31-8b-unprofiled.json | llama31-8b | 4517404672 | 6618759176 | 8606711808 | 16573469248 | 1347998264 |
| r70-board-battery/attempt1/llama31-8b-process1-raw/llama31-8b-unprofiled.json | llama31-8b | 4517404672 | 6618759176 | 8606711808 | 16521597952 | 1296126968 |
| r70-board-battery/attempt1/mistral-7b-process1-raw/mistral-7b-unprofiled.json | mistral-7b | 4077395968 | 4657046104 | 8606711808 | 16301491200 | 3037733288 |
| r73c-paired-session/attempt1/mistral-7b-rollback-process2-raw/mistral-7b-unprofiled.json | mistral-7b | 4077395968 | 4785038200 | 8707375104 | 16119514112 | 2627100808 |
| r73c-paired-session/attempt1/llama31-8b-rollback-process1-raw/llama31-8b-unprofiled.json | llama31-8b | 4517404672 | 6713641696 | 8707375104 | 16539620352 | 1118603552 |
| r73c-paired-session/attempt1/llama31-8b-board-process2-raw/llama31-8b-unprofiled.json | llama31-8b | 4517404672 | 6713651944 | 8707375104 | 16539620352 | 1118593304 |
| r73c-paired-session/attempt1/mistral-7b-rollback-process1-raw/mistral-7b-unprofiled.json | mistral-7b | 4077395968 | 4710085288 | 8707375104 | 16119514112 | 2702053720 |
| r73c-paired-session/attempt1/llama31-8b-rollback-process2-raw/llama31-8b-unprofiled.json | llama31-8b | 4517404672 | 6713725672 | 8707375104 | 15967392768 | 546291992 |
| r73c-paired-session/attempt1/mistral-7b-board-process1-raw/mistral-7b-unprofiled.json | mistral-7b | 4077395968 | 4774433640 | 8707375104 | 16119514112 | 2637705368 |
| r73c-paired-session/attempt1/llama31-8b-board-process1-raw/llama31-8b-unprofiled.json | llama31-8b | 4517404672 | 6703174376 | 8707375104 | 15967392768 | 556843288 |
| r73c-paired-session/attempt1/mistral-7b-board-process2-raw/mistral-7b-unprofiled.json | mistral-7b | 4077395968 | 4752876320 | 8707375104 | 16119514112 | 2659262688 |

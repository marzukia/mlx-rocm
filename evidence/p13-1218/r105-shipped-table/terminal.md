# R105 shipped-wheel merge table

STATUS: R105_FILE_ONLY_TABLE_RESTATED. The main rows use the R102 shipped-wheel unprofiled raws. R103 is demoted context and is not the PR binary.

| model | shipped median ms | tokens | run rate tok/s | percent of frozen reference | 80 gate | parity | head | wheel md5 |
|---|---:|---:|---:|---:|---|---|---|---|
| gemma-4-e4b | 183.143584 | 982 | 5361.913 | 137.21% | MET | BEATS | d4428f7d9473a36ad9015d6aa018ed0bcfb541ca | 23039c8fa8777db8ec83763fef442fc0 |
| nemotron-e4b | 183.369011 | 982 | 5355.321 | 118.11% | MET | BEATS | d4428f7d9473a36ad9015d6aa018ed0bcfb541ca | 23039c8fa8777db8ec83763fef442fc0 |
| qwen35-4b | 260.670700 | 1005 | 3855.439 | 97.16% | MET | DOES-NOT-BEAT | d4428f7d9473a36ad9015d6aa018ed0bcfb541ca | 23039c8fa8777db8ec83763fef442fc0 |
| llama32-3b | 124.853367 | 1022 | 8185.602 | 96.89% | MET | DOES-NOT-BEAT | d4428f7d9473a36ad9015d6aa018ed0bcfb541ca | 23039c8fa8777db8ec83763fef442fc0 |
| mistral-7b | 266.205427 | 1079 | 4053.261 | 96.55% | MET | DOES-NOT-BEAT | d4428f7d9473a36ad9015d6aa018ed0bcfb541ca | 23039c8fa8777db8ec83763fef442fc0 |
| llama31-8b | 249.383762 | 1022 | 4098.102 | 142.31% | MET | BEATS | d4428f7d9473a36ad9015d6aa018ed0bcfb541ca | 23039c8fa8777db8ec83763fef442fc0 |
| phi4-mini | 151.137750 | 978 | 6470.918 | 67.34% | NOT_MET | DOES-NOT-BEAT | d4428f7d9473a36ad9015d6aa018ed0bcfb541ca | 23039c8fa8777db8ec83763fef442fc0 |

PHI4 SHORTFALL: 151.137750 - 127.223153 = 23.914597 ms. The requirement moved 3.643136 ms because the build wall changed, not the ruler.

The prior R77/G5 rows are superseded-not-deleted in PR body section 3A. R103 context remains stamped with head ad68af9ff436161a419f2438e5823c3e5a9dc344 and wheel md5 6f67866e9dd1345dddc0412b82afd469; it is not used as the PR binary.

Evidence: r105-shipped-table.json and the R102 raw result files. No PR merge, decode, answer-key, anchor, or vLLM change.

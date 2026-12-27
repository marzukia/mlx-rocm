# R244 terminal

Session=COMPLETE arms=30/30 elapsed_s=269.363950 start=2026-12-23T08:16:21Z done=2026-12-23T08:20:50Z
CAUSE=UNNAMED

## Paired terminal

| face | window | control rc | control median ms | candidate rc | candidate median ms | delta ms | control identity | candidate identity | outliers control/candidate | wall quote |
|---|---|---:|---:|---:|---:|---:|---|---|---|---|
| phi4-mini | A | 0 | 144.480023 | 0 | 130.005003 | -14.475020 | MATCH | MATCH | 0/0 | MEASURED |
| phi4-mini | B | 0 | 158.116101 | 0 | 147.299269 | -10.816832 | MATCH | MATCH | 0/0 | MEASURED |
| gemma-4-e4b | A | 0 | 165.469121 | 0 | 165.150618 | -0.318503 | MATCH | MATCH | 0/0 | MEASURED |
| gemma-4-e4b | B | 0 | 185.256215 | 0 | 185.426017 | 0.169802 | MATCH | MATCH | 0/0 | MEASURED |
| nemotron-e4b | A | 0 | 165.330379 | 0 | 165.126793 | -0.203586 | MATCH | MATCH | 0/0 | MEASURED |
| nemotron-e4b | B | 0 | 185.131489 | 0 | 185.418622 | 0.287133 | MATCH | MATCH | 0/0 | MEASURED |
| qwen35-4b | A | 0 | 247.960056 | 0 | 246.535238 | -1.424818 | MATCH | OUTPUT_MOVE | 0/0 | NO_WALL_QUOTE_OUTPUT_MOVE |
| qwen35-4b | B | 0 | 263.754890 | 0 | 262.533869 | -1.221021 | MATCH | OUTPUT_MOVE | 0/0 | NO_WALL_QUOTE_OUTPUT_MOVE |
| llama32-3b | A | 0 | 115.885031 | 0 | 110.937784 | -4.947247 | MATCH | MATCH | 0/0 | MEASURED |
| llama32-3b | B | 0 | 126.517262 | 0 | 121.183444 | -5.333818 | MATCH | MATCH | 0/0 | MEASURED |
| mistral-7b | A | 0 | 255.703598 | 0 | 245.791852 | -9.911746 | MATCH | MATCH | 0/0 | MEASURED |
| mistral-7b | B | 0 | 271.280708 | 0 | 261.438555 | -9.842153 | MATCH | MATCH | 0/0 | MEASURED |
| llama31-8b | A | 0 | 236.662429 | 0 | 228.169039 | -8.493390 | MATCH | MATCH | 0/0 | MEASURED |
| llama31-8b | B | 0 | 255.307016 | 0 | 246.701115 | -8.605901 | MATCH | MATCH | 0/0 | MEASURED |

## Arm result index

| order | arm | face | window | rc | result | median ms | steady n | outliers |
|---:|---|---|---|---:|---|---:|---:|---:|
| 1 | warmup-control-window-B-phi4-mini | phi4-mini | B | 0 | attempt1/results/warmup-control-window-B-phi4-mini.json | 154.197411 | 3 | 0 |
| 2 | candidate-window-A-phi4-mini | phi4-mini | A | 0 | attempt1/results/candidate-window-A-phi4-mini.json | 130.005003 | 21 | 0 |
| 3 | control-window-A-phi4-mini | phi4-mini | A | 0 | attempt1/results/control-window-A-phi4-mini.json | 144.480023 | 21 | 0 |
| 4 | control-window-B-phi4-mini | phi4-mini | B | 0 | attempt1/results/control-window-B-phi4-mini.json | 158.116101 | 21 | 0 |
| 5 | candidate-window-B-phi4-mini | phi4-mini | B | 0 | attempt1/results/candidate-window-B-phi4-mini.json | 147.299269 | 21 | 0 |
| 6 | candidate-window-A-gemma-4-e4b | gemma-4-e4b | A | 0 | attempt1/results/candidate-window-A-gemma-4-e4b.json | 165.150618 | 21 | 0 |
| 7 | control-window-A-gemma-4-e4b | gemma-4-e4b | A | 0 | attempt1/results/control-window-A-gemma-4-e4b.json | 165.469121 | 21 | 0 |
| 8 | control-window-B-gemma-4-e4b | gemma-4-e4b | B | 0 | attempt1/results/control-window-B-gemma-4-e4b.json | 185.256215 | 21 | 0 |
| 9 | candidate-window-B-gemma-4-e4b | gemma-4-e4b | B | 0 | attempt1/results/candidate-window-B-gemma-4-e4b.json | 185.426017 | 21 | 0 |
| 10 | candidate-window-A-nemotron-e4b | nemotron-e4b | A | 0 | attempt1/results/candidate-window-A-nemotron-e4b.json | 165.126793 | 21 | 0 |
| 11 | control-window-A-nemotron-e4b | nemotron-e4b | A | 0 | attempt1/results/control-window-A-nemotron-e4b.json | 165.330379 | 21 | 0 |
| 12 | control-window-B-nemotron-e4b | nemotron-e4b | B | 0 | attempt1/results/control-window-B-nemotron-e4b.json | 185.131489 | 21 | 0 |
| 13 | candidate-window-B-nemotron-e4b | nemotron-e4b | B | 0 | attempt1/results/candidate-window-B-nemotron-e4b.json | 185.418622 | 21 | 0 |
| 14 | candidate-window-A-qwen35-4b | qwen35-4b | A | 0 | attempt1/results/candidate-window-A-qwen35-4b.json | 246.535238 | 21 | 0 |
| 15 | control-window-A-qwen35-4b | qwen35-4b | A | 0 | attempt1/results/control-window-A-qwen35-4b.json | 247.960056 | 21 | 0 |
| 16 | control-window-B-qwen35-4b | qwen35-4b | B | 0 | attempt1/results/control-window-B-qwen35-4b.json | 263.754890 | 21 | 0 |
| 17 | candidate-window-B-qwen35-4b | qwen35-4b | B | 0 | attempt1/results/candidate-window-B-qwen35-4b.json | 262.533869 | 21 | 0 |
| 18 | candidate-window-A-llama32-3b | llama32-3b | A | 0 | attempt1/results/candidate-window-A-llama32-3b.json | 110.937784 | 21 | 0 |
| 19 | control-window-A-llama32-3b | llama32-3b | A | 0 | attempt1/results/control-window-A-llama32-3b.json | 115.885031 | 21 | 0 |
| 20 | control-window-B-llama32-3b | llama32-3b | B | 0 | attempt1/results/control-window-B-llama32-3b.json | 126.517262 | 21 | 0 |
| 21 | candidate-window-B-llama32-3b | llama32-3b | B | 0 | attempt1/results/candidate-window-B-llama32-3b.json | 121.183444 | 21 | 0 |
| 22 | candidate-window-A-mistral-7b | mistral-7b | A | 0 | attempt1/results/candidate-window-A-mistral-7b.json | 245.791852 | 21 | 0 |
| 23 | control-window-A-mistral-7b | mistral-7b | A | 0 | attempt1/results/control-window-A-mistral-7b.json | 255.703598 | 21 | 0 |
| 24 | control-window-B-mistral-7b | mistral-7b | B | 0 | attempt1/results/control-window-B-mistral-7b.json | 271.280708 | 21 | 0 |
| 25 | candidate-window-B-mistral-7b | mistral-7b | B | 0 | attempt1/results/candidate-window-B-mistral-7b.json | 261.438555 | 21 | 0 |
| 26 | candidate-window-A-llama31-8b | llama31-8b | A | 0 | attempt1/results/candidate-window-A-llama31-8b.json | 228.169039 | 21 | 0 |
| 27 | control-window-A-llama31-8b | llama31-8b | A | 0 | attempt1/results/control-window-A-llama31-8b.json | 236.662429 | 21 | 0 |
| 28 | control-window-B-llama31-8b | llama31-8b | B | 0 | attempt1/results/control-window-B-llama31-8b.json | 255.307016 | 21 | 0 |
| 29 | candidate-window-B-llama31-8b | llama31-8b | B | 0 | attempt1/results/candidate-window-B-llama31-8b.json | 246.701115 | 21 | 0 |
| 30 | closing-control-window-A-phi4-mini | phi4-mini | A | 0 | attempt1/results/closing-control-window-A-phi4-mini.json | 137.148059 | 21 | 3 |

## Cross-window readings

| face | window A candidate ms | window B candidate ms | delta ms | verdict |
|---|---:|---:|---:|---|
| phi4-mini | 130.005003 | 147.299269 | 17.294266 | CROSS_WINDOW_NO_VERDICT |
| gemma-4-e4b | 165.150618 | 185.426017 | 20.275399 | CROSS_WINDOW_NO_VERDICT |
| nemotron-e4b | 165.126793 | 185.418622 | 20.291829 | CROSS_WINDOW_NO_VERDICT |
| qwen35-4b | 246.535238 | 262.533869 | 15.998631 | CROSS_WINDOW_NO_VERDICT |
| llama32-3b | 110.937784 | 121.183444 | 10.245660 | CROSS_WINDOW_NO_VERDICT |
| mistral-7b | 245.791852 | 261.438555 | 15.646703 | CROSS_WINDOW_NO_VERDICT |
| llama31-8b | 228.169039 | 246.701115 | 18.532076 | CROSS_WINDOW_NO_VERDICT |

Raw probe logs and enriched results are under attempt1/. Derived arm logs are under arm-logs/.

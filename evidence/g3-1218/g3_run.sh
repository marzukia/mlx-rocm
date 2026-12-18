#!/bin/bash
# G3 measurement (cloudy sequence, 12-18): the 7-face battery on the G3
# wheel (0.32.3.dev20261218+3692be56, $HOME/.venvs/mlx-rocm-g3),
# the self-locating repo driver by path (H2), the 3692be5 worktree
# /tmp/g3/work. Acceptance: llama31 both legs (prefill >= 3380.8 = 99% of
# 3414.97, decode >= 70.12 = 99% of 70.83) + the small-set gains held
# (llama32/phi4/mistral vs the d0af30e round-2 numbers: 7456.18 / 5694.73 /
# 3418.49) + no word movement on any face (the 7-face stream identity vs
# the d0af30e battery streams).
set -u
VENV=$HOME/.venvs/mlx-rocm-g3/bin/python
DRIVER=/tmp/g3/work/harness/battery_driver.py
mkdir -p /tmp/g3b
echo "G3-START $(date -u +%H:%M:%S)"
$VENV -c "import importlib.metadata as m; print(\"G3-WHEEL\", m.version(\"mlx\"))"
for spec in "llama31-8b mlx-community/Llama-3.1-8B-Instruct-4bit"            "llama32-3b mlx-community/Llama-3.2-3B-Instruct-4bit"            "phi4-mini models/Phi-4-mini-instruct-q8full"            "mistral-7b mlx-community/Mistral-7B-Instruct-v0.3-4bit"            "gemma-4-e4b models/gemma-4-e4b-it-4bit"            "qwen35-4b models/Qwen3.5-4B-4bit"            "nemotron-e4b models/Nemotron-3.5-Bolt-E4B-4bit"; do
  face=${spec%% *}; src=${spec#* }
  echo "G3-FACE-$face $(date -u +%H:%M:%S)"
  $VENV $DRIVER $face $src /tmp/g3b g3-$face > /tmp/g3b/g3-$face.log 2>&1
  echo "G3-FACE-RC $face rc=$?"
done
echo "G3-DONE $(date -u +%H:%M:%S)"

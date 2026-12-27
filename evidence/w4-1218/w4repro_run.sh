#!/bin/bash
# W4 repros: one model per process, serial (the battery discipline).
set -u
VENV=$HOME/.venvs/mlx-rocm/bin/python
mkdir -p /tmp/w4repro
cd $HOME/mlx-rocm
echo "W4REPRO-START $(date -u +%H:%M:%S)"
$VENV /tmp/w4repro/w4repro_a.py > /tmp/w4repro/repro_a_gemma.log 2>&1
echo "W4REPRO-RC a rc=$?"
$VENV /tmp/w4repro/w4repro_b.py gemma-4-e4b models/gemma-4-e4b-it-4bit none > /tmp/w4repro/repro_b_gemma.log 2>&1
echo "W4REPRO-RC b-gemma rc=$?"
$VENV /tmp/w4repro/w4repro_b.py nemotron-e4b models/Nemotron-3.5-Bolt-E4B-4bit none > /tmp/w4repro/repro_b_nemotron.log 2>&1
echo "W4REPRO-RC b-nemotron rc=$?"
$VENV /tmp/w4repro/w4repro_b.py qwen35-4b models/Qwen3.5-4B-4bit free > /tmp/w4repro/repro_b_qwen35.log 2>&1
echo "W4REPRO-RC b-qwen35 rc=$?"
echo "W4REPRO-DONE $(date -u +%H:%M:%S)"

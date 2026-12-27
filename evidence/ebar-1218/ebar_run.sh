#!/bin/bash
# ERROR-BAR session (cloudy 12-18 order): ONE continuous session, no code,
# no interleaved GPU work. (A) second battery round on the same wheel
# d0af30e (back-to-back with round 1, the 12-17 23:48Z run; the gap +
# the intervening A/B + W2/W3 probes + W4 repros are named in the record).
# (B) llama31 three-arm: the fa1459c 11:49 build x2 next to the d0af30e
# pair (the 12-17 11:58 battery's wheel, md5 baf2d5d73d531e4a6a4ea96d4aaa8fc3).
# (C) streams fix-vs-old: the w1val 4 faces (llama32, mistral, phi4,
# qwen35) x both rungs on fa1459c, diffed against the d0af30e battery
# streams (banked). The d0af30e wheel is restored at exit.
set -u
VENV=$HOME/.venvs/mlx-rocm/bin/python
UV=$HOME/.local/bin/uv
WHL_FA=$HOME/.cache/uv/sdists-v11/path/4b26a2181cdae033/rIqmJKZjGlNt-7xZ/mlx-0.32.3.dev20261217+fa1459ca-cp314-cp314-linux_x86_64.whl
WHL_D0=$HOME/.cache/uv/sdists-v11/path/4b26a2181cdae033/YArrvMEsbBWw6OcG/mlx-0.32.3.dev20261217+d0af30e4-cp314-cp314-linux_x86_64.whl
mkdir -p /tmp/ebar
cd $HOME/mlx-rocm
echo "EBAR-START $(date -u +%H:%M:%S)"
$VENV -c "import importlib.metadata as m; print('EBAR-WHEEL', m.version('mlx'))"
md5sum $WHL_FA $WHL_D0 | sed 's|$HOME/.cache/uv/sdists-v11/path/4b26a2181cdae033/||' >> /tmp/ebar/wheel-md5.txt

# (A) second battery round, d0af30e, the battery driver with the out dir
# swapped (a copy of the measurement script, no engine/harness change)
sed 's|/tmp/w1bat|/tmp/ebar|g' /tmp/w1bat/w1bat_driver.py > /tmp/ebar/ebar_driver.py
FACES="llama32-3b:mlx-community/Llama-3.2-3B-Instruct-4bit
phi4-mini:models/Phi-4-mini-instruct-q8full
mistral-7b:mlx-community/Mistral-7B-Instruct-v0.3-4bit
llama31-8b:mlx-community/Llama-3.1-8B-Instruct-4bit
gemma-4-e4b:models/gemma-4-e4b-it-4bit
qwen35-4b:models/Qwen3.5-4B-4bit
nemotron-e4b:models/Nemotron-3.5-Bolt-E4B-4bit"
echo "$FACES" | while IFS=: read -r id src; do
  echo "EBAR-RUN $id $(date -u +%H:%M:%S)"
  $VENV /tmp/ebar/ebar_driver.py "$id" "$src" > /tmp/ebar/${id}.log 2>&1
  echo "EBAR-RUN-RC $id rc=$?"
done
echo "EBAR-A-DONE $(date -u +%H:%M:%S)"

# (B) llama31 three-arm: the fa1459c 11:49 build x2 (the wheel swap is
# the no-code part)
$UV pip install --python $VENV --force-reinstall $WHL_FA
$VENV -c "import importlib.metadata as m; print('EBAR-WHEEL-FA', m.version('mlx'))"
for i in 1 2; do
  echo "EBAR-FA-LLAMA31-$i $(date -u +%H:%M:%S)"
  $VENV /tmp/ebar/ebar_driver.py llama31-8b mlx-community/Llama-3.1-8B-Instruct-4bit > /tmp/ebar/fa-llama31-$i.log 2>&1
  echo "EBAR-FA-LLAMA31-$i rc=$?"
done

# (C) streams fix-vs-old: the w1val 4 faces x both rungs, still on fa1459c
for pair in "llama32-3b:mlx-community/Llama-3.2-3B-Instruct-4bit" \
            "mistral-7b:mlx-community/Mistral-7B-Instruct-v0.3-4bit" \
            "phi4-mini:models/Phi-4-mini-instruct-q8full" \
            "qwen35-4b:models/Qwen3.5-4B-4bit"; do
  id=${pair%%:*}; src=${pair#*:}
  echo "EBAR-STREAMS $id $(date -u +%H:%M:%S)"
  $VENV /tmp/ebar/ebar_streams.py "$id" "$src" > /tmp/ebar/streams-$id.log 2>&1
  echo "EBAR-STREAMS-RC $id rc=$?"
done
echo "EBAR-C-DONE $(date -u +%H:%M:%S)"

# restore the d0af30e working wheel (leave the box in the working state)
$UV pip install --python $VENV --force-reinstall $WHL_D0
$VENV -c "import importlib.metadata as m; print('EBAR-WHEEL-RESTORED', m.version('mlx'))"
echo "EBAR-DONE $(date -u +%H:%M:%S)"

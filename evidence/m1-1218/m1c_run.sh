#!/bin/bash
# M1 continuation (12-18): the original m1_run.sh launcher died at ~06:41:46Z
# (SIGHUP class: it ran in a foreground ssh session that was aborted; no OOM,
# no journal kill) after 4/20 runs (mistral rounds 1-2, both arms). This
# continuation runs the remaining 16 runs with the SAME naming + rotation
# parity (odd rounds base-first, even rounds g3-first) + the M2 pos fields,
# so the full M1 dataset = 4 + 16 = 20 runs, the round accounting intact.
set -u
BVENV=${BVENV-$HOME/.venvs/mlx-rocm-c2b/bin/python}
G3VENV=${G3VENV-$HOME/.venvs/mlx-rocm-c2/bin/python}
DRIVER=${DRIVER-/tmp/a2/work/harness/battery_driver.py}
OUT=${OUT-/tmp/m1}
[ -n "$BVENV" ] || { echo "M1C-ABORT BVENV empty"; exit 1; }
[ -n "$G3VENV" ] || { echo "M1C-ABORT G3VENV empty"; exit 1; }
[ -n "$DRIVER" ] || { echo "M1C-ABORT DRIVER empty"; exit 1; }
[ -n "$OUT" ] || { echo "M1C-ABORT OUT empty"; exit 1; }
mkdir -p "$OUT"
cd /tmp/a2/work
echo "M1C-START $(date -u +%H:%M:%S) driver_md5=$(md5sum "$DRIVER" | cut -d" " -f1)"
echo "M1C-NOTE original launcher died at ~06:41:46Z (the foreground ssh session abort; the 4 completed runs: mistral rounds 1-2 both arms)"
run_arm() { # $1=face $2=round $3=arm
  face=$1; k=$2; arm=$3
  if [ "$arm" = "base" ]; then ENVV=$BVENV; else ENVV=$G3VENV; fi
  src=""
  case $face in
    mistral-7b) src="mlx-community/Mistral-7B-Instruct-v0.3-4bit";;
    llama31-8b) src="mlx-community/Llama-3.1-8B-Instruct-4bit";;
  esac
  if [ $((k % 2)) -eq 1 ]; then pos=1; else pos=2; fi
  if [ "$arm" = "base" ] && [ $pos = 1 ]; then pos=1; elif [ "$arm" = "g3" ] && [ $pos = 1 ]; then pos=1; fi
  # the pos is set by the round parity: odd rounds base-first (base pos1, g3 pos2), even rounds g3-first (g3 pos1, base pos2)
  if [ $((k % 2)) -eq 1 ]; then [ "$arm" = "base" ] && pos=1 || pos=2; else [ "$arm" = "g3" ] && pos=1 || pos=2; fi
  echo "M1-FACE-$face round=$k arm=$arm pos=$pos $(date -u +%H:%M:%S)"
  "$ENVV" "$DRIVER" "$face" "$src" "$OUT" "m1-$face-$k-$arm" > "$OUT/m1-$face-$k-$arm.log" 2>&1
  echo "M1-RC $face-$k-$arm rc=$?"
}
for k in 3 4 5; do
  run_arm mistral-7b $k $([ $((k % 2)) -eq 1 ] && echo base || echo g3)
  run_arm mistral-7b $k $([ $((k % 2)) -eq 1 ] && echo g3 || echo base)
done
for k in 1 2 3 4 5; do
  run_arm llama31-8b $k $([ $((k % 2)) -eq 1 ] && echo base || echo g3)
  run_arm llama31-8b $k $([ $((k % 2)) -eq 1 ] && echo g3 || echo base)
done
echo "M1C-DONE $(date -u +%H:%M:%S)"

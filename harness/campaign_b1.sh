#!/bin/bash
# B1 (re-sequenced, cloudy 12-18): a single 7-face PAIRED CAMPAIGN (an
# instance of the B2 control, harness/campaign.sh). Test arm = the G3 build
# (3692be56), base arm = d0af30e (the 38d408df rebuild, zero source diff),
# interleaved per face, back-to-back. Order: the 3 blocked faces first
# (llama32, mistral, phi4 - the rule call after ~6 runs), then llama31 (the
# gain line, its paired number in the same session as the control), then
# qwen35, gemma, nemotron. Per face: the paired gap (test vs the in-session
# base), each arm vs the frozen anchor (the op-line denominator), the rule
# call.
#
# DURABLE IN THE REPO (harness/campaign_b1.sh), written with the write tool
# (no shell expansion) - the 04:18Z incident: an unquoted heredoc expanded
# every variable at write time, so the staged launcher was dead on arrival
# and its guard launders a pass (TMD5 == BMD5 == the empty-input digest,
# [ "" != "" ] that can never fire, "B1-DRIVER-IDENTICAL" printed
# unconditionally). The variable references below are intact by
# construction; the pre-flight (bash -n + DRY=1) proves it.
#
# TRIPWIRES (cloudy 12-18): set -euo pipefail; abort if any of
# OUT/TVENV/TDRIVER/BVENV/BDRIVER is empty; abort if either driver md5 is
# empty or equals the empty-input canary (a missing/empty driver path);
# abort on a real driver mismatch (condition 1); abort if a computed log
# path falls outside OUT.
#
# DRY mode (no GPU): DRY=1 runs the pre-flight - the tripwires + a
# logpath-guard self-test + the first 12 resolved run lines (real paths and
# digests visible, not labels) - then exits 0.
set -euo pipefail

# the empty-input md5 canary (a guard that matches this value on a driver
# path is comparing empty strings - a pass launderer; the value is named).
# NOTE: the true md5 of empty input is d41d8cd98f00b204e9800998ecf8427e
# (32 hex chars, verified on the box 12-18: md5sum of an empty file); the
# 31-char value quoted in the ruling (and my first draft) is off by one
# char - the canary check would have been dead on it (the deliberate bad
# case caught it: it aborted with "mismatch", not "canary").
EMPTY_MD5="d41d8cd98f00b204e9800998ecf8427e"

# overridable for the tripwire self-tests; the defaults are the real paths.
# NOTE: ${VAR-} (dash, not colon-dash) on purpose: a SET-BUT-EMPTY env
# override must stay empty (the tripwire below catches it), not be silently
# replaced by the default - the 04:20Z incident: with :- the empty-OUT bad
# case expanded to the default and ran the full campaign (and double-booked
# the GPU against A1; all 14 runs rc=1, one segfault, A1's data intact).
OUT=${OUT-/tmp/b1}
TVENV=${TVENV-/home/andryo/.venvs/mlx-rocm-g3/bin/python}
TDRIVER=${TDRIVER-/tmp/g3/work/harness/battery_driver.py}
BVENV=${BVENV-/home/andryo/.venvs/mlx-rocm/bin/python}
BDRIVER=${BDRIVER-/home/andryo/mlx-rocm/harness/battery_driver.py}

# tripwire 1: no empty variable (a mangled write leaves these empty).
for v in OUT TVENV TDRIVER BVENV BDRIVER; do
  if [ -z "${!v}" ]; then
    echo "B1-ABORT empty variable: $v" >&2
    exit 1
  fi
done

# tripwire 2: the driver md5s (a missing path gives empty; an empty file
# gives the canary - both are a pass launderer).
TMD5=$(md5sum "$TDRIVER" 2>/dev/null | cut -d' ' -f1 || true)
BMD5=$(md5sum "$BDRIVER" 2>/dev/null | cut -d' ' -f1 || true)
if [ -z "$TMD5" ] || [ -z "$BMD5" ]; then
  echo "B1-ABORT a driver produced no md5 (a missing path): TMD5='$TMD5' BMD5='$BMD5'" >&2
  exit 1
fi
if [ "$TMD5" = "$EMPTY_MD5" ] || [ "$BMD5" = "$EMPTY_MD5" ]; then
  echo "B1-ABORT a driver md5 is the empty-input canary: TMD5=$TMD5 BMD5=$BMD5 (canary=$EMPTY_MD5)" >&2
  exit 1
fi
# condition 1: the test arm and the base arm run the SAME driver (only the
# venv may differ).
if [ "$TMD5" != "$BMD5" ]; then
  echo "B1-ABORT driver mismatch (condition 1): TDRIVER=$TDRIVER md5=$TMD5 vs BDRIVER=$BDRIVER md5=$BMD5" >&2
  exit 1
fi
echo "B1-DRIVER-IDENTICAL TDRIVER=$TDRIVER BDRIVER=$BDRIVER md5=$TMD5"

# tripwire 3: a computed log path must fall inside OUT.
logpath_ok() {
  [ -n "$OUT" ] || return 1
  case "$1" in
    "$OUT"/*) return 0 ;;
    *) return 1 ;;
  esac
}

# the gauntlet face set + model_src (the w1bat-1218 order, the 3 blocked
# faces first, then the gain line, then the rest).
FACES=(
  "llama32-3b mlx-community/Llama-3.2-3B-Instruct-4bit"
  "mistral-7b mlx-community/Mistral-7B-Instruct-v0.3-4bit"
  "phi4-mini models/Phi-4-mini-instruct-q8full"
  "llama31-8b mlx-community/Llama-3.1-8B-Instruct-4bit"
  "qwen35-4b models/Qwen3.5-4B-4bit"
  "gemma-4-e4b models/gemma-4-e4b-it-4bit"
  "nemotron-e4b models/Nemotron-3.5-Bolt-E4B-4bit"
)

# DRY mode (no GPU): the pre-flight. The tripwires already ran above (they
# are not gated on DRY). The logpath-guard self-test shows the guard
# FAILING on a bad path before it is trusted to pass (the 12-18 rule).
if [ "${DRY:-0}" = "1" ]; then
  echo "B1-DRY pre-flight (no GPU): resolved paths + digests"
  echo "  OUT=$OUT"
  echo "  TVENV=$TVENV"
  echo "  TDRIVER=$TDRIVER (md5=$TMD5)"
  echo "  BVENV=$BVENV"
  echo "  BDRIVER=$BDRIVER (md5=$BMD5)"
  echo "  canary=$EMPTY_MD5"
  # the logpath-guard self-test (a deliberate bad case: an outside-OUT path
  # must be rejected).
  if logpath_ok "$OUT/selftest.log"; then
    echo "  guard: inside-OUT path accepted (correct)"
  else
    echo "  guard: FAIL - inside-OUT path rejected (wrong)" >&2
    exit 1
  fi
  if logpath_ok "/tmp/elsewhere.log"; then
    echo "  guard: FAIL - outside-OUT path accepted (a pass launderer)" >&2
    exit 1
  else
    echo "  guard: outside-OUT path rejected (correct)"
  fi
  # the first 12 resolved run lines (real paths, not labels).
  n=0
  for spec in "${FACES[@]}"; do
    face=${spec%% *}; src=${spec#* }
    for arm in test base; do
      if [ "$arm" = "test" ]; then
        VENV=$TVENV; DRV=$TDRIVER; TAG="b1-$face-test"
      else
        VENV=$BVENV; DRV=$BDRIVER; TAG="b1-$face-base"
      fi
      LOG="$OUT/$TAG.log"
      if ! logpath_ok "$LOG"; then
        echo "B1-ABORT log path outside OUT: $LOG" >&2
        exit 1
      fi
      if [ "$n" -lt 12 ]; then
        echo "  RUN[$n] $VENV $DRV $face $src $OUT $TAG > $LOG 2>&1"
      fi
      n=$((n + 1))
    done
  done
  echo "B1-DRY total runs: $n (the first 12 echoed)"
  exit 0
fi

# the real campaign (GPU, single holder).
mkdir -p "$OUT"
echo "B1-START $(date -u +%H:%M:%S)"
"$TVENV" -c "import importlib.metadata as m; print('B1-TEST-WHEEL', m.version('mlx'))"
"$BVENV" -c "import importlib.metadata as m; print('B1-BASE-WHEEL', m.version('mlx'))"
for spec in "${FACES[@]}"; do
  face=${spec%% *}; src=${spec#* }
  echo "B1-FACE-$face test $(date -u +%H:%M:%S)"
  LOG="$OUT/b1-$face-test.log"
  logpath_ok "$LOG" || { echo "B1-ABORT log path outside OUT: $LOG" >&2; exit 1; }
  rc=0
  "$TVENV" "$TDRIVER" "$face" "$src" "$OUT" "b1-$face-test" > "$LOG" 2>&1 || rc=$?
  echo "B1-FACE-RC $face-test rc=$rc"
  echo "B1-FACE-$face base $(date -u +%H:%M:%S)"
  LOG="$OUT/b1-$face-base.log"
  logpath_ok "$LOG" || { echo "B1-ABORT log path outside OUT: $LOG" >&2; exit 1; }
  rc=0
  "$BVENV" "$BDRIVER" "$face" "$src" "$OUT" "b1-$face-base" > "$LOG" 2>&1 || rc=$?
  echo "B1-FACE-RC $face-base rc=$rc"
done
echo "B1-DONE $(date -u +%H:%M:%S)"

#!/bin/bash
set -u
OUT=${R454_G9_OUT:-/var/tmp/r454-g9-output}
TOOLS=${R454_G9_TOOLS:-/var/tmp/r454-g9-tools}
PROBE=$TOOLS/r454_g9_probe.py
ANALYZE=$TOOLS/r454_g9_analyze.py
CLI=$HOME/llama.cpp/build-rocm/bin/llama-cli
GGUF=$HOME/.cache/huggingface/hub/models--unsloth--Phi-4-mini-instruct-GGUF/snapshots/78eb92a46fc37e6b524df991ed9aca9bc6aa7b80/Phi-4-mini-instruct.Q8_0.gguf
PROMPT_TEXT=/var/tmp/r446-main/harness/battery/identity_prompt.txt
EXPECTED_GGUF=638ab78d9a60d636c768b0f0dbf9dcf7
EXPECTED_PROMPT=d28eebdebd0506d676e1eda51a4d2638e4ec5769f18eb9fac5ac7199a1a0dbbc
if [ -e "$OUT" ] && [ -n "$(ls -A "$OUT" 2>/dev/null)" ]; then echo 'GATE9-ABORT output exists'; exit 2; fi
mkdir -p "$OUT"
: >"$OUT/session.log"
exec 9>>/var/tmp/gpu.lock.1
if ! flock -n 9; then echo 'GATE9-ABORT gpu lock held' | tee -a "$OUT/session.log"; exit 4; fi
printf '%s\n' 'r454-gate9-ruling-4522' >&9
ulimit -c 0
export TMPDIR=/var/tmp HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 ROCR_VISIBLE_DEVICES=0
export R454_G9_OUT="$OUT" R454_G9_START_BOUND=55
abort() {
  printf 'GATE9_ABORT reason=%s\n' "$1" | tee -a "$OUT/session.log"
  python3 - "$OUT" "$1" <<'PY'
import json,sys
from pathlib import Path
out=Path(sys.argv[1]); reason=sys.argv[2]
(out/'start1.json').write_text(json.dumps({'start':1,'status':reason,'timed_start':False,'verdict':'ABORT_NO_REFERENCE_BUILD'},indent=2,sort_keys=True)+'\n')
for index,status in ((2,'NOT_RUN'),(3,'NOT_RUN')):
    (out/f'start{index}.json').write_text(json.dumps({'start':index,'status':status,'timed_start':False,'reason':reason},indent=2,sort_keys=True)+'\n')
PY
  python3 "$ANALYZE" "$OUT" >>"$OUT/session.log" 2>&1 || true
  exit 5
}
[ -x "$CLI" ] || abort CLI_MISSING
[ -e "$GGUF" ] || abort GGUF_MISSING
[ -f "$PROMPT_TEXT" ] || abort PROMPT_MISSING
version=$("$CLI" --version 2>&1 | head -2)
case "$version" in *f10ff3b*) ;; *) abort REFERENCE_BUILD_MISMATCH;; esac
model_md5=$(md5sum "$GGUF" | cut -d' ' -f1)
model_size=$(stat -L -c '%s' "$GGUF")
prompt_sha=$(sha256sum "$PROMPT_TEXT" | cut -d' ' -f1)
[ "$model_md5" = "$EXPECTED_GGUF" ] || abort MODEL_MD5_MISMATCH
[ "$prompt_sha" = "$EXPECTED_PROMPT" ] || abort PROMPT_SHA_MISMATCH
prompt_value=$(cat "$PROMPT_TEXT")
{
  printf 'CLI=%s\nGGUF=%s\nPROMPT_TEXT=%s\nPROMPT_SHA256=%s\nMODEL_SIZE_BYTES=%s\nMODEL_MD5=%s\nVERSION=%s\nCOMMAND=' "$CLI" "$GGUF" "$PROMPT_TEXT" "$prompt_sha" "$model_size" "$model_md5" "$version"
  printf '%q ' "$CLI" -m "$GGUF" -p "$prompt_value" -n 512 --temp 0 -ngl 99 -t 8 -v
  printf '\n'
} >"$OUT/command.txt"
"$CLI" --help >"$OUT/cli-help.txt" 2>&1
{
  printf 'GATE9_PREFLIGHT cli=%s gguf=%s model_size_bytes=%s model_md5=%s prompt_sha256=%s\n' "$CLI" "$GGUF" "$model_size" "$model_md5" "$prompt_sha"
  printf 'GATE9_VERSION %s\n' "$version"
  cat "$OUT/command.txt"
} >>"$OUT/session.log"
printf 'GATE9_START iso=%s session_bound=120 starts=3 kill_tolerance=0.02 expected_tok_s=111.7\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" | tee -a "$OUT/session.log"
run_rc=0
stop=0
run_start() {
  index=$1
  printf 'GATE9_START_%s iso=%s bound_s=55\n' "$index" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" | tee -a "$OUT/session.log"
  python3 "$PROBE" "$index" "$CLI" "$GGUF" "$PROMPT_TEXT" >>"$OUT/session.log" 2>&1
  rc=$?
  printf 'GATE9_DONE_%s iso=%s rc=%s\n' "$index" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$rc" | tee -a "$OUT/session.log"
  if [ "$rc" -ne 0 ]; then run_rc=1; stop=1; fi
  return "$rc"
}
write_start3() {
  status=$1; reason=$2
  python3 - "$OUT" "$status" "$reason" <<'PY'
import json,sys
from pathlib import Path
out=Path(sys.argv[1]); status=sys.argv[2]; reason=sys.argv[3]
(out/'start3.json').write_text(json.dumps({'start':3,'status':status,'timed_start':False,'reason':reason,'help_log':'cli-help.txt'},indent=2,sort_keys=True)+'\n')
PY
}
run_start 1 || true
if [ "$stop" -eq 0 ]; then
  verdict=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1])).get("verdict", ""))' "$OUT/start1.json")
  if [ "$verdict" != MATCH ]; then
    stop=1
    write_start3 NOT_RUN PROBE_NOT_MATCHED
  else
    run_start 2 || true
    if [ "$stop" -eq 0 ]; then write_start3 NO_SAMPLING_SPLIT_AVAILABLE NO_DEDICATED_SAMPLING_SPLIT_IN_CLI_HELP; else write_start3 NOT_RUN START_2_FAILED; fi
  fi
else
  write_start3 NOT_RUN START_1_FAILED
fi
if [ ! -f "$OUT/start3.json" ]; then write_start3 NOT_RUN RUNNER_STOP; fi
analysis_rc=1
python3 "$ANALYZE" "$OUT" >>"$OUT/session.log" 2>&1
analysis_rc=$?
result_files=$(find "$OUT" -maxdepth 1 -type f -name 'start*.json' | wc -l)
printf 'GATE9_DONE iso=%s rc=%s result_files=%s analysis_rc=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$run_rc" "$result_files" "$analysis_rc" | tee -a "$OUT/session.log"
if [ "$run_rc" -ne 0 ] || [ "$analysis_rc" -ne 0 ]; then exit 1; fi
exit 0

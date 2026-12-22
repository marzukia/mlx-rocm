#!/bin/bash
set -u
root=/var/tmp/r198-ruling4298-baseline
if test -e "$root"; then
  echo "baseline_root_exists=$root"
  exit 4
fi
prov=/var/tmp/r198-ruling4298-full-provenance.env
if ! test -f "$prov"; then
  echo 'missing_full_build_provenance'
  exit 5
fi
build_rc=$(sed -n 's/^build_rc=//p' "$prov")
wheel=$(sed -n 's/^libmlx_so_md5=//p' "$prov")
if test "$build_rc" != 0 || test -z "$wheel" || test "$wheel" = NOT_PRODUCED; then
  echo "full_build_not_verified rc=$build_rc md5=$wheel"
  exit 6
fi
mkdir -p "$root/results" "$root/logs"
export HOME=/var/tmp TMPDIR=/var/tmp PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 ROCR_VISIBLE_DEVICES=0
export PYTHONPATH=/var/tmp/r198-lane/python:/home/operator/.venvs/mlx-rocm-p13/lib/python3.14/site-packages
export R179_REPO=/var/tmp/r198-lane R179_EXPECTED_SO_MD5="$wheel"
export R179_OUTPUT_REFERENCE=/var/tmp/r184a-lane/evidence/p13-1218/r179-20261222/reference/graded-phi4-unprofiled.json
export R179_LABEL=00-baseline-control MLX_ROCM_QMM_PATH_TRACE=1 MLX_ROCM_RETILE_ATTENTION=0 R179_FLAG_ON=0 MLX_ROCM_DEQUANT_F32_PIN=0
unset MLX_ROCM_CHUNKED_REDUCTION FA_PROFILE
start=$(date -u +%Y-%m-%dT%H:%M:%SZ)
start_epoch=$(date +%s)
flock /home/operator/gpu.lock.1 timeout 60 /home/operator/.venvs/mlx-rocm-p13/bin/python /var/tmp/r198-lane/evidence/p13-1218/r198-k8192-candidate/scripts/r198_score_probe_live.py /home/operator/models/Phi-4-mini-instruct-q8full "$root/results/00-baseline-control.json" > "$root/logs/00-baseline-control.log" 2>&1
rc=$?
done=$(date -u +%Y-%m-%dT%H:%M:%SZ)
done_epoch=$(date +%s)
printf 'start_iso=%s\ndone_iso=%s\nelapsed_s=%s\nrc=%s\nwheel_md5=%s\nrun_form=UNPROFILED_BASELINE_CONTROL\n' "$start" "$done" "$((done_epoch-start_epoch))" "$rc" "$wheel" > "$root/results/00-baseline-control.env"
WHEEL="$wheel" ROOT="$root" python3 - <<'PY'
import json, os
from pathlib import Path
root=Path(os.environ['ROOT'])
result=json.loads((root/'results/00-baseline-control.json').read_text())
reference=json.loads(Path('/var/tmp/r184a-lane/evidence/p13-1218/r179-20261222/reference/graded-phi4-unprofiled.json').read_text())
baseline=reference['output_gate']['logits_sha256']
control=result['output_gate']['logits_sha256']
comparison={'status':'MATCH' if control==baseline else 'MISMATCH','match':control==baseline,'baseline_sha256':baseline,'control_sha256':control,'wheel_md5':os.environ['WHEEL'],'source_head':'e8f221fb61ab4b31affb515e19ada6f30856de57','run_form':'UNPROFILED_BASELINE_CONTROL','reference':str(reference)}
(root/'results/baseline-comparison.json').write_text(json.dumps(comparison,indent=2,sort_keys=True)+'\n')
print(json.dumps(comparison,sort_keys=True))
PY
exit "$rc"

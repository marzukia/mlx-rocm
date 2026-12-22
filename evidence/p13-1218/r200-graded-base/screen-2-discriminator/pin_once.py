import json
import os
import sys
from pathlib import Path

root = Path('/var/tmp/r200-pin-discriminator')
root.mkdir(parents=True, exist_ok=True)
out = root / 'results/pin.json'
out.parent.mkdir(parents=True, exist_ok=True)
os.environ.update({
    'R179_REPO': '/var/tmp/r200-lane',
    'R179_EXPECTED_SO_MD5': '637ff91e27b1ed966bec41335bd6e674',
    'R179_OUTPUT_REFERENCE': '/var/tmp/r184a-lane/evidence/p13-1218/r179-20261222/reference/graded-phi4-unprofiled.json',
    'R179_LABEL': 'pin-discriminator',
    'PYTHONPATH': '/home/operator/r72-pr-target-20261221:/home/operator/.venvs/mlx-rocm-p13/lib/python3.14/site-packages',
    'MLX_ROCM_QMM_PATH_TRACE': '1',
    'MLX_ROCM_RETILE_ATTENTION': '0',
    'R179_FLAG_ON': '0',
    'MLX_ROCM_DEQUANT_F32_PIN': '0',
    'TMPDIR': '/var/tmp',
    'ROCR_VISIBLE_DEVICES': '0',
    'HF_HUB_OFFLINE': '1',
    'TRANSFORMERS_OFFLINE': '1',
    'PYTHONDONTWRITEBYTECODE': '1',
    'PYTHONUNBUFFERED': '1',
})
os.environ.pop('MLX_ROCM_CHUNKED_REDUCTION', None)
sys.path.insert(0, '/var/tmp/r200-lane/evidence/p13-1218/r200-graded-base/scripts')
import r200_probe as probe
real_range = range
probe.range = lambda n: real_range(1 if n == 5 else n)
sys.argv = ['r200_probe.py', '/home/operator/models/Phi-4-mini-instruct-q8full', str(out)]
rc = probe.main()
data = json.loads(out.read_text())
gate = data['output_gate']
print('PIN_PROBE_RC=' + str(rc))
print('PIN_JOB_FORM=' + str(data.get('job_form')))
print('PIN_STREAM=' + str(gate.get('stream_sha')))
print('PIN_TOKENS=' + json.dumps(gate.get('generated_token_ids')))
print('PIN_LOGITS=' + str(gate.get('logits_sha256')))
print('PIN_WHEEL_MD5=' + str(data.get('wheel_so_md5')))

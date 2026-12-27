#!/usr/bin/env python3
import hashlib
import importlib.metadata
import json
import os
import sys
from pathlib import Path

import mlx.core as mx

so = Path(mx.__file__).resolve().parent / 'lib' / 'libmlx.so'
flag = b'MLX_ROCM_QMM_FUSED_UNPACK'
record = {
    'status': 'IMPORT_CHECK_PASS',
    'venv_path': sys.executable,
    'wheel_version': importlib.metadata.version('mlx'),
    'core_so_path': str(so),
    'core_so_md5': hashlib.md5(so.read_bytes()).hexdigest(),
    'flag_env': os.environ.get('MLX_ROCM_QMM_FUSED_UNPACK', '<ABSENT>'),
    'flag_string_count_in_installed_core': so.read_bytes().count(flag),
    'imported_mlx_path': str(Path(mx.__file__).resolve()),
}
print('R153-INSTALLED-CHECK ' + json.dumps(record, sort_keys=True), flush=True)

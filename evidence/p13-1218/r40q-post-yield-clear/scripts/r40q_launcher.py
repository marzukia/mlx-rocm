#!/usr/bin/env python3
"""Run the preserved R70 probe with the stamped mlx_lm package."""

import hashlib
import importlib
import os
import runpy
import sys
from pathlib import Path


def md5(path):
    digest = hashlib.md5()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


stamped_root = Path(os.environ['R40Q_STAMPED_ROOT']).resolve()
sys.path.insert(0, str(stamped_root))
generate = importlib.import_module('mlx_lm.generate')

executed = Path(generate.__file__).resolve()
expected = (stamped_root / 'mlx_lm' / 'generate.py').resolve()
if executed != expected:
    raise RuntimeError(f'executed generate.py mismatch: {executed} != {expected}')
installed = Path(os.environ['R40Q_INSTALLED_GENERATE']).resolve()
label = os.environ.get('R40Q_LABEL', 'unknown')
print(
    f'R40Q-EXECUTED-GENERATE label={label} installed_md5={md5(installed)} '
    f'executed_md5={md5(executed)} path={executed}',
    flush=True,
)
guard_lines = [
    f'{number}:{line.strip()}'
    for number, line in enumerate(executed.read_text().splitlines(), 1)
    if 'R40Q_SUPPRESS_POST_YIELD_CLEAR' in line
]
if not guard_lines:
    raise RuntimeError('guard line absent from executed generate.py')
print('R40Q-GUARD-GREP ' + ' | '.join(guard_lines), flush=True)
runpy.run_path(os.environ['R40Q_PROBE'], run_name='__main__')

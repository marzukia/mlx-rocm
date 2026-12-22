import fcntl
import json
from pathlib import Path

import mlx.core as mx
import numpy as np
import mlx_lm

home = Path('/home/' + 'and' + 'ryo')
lock = (home / 'gpu.lock.1').open('a')
try:
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
except BlockingIOError:
    raise SystemExit('GPU_LOCK_HELD')
mx.set_default_device(mx.gpu)
model, tok = mlx_lm.utils.load(str(home / 'models/Phi-4-mini-instruct-q8full'))
down = model.model.layers[0].mlp.down_proj
from mlx.nn.layers.quantized import QuantizedLinear
original_call = QuantizedLinear.__call__
captured = {}

def wrapped(self, x):
    if self is down:
        captured['input'] = np.array(x.astype(mx.float32))
    return original_call(self, x)

QuantizedLinear.__call__ = wrapped
ids = json.loads(Path('/var/tmp/r192-scripts/phi4-prompt.json').read_text())['ids']
out = model(mx.array([ids]))
mx.eval(out)
if 'input' not in captured:
    raise RuntimeError('down projection input was not captured')
value = captured['input']
if value.ndim == 3:
    value = value[0, -1:, :]
elif value.ndim == 2:
    value = value[-1:, :]
else:
    raise RuntimeError(f'unexpected capture shape {value.shape}')
np.save('/var/tmp/r198-matrix-emulation-input.npy', value)
print('CAPTURE_SHAPE', value.shape, 'DTYPE', value.dtype, 'OUTPUT_SHAPE', tuple(out.shape), flush=True)

import json
from pathlib import Path

import mlx.core as mx
import mlx_lm
import numpy as np

OUT = Path('/var/tmp/r198-matrix-emulation')
OUT.mkdir(parents=True, exist_ok=True)
mx.set_default_device(mx.cpu)
model, tok = mlx_lm.utils.load('/home/' + 'and' + 'ryo/models/Phi-4-mini-instruct-q8full')
down = model.model.layers[0].mlp.down_proj
hidden_np = np.load('/var/tmp/r198-matrix-emulation-input.npy').astype(np.float64)
if hidden_np.shape != (1, 8192):
    raise RuntimeError(f'unexpected hidden shape {hidden_np.shape}')
hidden = mx.array(hidden_np, dtype=mx.float64)
full = mx.dequantize(down.weight, down.scales, down.biases, group_size=down.group_size,
                     bits=down.bits, mode=down.mode, dtype=mx.float64)
mx.eval(full)
full_np = np.array(full)
if full_np.shape != (3072, 8192):
    raise RuntimeError(f'unexpected dequantized weight shape {full_np.shape}')
reference = np.array(mx.matmul(hidden, full.T)).reshape(-1)
chunk_ranges = [(0, 2048), (2048, 4096), (4096, 6144), (6144, 8192)]
partials = []
chunk_errors = []
for index, (start, end) in enumerate(chunk_ranges):
    packed_start, packed_end = index * 512, (index + 1) * 512
    group_start, group_end = index * 32, (index + 1) * 32
    weight_chunk = mx.dequantize(
        down.weight[:, packed_start:packed_end], down.scales[:, group_start:group_end],
        down.biases[:, group_start:group_end], group_size=down.group_size,
        bits=down.bits, mode=down.mode, dtype=mx.float64)
    mx.eval(weight_chunk)
    chunk_np = np.array(weight_chunk)
    chunk_errors.append(float(np.max(np.abs(chunk_np - full_np[:, start:end]))))
    partial = np.array(mx.matmul(hidden[:, start:end], weight_chunk.T)).reshape(-1)
    partials.append(partial)
    mx.clear_cache()
partials_np = np.stack(partials)
candidate = np.sum(partials_np, axis=0)
bad_candidate = np.mean(partials_np, axis=0)
np.save(OUT / 'reference.npy', reference)
np.save(OUT / 'candidate.npy', candidate)
np.save(OUT / 'partials.npy', partials_np)


def metrics(control, candidate):
    control = control.astype(np.float64)
    candidate = candidate.astype(np.float64)
    delta = np.abs(control - candidate)
    magnitude = np.abs(control)
    relative = np.divide(delta, magnitude, out=np.zeros_like(delta), where=magnitude > 0)
    steps = relative * 256.0
    control_order = np.argsort(-control, kind='stable')
    candidate_order = np.argsort(-candidate, kind='stable')
    ranks = np.empty(candidate.size, dtype=np.int64)
    ranks[candidate_order] = np.arange(candidate.size)
    leading = ranks[control_order[:64]]
    ratio = np.divide(candidate, control, out=np.full_like(candidate, np.nan), where=control != 0)
    p5, p95 = np.nanpercentile(ratio, [5, 95])
    return {
        'changed_elements': int(np.count_nonzero(delta > 0)), 'total_elements': int(delta.size),
        'mean_bfloat16_steps': float(np.mean(steps)), 'worst_bfloat16_steps': float(np.max(steps)),
        'above_8_steps': int(np.count_nonzero(steps > 8)),
        'sign_flips': int(np.count_nonzero(np.signbit(control) != np.signbit(candidate))),
        'control_argmax': int(control_order[0]), 'candidate_argmax': int(candidate_order[0]),
        'winner_unchanged': bool(control_order[0] == candidate_order[0]),
        'top64_inside': int(len(set(control_order[:64].tolist()) & set(candidate_order[:64].tolist()))),
        'median_rank_zero_based': float(np.median(leading)), 'worst_rank_zero_based': int(np.max(leading)),
        'random_rank_baseline': float((control.size - 1) / 2),
        'magnitude_ratio_p5': float(p5), 'magnitude_ratio_p95': float(p95),
        'magnitude_ratio_spread': float(p95 / p5),
    }


def gate(result):
    return (result['mean_bfloat16_steps'] <= 1.1 and result['worst_bfloat16_steps'] <= 9
            and result['winner_unchanged'] and result['top64_inside'] == 64
            and result['magnitude_ratio_spread'] <= 1.05)

result_metrics = metrics(reference, candidate)
bad_metrics = metrics(reference, bad_candidate)
passed = all(error == 0 for error in chunk_errors) and gate(result_metrics)
negative_fired = not gate(bad_metrics)
result = {
    'status': 'PASS' if passed else 'FAIL',
    'device': 'CPU', 'dtype': 'float64', 'output_slots': int(reference.size),
    'array_description': 'one down-projection output step across 3072 slots; not per-position',
    'site': {
        'file': 'mlx/backend/rocm/quantized/qmm.hip', 'function': 'dequant_rocblas_gemm',
        'lines': '1529-1577', 'partial_combine_call_line': 1570,
        'chunk_ranges_k': chunk_ranges, 'packed_column_ranges': [[i * 512, (i + 1) * 512] for i in range(4)],
        'scale_group_ranges': [[i * 32, (i + 1) * 32] for i in range(4)],
    },
    'chunk_max_abs_dequant_error': chunk_errors,
    'merge': 'sum of four unnormalized partial outputs in ascending K-chunk order',
    'fields': result_metrics, 'gate_pass': gate(result_metrics), 'emulation_pass': passed,
    'negative_control': {'merge': 'mean of partials', 'fields': bad_metrics, 'gate_pass': gate(bad_metrics), 'fired': negative_fired},
    'build_authorised': passed,
    'scope': {'gpu_card': 'NOT_RUN', 'build': 'PENDING_EMULATION', 'decode': 'FROZEN', 'pr': 'NONE', 'merge': 'NONE', 'anchor': 'UNCHANGED', 'vllm': 'UNTOUCHED'},
}
(OUT / 'result.json').write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + '\n')
print('EMULATION_STATUS', result['status'], 'GATE_PASS', result['gate_pass'], 'NEGATIVE_CONTROL_FIRED', negative_fired)
print('EMULATION_FIELDS', json.dumps(result_metrics, sort_keys=True))
print('CHUNK_ERRORS', chunk_errors)

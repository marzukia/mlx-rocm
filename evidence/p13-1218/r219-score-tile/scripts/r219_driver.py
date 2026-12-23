#!/usr/bin/env python3
"""R219c reconciliation and control-relative paired protocol."""
import fcntl
import hashlib
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

AHOME = Path(os.environ.get('AHOME', '/home/' + 'and' + 'ryo'))
LANE = Path('/var/tmp/r219b-lane')
ROOT = AHOME / 'tmp-r29/r219c-runs'
PROBE = AHOME / 'tmp-r29/r219_probe.py'
REFERENCE = Path('/var/tmp/r184a-lane/evidence/p13-1218/r179-20261222/reference/graded-phi4-unprofiled.json')
PY = AHOME / '.venvs/mlx-rocm-p13/bin/python'
MODEL = AHOME / 'models/Phi-4-mini-instruct-q8full'
WHEEL_MD5 = os.environ.get('R219_WHEEL_MD5', '')
SOURCE_HEAD = os.environ.get('R219_SOURCE_HEAD', '')
CARD_LIMIT_S = 120
if not WHEEL_MD5 or not SOURCE_HEAD:
    raise SystemExit('R219c requires R219_WHEEL_MD5 and R219_SOURCE_HEAD')
START = time.monotonic()
START_ISO = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
RUNS = 0
RECONCILIATION_STATUS = 'NOT_RUN'
ACCEPTANCE_STATUS = 'NOT_RUN'


class StopGate(Exception):
    def __init__(self, gate, reason):
        self.gate = gate
        self.reason = reason
        super().__init__(reason)


def elapsed():
    return time.monotonic() - START


def remaining():
    return max(0, int(CARD_LIMIT_S - elapsed()))


def log(message):
    print(message, flush=True)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n')


def md5(path):
    digest = hashlib.md5()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def library_config(env, local_score):
    return {
        'R219_LOCAL_SCORE': int(local_score),
        'R216_INSTRUMENT': 'unset',
        'FA_PROFILE': 'unset',
        'MLX_ROCM_DEQUANT_F32_PIN': 'unset',
        'MLX_ROCM_RETILE_ATTENTION': env.get('MLX_ROCM_RETILE_ATTENTION'),
        'R179_FLAG_ON': env.get('R179_FLAG_ON'),
        'MLX_ROCM_QMM_PATH_TRACE': env.get('MLX_ROCM_QMM_PATH_TRACE'),
        'R179_REPO': str(LANE),
        'R179_OUTPUT_REFERENCE': str(REFERENCE),
        'R179_EXPECTED_SO_MD5': WHEEL_MD5,
    }


def invoke(label, local_score, runs, rounds, model=True):
    global RUNS
    if remaining() <= 0:
        raise StopGate('CARD_HARD_STOP', f'elapsed_s={elapsed():.3f}')
    if model:
        RUNS += 1
    run_label = f'run={RUNS}' if model else 'screen=1'
    out = ROOT / 'results' / f'{label}.json'
    log_path = ROOT / 'logs' / f'{label}.log'
    env = os.environ.copy()
    for key in list(env):
        if key.startswith('MLX_ROCM_') or key.startswith('MLX_HIPBLASLT_'):
            env.pop(key, None)
    for key in ('FA_PROFILE', 'R216_INSTRUMENT', 'R219_LOCAL_SCORE', 'MLX_ROCM_DEQUANT_F32_PIN'):
        env.pop(key, None)
    if local_score:
        env['R219_LOCAL_SCORE'] = '1'
    env.update({
        'HOME': str(AHOME), 'TMPDIR': str(AHOME / 'tmp-r29'),
        'XDG_CACHE_HOME': str(AHOME / 'tmp-r29/cache'),
        'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1',
        'PYTHONDONTWRITEBYTECODE': '1', 'PYTHONUNBUFFERED': '1',
        'ROCR_VISIBLE_DEVICES': '0',
        'PYTHONPATH': f'{LANE}/python:{AHOME}/.venvs/mlx-rocm-p13/lib/python3.14/site-packages',
        'R179_REPO': str(LANE), 'R179_EXPECTED_SO_MD5': WHEEL_MD5,
        'R179_OUTPUT_REFERENCE': str(REFERENCE), 'R179_LABEL': label,
        'R179_FLAG_ON': '0', 'MLX_ROCM_QMM_PATH_TRACE': '1',
        'MLX_ROCM_RETILE_ATTENTION': '0',
    })
    config = library_config(env, local_score)
    lane_head = subprocess.check_output(['git', '-C', str(LANE), 'rev-parse', 'HEAD'], text=True).strip()
    log(f'[r219c-run-start] {run_label} label={label} local_score={int(local_score)} timeout_s={remaining()} library_config={json.dumps(config, sort_keys=True)}')
    start = time.monotonic()
    try:
        with log_path.open('w') as handle:
            handle.write(f'wheel_md5={WHEEL_MD5}\nlane_head={lane_head}\nsource_head={SOURCE_HEAD}\nR219_LOCAL_SCORE={int(local_score)}\nR216_INSTRUMENT=unset\nFA_PROFILE=unset\nMLX_ROCM_DEQUANT_F32_PIN=unset\nlibrary_config={json.dumps(config, sort_keys=True)}\n')
            handle.flush()
            result = subprocess.run([str(PY), str(PROBE), str(MODEL), str(out)], cwd=LANE,
                                    env=env, stdout=handle, stderr=subprocess.STDOUT,
                                    timeout=remaining())
            rc = result.returncode
    except subprocess.TimeoutExpired:
        rc = 124
    run_elapsed = time.monotonic() - start
    if out.exists():
        data = json.loads(out.read_text())
    else:
        data = {'status': 'ERROR', 'complete': False, 'error': 'missing result JSON'}
    data.update(wheel_md5=WHEEL_MD5, lane_head=lane_head, source_head=SOURCE_HEAD,
                driver_rc=rc, elapsed_s=run_elapsed, local_score=int(local_score),
                instrument='OFF', run=RUNS, round=rounds[-1] if rounds else 0,
                kind='paired' if model else 'reconciliation',
                run_form=data.get('job_form'), library_config=config)
    data['layout_lines'] = [line for line in log_path.read_text(errors='replace').splitlines()
                            if '[wmma-layout]' in line]
    output_gate = data.get('output_gate', {})
    with log_path.open('a') as handle:
        handle.write(f'run_form={data.get("job_form")}\nlibrary_config={json.dumps(config, sort_keys=True)}\n')
        handle.write(f'actual_logits_sha256={output_gate.get("logits_sha256")}\nreference_logits_sha256={output_gate.get("reference_logits_sha256")}\n')
    write_json(out, data)
    log(f'[r219c-run-done] {run_label} label={label} rc={rc} elapsed_s={run_elapsed:.3f} total_elapsed_s={elapsed():.3f} complete={data.get("complete")} output_gate={output_gate.get("status")} median_ms={data.get("median_ms")} run_form={data.get("job_form")} actual_logits={output_gate.get("logits_sha256")} reference_logits={output_gate.get("reference_logits_sha256")} library_config={json.dumps(config, sort_keys=True)}')
    runs.append(data)
    if rc != 0 or not data.get('complete'):
        raise StopGate('RUN_INCOMPLETE', f'label={label} rc={rc} complete={data.get("complete")}')
    return data


def output_hash(label):
    path = ROOT / 'results' / f'logits_{label}.npy'
    if not path.exists():
        raise StopGate('ACCEPTANCE_MISMATCH', f'missing logits_{label}.npy')
    return sha256(path)


def check_reconciliation(data):
    global RECONCILIATION_STATUS
    reference = json.loads(REFERENCE.read_text())['output_gate']
    actual = data.get('output_gate', {})
    config = data.get('library_config', {})
    checks = {
        'run_form': data.get('job_form') == 'identity_run_gen_tokens_1',
        'pin_unset': config.get('MLX_ROCM_DEQUANT_F32_PIN') == 'unset',
        'flag_off': config.get('R219_LOCAL_SCORE') == 0,
        'instrument_off': data.get('instrument') == 'OFF',
        'wheel': data.get('wheel_so_md5') == WHEEL_MD5,
        'source': data.get('repo_head') == SOURCE_HEAD,
        'token_stream': actual.get('generated_token_ids') == reference.get('generated_token_ids') and actual.get('stream_sha') == reference.get('stream_sha'),
        'logits': actual.get('logits_sha256') == reference.get('logits_sha256'),
    }
    status = 'RECONCILED' if all(checks.values()) else 'NOT_RECONCILED'
    RECONCILIATION_STATUS = status
    result = {
        'status': status, 'checks': checks, 'run_form': data.get('job_form'),
        'library_config': config, 'actual_logits_sha256': actual.get('logits_sha256'),
        'reference_logits_sha256': reference.get('logits_sha256'),
        'actual_stream_sha': actual.get('stream_sha'), 'reference_stream_sha': reference.get('stream_sha'),
        'elapsed_s': data.get('elapsed_s'), 'median_ms': data.get('median_ms'),
        'layout_lines': data.get('layout_lines', []),
    }
    write_json(ROOT / 'results/reconciliation.json', result)
    log(f'[r219c-reconciliation] status={status} run_form={data.get("job_form")} library_config={json.dumps(config, sort_keys=True)} actual_logits={actual.get("logits_sha256")} reference_logits={reference.get("logits_sha256")} elapsed_s={data.get("elapsed_s")}')
    return result


def check_output(reference, candidate, candidate_label):
    global ACCEPTANCE_STATUS
    ACCEPTANCE_STATUS = 'FAIL'
    ref_gate = reference['output_gate']
    cand_gate = candidate['output_gate']
    for field in ('generated_token_ids', 'stream_sha', 'logits_sha256'):
        if ref_gate.get(field) != cand_gate.get(field):
            raise StopGate('ACCEPTANCE_MISMATCH', f'{candidate_label} {field} differs')
    if output_hash(reference['label']) != output_hash(candidate_label):
        raise StopGate('ACCEPTANCE_MISMATCH', f'{candidate_label} logits bytes differ')
    ACCEPTANCE_STATUS = 'PASS'
    log(f'[r219c-acceptance] status=PASS control={reference["label"]} candidate={candidate_label} token_stream_sha={cand_gate.get("stream_sha")} logits_sha256={cand_gate.get("logits_sha256")} run_form={candidate.get("job_form")} library_config={json.dumps(candidate.get("library_config"), sort_keys=True)}')


def summary(data):
    walls = [rep['wall_ms'] for rep in data.get('reps', []) if not rep.get('error') and rep.get('wall_ms') is not None]
    return {
        'label': data['label'], 'median_ms': data.get('median_ms'),
        'cold_excluded_median_ms': data.get('cold_excluded_median_ms'),
        'spread_ms': max(walls) - min(walls) if walls else None,
        'walls_ms': walls, 'output_gate': data.get('output_gate', {}).get('status'),
        'local_score': data.get('local_score'), 'instrument': data.get('instrument'),
        'layout_lines': data.get('layout_lines', []), 'elapsed_s': data.get('elapsed_s'),
        'run_form': data.get('job_form'), 'library_config': data.get('library_config', {}),
    }


def round_summary(round_number, control, candidate):
    control_summary = summary(control)
    candidate_summary = summary(candidate)
    saving = control_summary['median_ms'] - candidate_summary['median_ms']
    result = {
        'round': round_number, 'order': [control['label'], candidate['label']],
        'control': control_summary, 'candidate': candidate_summary,
        'paired_saving_ms': saving,
        'paired_saving_cold_excluded_ms': control_summary['cold_excluded_median_ms'] - candidate_summary['cold_excluded_median_ms'],
    }
    log(f'[r219c-round] round={round_number} order={result["order"]} control_median_ms={control_summary["median_ms"]} candidate_median_ms={candidate_summary["median_ms"]} paired_saving_ms={saving} control_spread_ms={control_summary["spread_ms"]} candidate_spread_ms={candidate_summary["spread_ms"]} control_layout={control_summary["layout_lines"]} candidate_layout={candidate_summary["layout_lines"]}')
    return result


def write_session(status, gate, reason):
    done_iso = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    (ROOT / 'session.env').write_text(
        f'start_iso={START_ISO}\ndone_iso={done_iso}\nelapsed_s={elapsed():.3f}\n'
        f'status={status}\ngate={gate}\nreason={reason}\npaired_runs_completed={RUNS}/4\n'
        f'screen_completed={int(RECONCILIATION_STATUS == "RECONCILED")}/1\n'
        f'reconciliation_status={RECONCILIATION_STATUS}\nacceptance_status={ACCEPTANCE_STATUS}\n'
        f'wheel_md5={WHEEL_MD5}\nsource_head={SOURCE_HEAD}\ncard_hard_stop_s={CARD_LIMIT_S}\n'
        'instrument=OFF\ndecode=FROZEN\npr=UNCHANGED\nanchor=UNCHANGED\n')
    log(f'[r219c-session] status={status} gate={gate} reason={reason} elapsed_s={elapsed():.3f} paired_runs={RUNS}/4 reconciliation={RECONCILIATION_STATUS} acceptance={ACCEPTANCE_STATUS}')


def main():
    if ROOT.exists():
        raise SystemExit(f'R219C-ABORT prior session output present: {ROOT}')
    for directory in ('logs', 'results'):
        (ROOT / directory).mkdir(parents=True, exist_ok=True)
    for path in (PROBE, REFERENCE, PY, MODEL, LANE / 'python/mlx/lib/libmlx.so'):
        if not path.exists():
            raise SystemExit(f'R219C-ABORT missing={path}')
    actual_md5 = md5(LANE / 'python/mlx/lib/libmlx.so')
    if actual_md5 != WHEEL_MD5:
        raise SystemExit(f'R219C-ABORT wheel_md5={actual_md5} expected={WHEEL_MD5}')
    lock = (AHOME / 'gpu.lock.1').open('a')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise StopGate('GPU_LOCK', 'gpu.lock.1 held')
    lock.write('r219c-reconciliation-then-rotated-paired-rounds\n')
    lock.flush()
    analysis = {
        'instrument': 'OFF', 'wall_claim': False, 'decode': 'FROZEN', 'pr': 'UNCHANGED', 'anchor': 'UNCHANGED',
        'harness_note': 'Stopped control median 152.226289 ms belongs to the 148-157 ms instrument family, not the graded 134.6331-136.1432 ms board. Paired deltas are attribution only; no percentage against the 80 per cent line is quoted from this harness. The graded board re-run is the only surface allowed that sentence.',
        'runs': [], 'rounds': [], 'speed_claim': 'NOT_QUOTABLE_NOT_RECONCILED',
    }
    try:
        screen = invoke('reconcile', False, analysis['runs'], [], model=False)
        reconciliation = check_reconciliation(screen)
        analysis['reconciliation'] = reconciliation
        if reconciliation['status'] != 'RECONCILED':
            raise StopGate('NOT_RECONCILED', json.dumps(reconciliation['checks'], sort_keys=True))
        analysis['speed_claim'] = 'ATTRIBUTION_ONLY_INSTRUMENT_OFF'
        reference = None
        for round_number, specs in ((1, (('r1-control', False), ('r1-candidate', True))),
                                    (2, (('r2-candidate', True), ('r2-control', False)))):
            round_runs = []
            for label, local_score in specs:
                data = invoke(label, local_score, analysis['runs'], [round_number])
                round_runs.append(data)
                if reference is None:
                    reference = data
                else:
                    check_output(reference, data, label)
            control = next(data for data in round_runs if not data['local_score'])
            candidate = next(data for data in round_runs if data['local_score'])
            round_data = round_summary(round_number, control, candidate)
            analysis['rounds'].append(round_data)
            if round_data['paired_saving_ms'] < 0:
                analysis['speed_claim'] = 'REGRESSION'
                raise StopGate('REGRESSION', f'round={round_number} paired_saving_ms={round_data["paired_saving_ms"]}')
        savings = [round_data['paired_saving_ms'] for round_data in analysis['rounds']]
        saving_median = statistics.median(savings)
        if saving_median <= 2.5:
            read = 'BRANCH_ITEM_NO_SECOND_ROUND'
        elif saving_median < 4.6:
            read = 'STACKING_RECORD'
        else:
            read = 'GRADED_BOARD_NEXT'
        analysis['paired_saving_median_ms'] = saving_median
        analysis['paired_saving_spread_ms'] = max(savings) - min(savings)
        analysis['read'] = read
        analysis['graded_board_80_percent_claim'] = 'NOT_MEASURED_HERE'
        write_json(ROOT / 'results/analysis.json', analysis)
        write_session('COMPLETE', 'PAIRED_READ', read)
        log(f'[r219c-read] saving_median_ms={saving_median} saving_spread_ms={analysis["paired_saving_spread_ms"]} read={read}')
        return 0
    except StopGate as stop:
        write_json(ROOT / 'results/analysis.json', analysis)
        write_session('GATE_FAIL', stop.gate, stop.reason)
        return 1
    finally:
        fcntl.flock(lock, fcntl.LOCK_UN)
        lock.close()


if __name__ == '__main__':
    try:
        sys.exit(main())
    except StopGate as stop:
        write_session('GATE_FAIL', stop.gate, stop.reason)
        sys.exit(1)
    except Exception as exc:
        if ROOT.exists():
            write_json(ROOT / 'results/driver-error.json', {'status': 'ERROR', 'error': str(exc)})
            write_session('ERROR', type(exc).__name__, str(exc))
        print(f'R219C-ERROR {type(exc).__name__}: {exc}', flush=True)
        sys.exit(2)

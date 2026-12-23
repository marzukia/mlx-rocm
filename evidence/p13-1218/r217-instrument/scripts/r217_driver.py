#!/usr/bin/env python3
"""R216b four-run driver and per-launch record analyzer."""
import json
import os
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

HOME_DIR = Path(os.environ['HOME'])
ROOT = HOME_DIR / 'tmp-r29/r217-runs'
REPO = Path('/var/tmp/r217-lane')
TARGET = REPO / 'python'
PY = HOME_DIR / '.venvs/mlx-rocm-p13/bin/python'
PYROOT = HOME_DIR / '.venvs/mlx-rocm-p13/lib/python3.14/site-packages'
PROBE = Path('/var/tmp/r214-lane/evidence/p13-1218/r150-attention/scripts/r70_probe.py')
PROMPT = Path('/var/tmp/r214-lane/evidence/p13-1218/r150-attention/phi4-prompt.json')
MODEL = HOME_DIR / 'models/Phi-4-mini-instruct-q8full'
WHEEL_MD5 = os.environ.get('R217_WHEEL_MD5', '')
SOURCE_HEAD = os.environ.get('R217_SOURCE_HEAD', '')
CARD_LIMIT_S = 120
if not WHEEL_MD5 or not SOURCE_HEAD:
    raise SystemExit('R217 requires R217_WHEEL_MD5 and R217_SOURCE_HEAD')
START = time.monotonic()
START_ISO = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
RUNS = 0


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


def base_env():
    env = os.environ.copy()
    env.update({
        'HOME': str(HOME_DIR), 'TMPDIR': str(HOME_DIR / 'tmp-r29'),
        'XDG_CACHE_HOME': str(HOME_DIR / 'tmp-r29/cache'),
        'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1',
        'PYTHONDONTWRITEBYTECODE': '1', 'PYTHONUNBUFFERED': '1',
        'ROCR_VISIBLE_DEVICES': '0', 'PYTHONPATH': f'{TARGET}:{PYROOT}',
        'R70_REPO': str(REPO), 'R70_EXPECTED_SO_MD5': WHEEL_MD5,
        'R70_REQUIRE_RESIDENCY': '1', 'R70_REPS': '10', 'R70_OUTPUT_GATE': '1',
        'R141_PROMPT_JSON': str(PROMPT), 'MLX_ROCM_QMM_PATH_TRACE': '1',
        'MLX_ROCM_RETILE_ATTENTION': '0',
    })
    env.pop('R216_INSTRUMENT', None)
    env.pop('FA_PROFILE', None)
    return env


def invoke(command, log_path, env):
    global RUNS
    if remaining() <= 0:
        raise StopGate('CARD_HARD_STOP', f'elapsed_s={elapsed():.3f}')
    RUNS += 1
    log(f'[r216b-run-start] run={RUNS} timeout_s={remaining()} command={command[0]}')
    try:
        with log_path.open('w') as handle:
            result = subprocess.run(command, cwd=REPO, env=env, stdout=handle,
                                    stderr=subprocess.STDOUT, timeout=remaining())
        rc = result.returncode
    except subprocess.TimeoutExpired:
        rc = 124
    log(f'[r216b-run-done] run={RUNS} rc={rc} elapsed_s={elapsed():.3f}')
    return rc


def run_floor():
    log_path = ROOT / 'logs/floor.log'
    code = ("import ctypes, mlx.core as mx; from pathlib import Path; "
            "p=Path(mx.__file__).resolve().parent/'lib'/'libmlx.so'; "
            "lib=ctypes.CDLL(str(p)); lib.r216_noop_floor()")
    env = base_env()
    env['R216_FLOOR'] = '1'
    rc = invoke([str(PY), '-c', code], log_path, env)
    (ROOT / 'results/floor.rc').write_text(f'{rc}\n')
    if rc != 0:
        raise StopGate('FLOOR_RUN', f'rc={rc}')
    final = parse_final(log_path)
    if final is None:
        raise StopGate('DEAD_CLOCK', 'missing r216-final record')
    # Floor-only population: zero duration is allowed and dead_clock carries no information.
    floor_units = int(final['floor_duration_units'])
    log(f'[r216b-floor] floor_duration_units={floor_units} dead_clock=0')
    if floor_units >= 10000:
        raise StopGate('FLOOR_ARM', f'floor_duration_units={floor_units} >= 10000')
    return final


def run_arm(name, candidate):
    raw = ROOT / 'raw' / name
    raw.mkdir(parents=True, exist_ok=True)
    log_path = ROOT / 'logs' / f'{name}.log'
    env = base_env()
    env['R70_BINARY_SOURCE'] = f'R216B_{name}'
    if candidate:
        env['R216_INSTRUMENT'] = '1'
    command = [str(PY), str(PROBE), 'phi4-mini', str(MODEL), str(raw), 'unprofiled']
    rc = invoke(command, log_path, env)
    (ROOT / 'results' / f'{name}.rc').write_text(f'{rc}\n')
    payload_path = raw / 'phi4-mini-unprofiled.json'
    if payload_path.exists():
        (ROOT / 'results' / f'{name}.json').write_bytes(payload_path.read_bytes())
    if rc != 0:
        raise StopGate(f'{name.upper()}_RUN', f'rc={rc}')
    if not payload_path.exists():
        raise StopGate(f'{name.upper()}_RUN', 'missing result JSON')
    return log_path, json.loads(payload_path.read_text())


def parse_final(path):
    lines = [line for line in path.read_text(errors='replace').splitlines()
             if '[r216-final]' in line]
    if not lines:
        return None
    return dict(re.findall(r'([A-Za-z_][A-Za-z0-9_]*)=([^ ]+)', lines[-1]))


def parse_records(path):
    records = []
    pattern = re.compile(r'\[r216-record\] slot=(\d+) launch_seq=(\d+) class_id=(\d+) host_launch_ns=(\d+) grid_x=(\d+) grid_y=(\d+) grid_z=(\d+) total_blocks=(\d+) start_units=(\d+) end_units=(\d+) duration_units=(\d+) tick_start_units=(\d+) tick_end_units=(\d+) tick_duration_units=(\d+)')
    keys = ['slot', 'launch_seq', 'class_id', 'host_launch_ns', 'grid_x', 'grid_y', 'grid_z', 'total_blocks', 'start_ns', 'end_ns', 'duration_ns', 'tick_start_ns', 'tick_end_ns', 'tick_duration_ns']
    for line in path.read_text(errors='replace').splitlines():
        match = pattern.search(line)
        if match:
            values = list(map(int, match.groups()))
            records.append(dict(zip(keys, values)))
    return records


def parse_calibration(path):
    lines = [line for line in path.read_text(errors='replace').splitlines() if '[r216-calibration]' in line]
    if not lines:
        raise StopGate('CALIBRATION', 'missing r216-calibration record')
    fields = dict(re.findall(r'([A-Za-z_][A-Za-z0-9_]*)=([^ ]+)', lines[-1]))
    return {
        'device_advance_units': int(fields['device_advance_units']),
        'host_advance_ns': int(fields['host_advance_ns']),
        'device_host_ratio': float(fields['device_host_ratio']),
        'tick_size_ns': float(fields['tick_size_ns']),
    }


def final_reason(final):
    return 'dead_clock=1 zero_duration=' + final.get('zero_duration_records', 'unknown')


def check_candidate_clock(path):
    final = parse_final(path)
    if final is None:
        raise StopGate('DEAD_CLOCK', 'missing r216-final record')
    records = [r for r in parse_records(path) if r['class_id'] == 1]
    nonzero = sum(1 for r in records if r['duration_ns'] > 0)
    # Candidate population: all-zero attention durations are the only dead-clock read.
    dead = not records or nonzero == 0
    log(f'[r216b-candidate-clock] binary_dead_clock_flag={final["dead_clock"]} attention_records={len(records)} nonzero_attention_records={nonzero} candidate_dead_clock={int(dead)}')
    if dead:
        raise StopGate('DEAD_CLOCK', f'all-zero attention durations: records={len(records)} nonzero={nonzero}')
    return final


def check_capacity(final, name):
    requested = int(final['requested_launch_count'])
    delivered = int(final['delivered_record_count'])
    overflow = int(final['overflow_count'])
    log(f'[r216b-capacity] arm={name} requested={requested} delivered={delivered} overflow={overflow} capacity={final["capacity"]}')
    if overflow != 0 or delivered != requested:
        raise StopGate('CAPACITY_OVERFLOW', f'arm={name} requested={requested} delivered={delivered} overflow={overflow}')


def steady(payload):
    return [r for r in payload['reps'] if not r.get('cold') and not r.get('error')]


def output_signature(payload):
    return {
        'reps': [(r.get('generated_token_ids'), r.get('stream_sha')) for r in payload['reps']],
        'output_gate': payload.get('output_gate'),
    }


def check_output(control, candidate):
    if output_signature(control) != output_signature(candidate):
        raise StopGate('OUTPUT_MISMATCH', 'product output stream or answer differs from flag-off control')
    log('[r216b-output] stream_and_answer_match=true')


def merged_union(intervals):
    if not intervals:
        return 0
    ordered = sorted(intervals)
    total = 0
    start, end = ordered[0]
    for next_start, next_end in ordered[1:]:
        if next_start <= end:
            end = max(end, next_end)
        else:
            total += end - start
            start, end = next_start, next_end
    return total + end - start


def max_overlap(intervals):
    events = []
    for start, end in intervals:
        events.append((start, 1))
        events.append((end, -1))
    events.sort(key=lambda event: (event[0], event[1]))
    active = 0
    maximum = 0
    for _, delta in events:
        active += delta
        maximum = max(maximum, active)
    return maximum


def analyze(payload, log_path):
    records = [r for r in parse_records(log_path) if r['class_id'] == 1]
    calibration = parse_calibration(log_path)
    tick_size_ns = calibration['tick_size_ns']
    if tick_size_ns <= 0:
        raise StopGate('CALIBRATION', 'non-positive tick size')
    tick_durations = [r['tick_duration_ns'] * tick_size_ns for r in records if r['tick_duration_ns'] > 0]
    tick_ns = min(tick_durations) if tick_durations else 0.0
    passes = []
    for rep in steady(payload):
        selected = [r for r in records if rep['start_ns'] <= r['host_launch_ns'] <= rep['end_ns']]
        if not selected:
            raise StopGate('PARTICIPATION', f'rep={rep["rep"]} has zero attention records')
        if all(r['duration_ns'] == 0 for r in selected):
            raise StopGate('DEAD_CLOCK', f'rep={rep["rep"]} has all-zero attention durations')
        intervals = [(r['start_ns'] * tick_size_ns, r['end_ns'] * tick_size_ns) for r in selected]
        host_wall_ns = rep['end_ns'] - rep['start_ns']
        work_total_ns = sum(end - start for start, end in intervals)
        union_ns = merged_union(intervals)
        overlap = max_overlap(intervals)
        host_stamps = [r['host_launch_ns'] for r in selected]
        cadence_ns = max(host_stamps) - min(host_stamps) if len(host_stamps) > 1 else 0
        coverage = union_ns / cadence_ns if cadence_ns > 0 else 0.0
        ratio = union_ns / host_wall_ns if host_wall_ns > 0 else 0.0
        work_ratio = work_total_ns / host_wall_ns if host_wall_ns > 0 else 0.0
        row = {
            'rep': rep['rep'], 'host_wall_ns': host_wall_ns,
            'host_wall_ms': host_wall_ns / 1e6, 'attention_launch_count': len(selected),
            'attention_work_total_ns': work_total_ns, 'attention_union_ns': union_ns,
            'host_attention_cadence_ns': cadence_ns, 'device_coverage_ratio': coverage,
            'max_overlap_launches': overlap, 'ratio': ratio, 'work_total_ratio': work_ratio,
            'clock_tick_lower_bound_ns': tick_ns,
            'tick_fraction_of_union': tick_ns / union_ns if union_ns > 0 else 0.0,
            'grid_x': selected[0]['grid_x'], 'grid_y': selected[0]['grid_y'],
            'grid_z': selected[0]['grid_z'], 'total_blocks': selected[0]['total_blocks'],
        }
        passes.append(row)
        log('[r217-pass] ' + ' '.join(f'{key}={value}' for key, value in row.items()))
    if not passes:
        raise StopGate('PARTICIPATION', 'no steady repetitions')
    total_union = sum(row['attention_union_ns'] for row in passes)
    total_wall = sum(row['host_wall_ns'] for row in passes)
    total_cadence = sum(row['host_attention_cadence_ns'] for row in passes)
    return {
        'passes': passes, 'calibration': calibration,
        'ratio_aggregate': total_union / total_wall,
        'ratio_median': statistics.median(row['ratio'] for row in passes),
        'device_coverage_aggregate': total_union / total_cadence if total_cadence else 0.0,
        'phase_split_status': 'PHASE_FREE_CLASS_SHARE',
        'clock_tick_lower_bound_ns': tick_ns,
    }


def check_inflation(control, candidate):
    control_median = statistics.median(r['wall_ms'] for r in steady(control))
    candidate_median = statistics.median(r['wall_ms'] for r in steady(candidate))
    inflation = candidate_median - control_median
    log(f'[r216b-inflation] control_median_ms={control_median} candidate_median_ms={candidate_median} paired_inflation_ms={inflation}')
    if inflation > 1.0:
        raise StopGate('OVERHEAD_CEILING', f'paired_inflation_ms={inflation} > 1.0')


def check_tick_coarseness(analysis):
    coarse = any(row['attention_union_ns'] > 0 and row['clock_tick_lower_bound_ns'] > 0.01 * row['attention_union_ns'] for row in analysis['passes'])
    analysis['clock_coarse'] = coarse
    log(f'[r216b-tick] status={"COARSE" if coarse else "PASS"} disclosure=1')
    return coarse


def check_wall_ceiling(analysis):
    for row in analysis['passes']:
        if row['attention_union_ns'] > row['host_wall_ns']:
            raise StopGate('WALL_CEILING', f'rep={row["rep"]} union_ns={row["attention_union_ns"]} host_wall_ns={row["host_wall_ns"]}')
    log('[r216b-wall-ceiling] status=PASS')


def crosscheck(first_final, second_final, first_analysis, second_analysis):
    for key in ('requested_launch_count', 'delivered_record_count', 'overflow_count'):
        if first_final[key] != second_final[key]:
            raise StopGate('RECORD_CROSSCHECK', f'{key}: {first_final[key]} != {second_final[key]}')
    first_counts = [row['attention_launch_count'] for row in first_analysis['passes']]
    second_counts = [row['attention_launch_count'] for row in second_analysis['passes']]
    if first_counts != second_counts:
        raise StopGate('RECORD_CROSSCHECK', f'per-pass counts: {first_counts} != {second_counts}')
    log('[r216b-crosscheck] status=PASS')


def ratio_read(analysis, payload):
    median_wall_ms = statistics.median(r['wall_ms'] for r in steady(payload))
    union_values = [row['attention_union_ns'] / 1e6 for row in analysis['passes']]
    union_median_ms = statistics.median(union_values)
    union_aggregate_ms = sum(union_values) / len(union_values)
    calibration = analysis['calibration']
    log(f'[r217-ratio] union_median_ms={union_median_ms} union_aggregate_ms={union_aggregate_ms} host_median_wall_ms={median_wall_ms} device_host_ratio={calibration["device_host_ratio"]} tick_size_ns={calibration["tick_size_ns"]} device_coverage_aggregate={analysis["device_coverage_aggregate"]}')
    if union_median_ms > 70:
        raise StopGate('DOUBLE_COUNT', f'union_median_ms={union_median_ms} > 70')
    if union_median_ms < 24.103:
        status = 'EXCESS_CONTRADICTED'
        share_budget = False
    else:
        status = 'CREDIBLE'
        share_budget = True
    coarse = bool(analysis.get('clock_coarse', False))
    log(f'[r217-ratio-read] status={status} share_budget={str(share_budget).lower()} clock_coarse={str(coarse).lower()} phase_split_status={analysis["phase_split_status"]}')
    return {
        'status': status, 'share_budget': share_budget,
        'union_median_ms': union_median_ms, 'union_aggregate_ms': union_aggregate_ms,
        'host_median_wall_ms': median_wall_ms,
        'device_coverage_aggregate': analysis['device_coverage_aggregate'],
        'clock_tick_lower_bound_ns': analysis['clock_tick_lower_bound_ns'],
        'clock_coarse': coarse, 'calibration': calibration,
        'phase_split_status': analysis['phase_split_status'],
    }


def write_session(status, gate, reason):
    done_iso = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    (ROOT / 'session.env').write_text(
        f'start_iso={START_ISO}\ndone_iso={done_iso}\nelapsed_s={elapsed():.3f}\n'
        f'status={status}\ngate={gate}\nreason={reason}\nruns_completed={RUNS}/3\n'
        f'wheel_md5={WHEEL_MD5}\nsource_head={SOURCE_HEAD}\ncard_hard_stop_s={CARD_LIMIT_S}\n'
        'decode=FROZEN\npr=UNCHANGED\nanchor=UNCHANGED\n')
    log(f'[r216b-session] status={status} gate={gate} reason={reason} elapsed_s={elapsed():.3f} runs={RUNS}/3')


def main():
    if ROOT.exists():
        raise SystemExit(f'R216B-ABORT prior session output present: {ROOT}')
    for directory in ('logs', 'results', 'raw'):
        (ROOT / directory).mkdir(parents=True, exist_ok=True)
    try:
        control_log, control = run_arm('control', False)
        candidate_log, candidate = run_arm('candidate', True)
        candidate_final = check_candidate_clock(candidate_log)
        check_capacity(candidate_final, 'candidate')
        check_output(control, candidate)
        candidate_analysis = analyze(candidate, candidate_log)
        check_inflation(control, candidate)
        check_wall_ceiling(candidate_analysis)
        check_tick_coarseness(candidate_analysis)
        second_log, second = run_arm('candidate2', True)
        second_final = check_candidate_clock(second_log)
        check_capacity(second_final, 'candidate2')
        second_analysis = analyze(second, second_log)
        check_tick_coarseness(second_analysis)
        crosscheck(candidate_final, second_final, candidate_analysis, second_analysis)
        decision = ratio_read(second_analysis, second)
        (ROOT / 'results/analysis.json').write_text(json.dumps({
            'candidate': candidate_analysis, 'candidate2': second_analysis,
            'ratio_read': decision, 'wall_claim': False,
            'decode': 'FROZEN', 'pr': 'UNCHANGED', 'anchor': 'UNCHANGED',
        }, indent=2, sort_keys=True) + '\n')
        write_session('COMPLETE', 'RATIO_READ', decision['status'])
    except StopGate as stop:
        write_session('GATE_FAIL', stop.gate, stop.reason)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())

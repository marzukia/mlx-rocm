#!/usr/bin/env python3
"""R218 per-phase driver and record analyzer."""
import json
import os
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

HOME_DIR = Path(os.environ['HOME'])
ROOT = HOME_DIR / 'tmp-r29/r218-runs'
REPO = Path('/var/tmp/r218-lane')
TARGET = REPO / 'python'
PY = HOME_DIR / '.venvs/mlx-rocm-p13/bin/python'
PYROOT = HOME_DIR / '.venvs/mlx-rocm-p13/lib/python3.14/site-packages'
PROBE = Path('/var/tmp/r214-lane/evidence/p13-1218/r150-attention/scripts/r70_probe.py')
PROMPT = Path('/var/tmp/r214-lane/evidence/p13-1218/r150-attention/phi4-prompt.json')
MODEL = HOME_DIR / 'models/Phi-4-mini-instruct-q8full'
WHEEL_MD5 = os.environ.get('R218_WHEEL_MD5', '')
SOURCE_HEAD = os.environ.get('R218_SOURCE_HEAD', '')
CARD_LIMIT_S = 120
PHASE_COUNT = 10
if not WHEEL_MD5 or not SOURCE_HEAD:
    raise SystemExit('R218 requires R218_WHEEL_MD5 and R218_SOURCE_HEAD')
START = time.monotonic()
START_ISO = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
RUNS = 0
FLOOR_COMPLETE = False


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


def invoke(command, log_path, env, model=True):
    global RUNS
    if remaining() <= 0:
        raise StopGate('CARD_HARD_STOP', f'elapsed_s={elapsed():.3f}')
    if model:
        RUNS += 1
    label = f'run={RUNS}' if model else 'floor=1'
    log(f'[r218-run-start] {label} timeout_s={remaining()} command={command[0]}')
    try:
        with log_path.open('w') as handle:
            result = subprocess.run(command, cwd=REPO, env=env, stdout=handle,
                                    stderr=subprocess.STDOUT, timeout=remaining())
        rc = result.returncode
    except subprocess.TimeoutExpired:
        rc = 124
    log(f'[r218-run-done] {label} rc={rc} elapsed_s={elapsed():.3f}')
    return rc


def parse_final(path):
    lines = [line for line in path.read_text(errors='replace').splitlines()
             if '[r216-final]' in line]
    if not lines:
        return None
    return dict(re.findall(r'([A-Za-z_][A-Za-z0-9_]*)=([^ ]+)', lines[-1]))


def parse_records(path):
    records = []
    for line in path.read_text(errors='replace').splitlines():
        if '[r216-record]' not in line:
            continue
        fields = dict(re.findall(r'([A-Za-z_][A-Za-z0-9_]*)=([^ ]+)', line))
        try:
            records.append({key: int(value) for key, value in fields.items()})
        except ValueError as error:
            raise StopGate('RECORD_PARSE', str(error))
    return records


def parse_calibration(path):
    lines = [line for line in path.read_text(errors='replace').splitlines()
             if '[r216-calibration]' in line]
    if not lines:
        raise StopGate('CALIBRATION', 'missing r216-calibration record')
    fields = dict(re.findall(r'([A-Za-z_][A-Za-z0-9_]*)=([^ ]+)', lines[-1]))
    return {
        'device_advance_units': int(fields['device_advance_units']),
        'host_advance_ns': int(fields['host_advance_ns']),
        'device_host_ratio': float(fields['device_host_ratio']),
        'tick_size_ns': float(fields['tick_size_ns']),
    }


def check_capacity(final, name):
    requested = int(final.get('requested_record_count', final['requested_launch_count']))
    delivered = int(final['delivered_record_count'])
    overflow = int(final['overflow_count'])
    log(f'[r218-capacity] arm={name} requested_launches={final["requested_launch_count"]} requested_records={requested} delivered={delivered} overflow={overflow} capacity={final["capacity"]}')
    if overflow != 0 or delivered != requested:
        raise StopGate('CAPACITY_OVERFLOW', f'arm={name} requested={requested} delivered={delivered} overflow={overflow}')


def run_floor():
    global FLOOR_COMPLETE
    log_path = ROOT / 'logs/floor.log'
    code = ("import ctypes, mlx.core as mx; from pathlib import Path; "
            "p=Path(mx.__file__).resolve().parent/'lib'/'libmlx.so'; "
            "lib=ctypes.CDLL(str(p)); lib.r216_noop_floor()")
    env = base_env()
    env['R216_FLOOR'] = '1'
    floor_start_iso = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    floor_start = time.monotonic()
    rc = invoke([str(PY), '-c', code], log_path, env, model=False)
    floor_elapsed = time.monotonic() - floor_start
    floor_done_iso = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    (ROOT / 'results/floor.rc').write_text(f'{rc}\n')
    (ROOT / 'results/floor.env').write_text(
        f'start_iso={floor_start_iso}\ndone_iso={floor_done_iso}\nelapsed_s={floor_elapsed:.6f}\nrc={rc}\n')
    if rc != 0:
        raise StopGate('FLOOR_RUN', f'rc={rc} elapsed_s={floor_elapsed:.6f}')
    final = parse_final(log_path)
    if final is None:
        raise StopGate('DEAD_CLOCK', 'missing r216-final record')
    check_capacity(final, 'floor')
    floor_units = int(final['floor_duration_units'])
    log(f'[r218-floor] floor_duration_units={floor_units} elapsed_s={floor_elapsed:.6f} dead_clock=0')
    if floor_units >= 10000:
        raise StopGate('FLOOR_ARM', f'floor_duration_units={floor_units} >= 10000')
    FLOOR_COMPLETE = True
    return final


def run_arm(name, candidate):
    raw = ROOT / 'raw' / name
    raw.mkdir(parents=True, exist_ok=True)
    log_path = ROOT / 'logs' / f'{name}.log'
    env = base_env()
    env['R70_BINARY_SOURCE'] = f'R218_{name}'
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


def check_candidate_clock(path):
    final = parse_final(path)
    if final is None:
        raise StopGate('DEAD_CLOCK', 'missing r216-final record')
    records = [r for r in parse_records(path) if r['class_id'] == 1]
    nonzero = sum(1 for r in records if r['duration_units'] > 0)
    dead = not records or nonzero == 0
    log(f'[r218-candidate-clock] binary_dead_clock_flag={final["dead_clock"]} attention_records={len(records)} nonzero_attention_records={nonzero} candidate_dead_clock={int(dead)}')
    if dead:
        raise StopGate('DEAD_CLOCK', f'all-zero attention durations: records={len(records)} nonzero={nonzero}')
    if int(final['attention_records']) != len(records):
        raise StopGate('RECORD_CROSSCHECK', f'attention_records={final["attention_records"]} parsed={len(records)}')
    return final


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
    log('[r218-output] stream_and_answer_match=true')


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
    tick_durations = [r['tick_duration_units'] * tick_size_ns for r in records if r['tick_duration_units'] > 0]
    tick_ns = min(tick_durations) if tick_durations else 0.0
    passes = []
    for rep in steady(payload):
        selected = [r for r in records if rep['start_ns'] <= r['host_launch_ns'] <= rep['end_ns']]
        if not selected:
            raise StopGate('PARTICIPATION', f'rep={rep["rep"]} has zero attention records')
        if all(r['duration_units'] == 0 for r in selected):
            raise StopGate('DEAD_CLOCK', f'rep={rep["rep"]} has all-zero attention durations')
        intervals = [(r['start_units'] * tick_size_ns, r['end_units'] * tick_size_ns) for r in selected]
        phase_intervals = {phase: [] for phase in range(PHASE_COUNT)}
        phase_counts = {str(phase): 0 for phase in range(PHASE_COUNT)}
        for record in selected:
            phase = record['phase_id']
            if phase not in phase_intervals:
                raise StopGate('PHASE_PARTICIPATION', f'unexpected phase={phase}')
            phase_intervals[phase].append((record['start_units'] * tick_size_ns, record['end_units'] * tick_size_ns))
            phase_counts[str(phase)] += 1
        if any(not phase_intervals[phase] for phase in range(PHASE_COUNT)):
            raise StopGate('PHASE_PARTICIPATION', f'rep={rep["rep"]} missing a phase')
        phase_unions = {str(phase): merged_union(phase_intervals[phase]) for phase in range(PHASE_COUNT)}
        host_wall_ns = rep['end_ns'] - rep['start_ns']
        work_total_ns = sum(end - start for start, end in intervals)
        class_union_ns = merged_union(intervals)
        union_ns = class_union_ns
        overlap = max_overlap(intervals)
        host_stamps = [r['host_launch_ns'] for r in selected]
        cadence_ns = max(host_stamps) - min(host_stamps) if len(host_stamps) > 1 else 0
        coverage = union_ns / cadence_ns if cadence_ns > 0 else 0.0
        ratio = union_ns / host_wall_ns if host_wall_ns > 0 else 0.0
        work_ratio = work_total_ns / host_wall_ns if host_wall_ns > 0 else 0.0
        phase_sum_ns = sum(phase_unions.values())
        phase_delta = abs(phase_sum_ns - class_union_ns) / class_union_ns if class_union_ns > 0 else float('inf')
        launch_count = len({r['launch_seq'] for r in selected})
        row = {
            'rep': rep['rep'], 'host_wall_ns': host_wall_ns,
            'host_wall_ms': host_wall_ns / 1e6, 'attention_launch_count': launch_count,
            'phase_record_count': len(selected), 'phase_counts': phase_counts,
            'attention_work_total_ns': work_total_ns, 'attention_union_ns': union_ns,
            'phase_spans_ns': phase_unions, 'phase_sum_ns': phase_sum_ns,
            'phase_sum_delta_fraction': phase_delta, 'phase_sum_gate_pass': phase_delta <= 0.10,
            'host_attention_cadence_ns': cadence_ns, 'device_coverage_ratio': coverage,
            'max_overlap_launches': overlap, 'ratio': ratio, 'work_total_ratio': work_ratio,
            'clock_tick_lower_bound_ns': tick_ns,
            'tick_fraction_of_union': tick_ns / union_ns if union_ns > 0 else 0.0,
            'grid_x': selected[0]['grid_x'], 'grid_y': selected[0]['grid_y'],
            'grid_z': selected[0]['grid_z'], 'total_blocks': selected[0]['total_blocks'],
        }
        passes.append(row)
        scalar = {key: value for key, value in row.items() if not isinstance(value, dict)}
        log('[r218-pass] ' + ' '.join(f'{key}={value}' for key, value in scalar.items()))
        log(f'[r218-phases] rep={rep["rep"]} spans_ns={json.dumps(phase_unions, sort_keys=True)} phase_sum_delta_fraction={phase_delta}')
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
        'phase_split_status': 'PHASE_SUM_PENDING', 'phase_split_published': False,
        'clock_tick_lower_bound_ns': tick_ns,
    }


def check_phase_sum(analysis):
    for row in analysis['passes']:
        if not row['phase_sum_gate_pass']:
            analysis['phase_split_status'] = 'PHASE_SUM_FAIL'
            analysis['phase_split_published'] = False
            raise StopGate('PHASE_SUM', f'rep={row["rep"]} delta_fraction={row["phase_sum_delta_fraction"]} > 0.10')
    analysis['phase_split_status'] = 'PHASE_SUM_PASS'
    log('[r218-phase-sum] status=PASS tolerance=0.10')


def check_inflation(control, candidate):
    control_median = statistics.median(r['wall_ms'] for r in steady(control))
    candidate_median = statistics.median(r['wall_ms'] for r in steady(candidate))
    inflation = candidate_median - control_median
    log(f'[r218-inflation] control_median_ms={control_median} candidate_median_ms={candidate_median} paired_inflation_ms={inflation}')
    if inflation > 1.0:
        raise StopGate('OVERHEAD_CEILING', f'paired_inflation_ms={inflation} > 1.0')


def check_tick_coarseness(analysis):
    coarse = any(row['attention_union_ns'] > 0 and row['clock_tick_lower_bound_ns'] > 0.01 * row['attention_union_ns'] for row in analysis['passes'])
    analysis['clock_coarse'] = coarse
    log(f'[r218-tick] status={"COARSE" if coarse else "PASS"} disclosure=1')
    return coarse


def check_wall_ceiling(analysis):
    for row in analysis['passes']:
        if row['attention_union_ns'] > row['host_wall_ns']:
            raise StopGate('WALL_CEILING', f'rep={row["rep"]} union_ns={row["attention_union_ns"]} host_wall_ns={row["host_wall_ns"]}')
    log('[r218-wall-ceiling] status=PASS')


def crosscheck(first_final, second_final, first_analysis, second_analysis):
    for key in ('requested_record_count', 'delivered_record_count', 'overflow_count'):
        if first_final[key] != second_final[key]:
            raise StopGate('RECORD_CROSSCHECK', f'{key}: {first_final[key]} != {second_final[key]}')
    for key in ('attention_launch_count', 'phase_record_count', 'phase_counts'):
        first_counts = [row[key] for row in first_analysis['passes']]
        second_counts = [row[key] for row in second_analysis['passes']]
        if first_counts != second_counts:
            raise StopGate('RECORD_CROSSCHECK', f'per-pass {key}: {first_counts} != {second_counts}')
    log('[r218-crosscheck] status=PASS')


def ratio_read(analysis, payload):
    median_wall_ms = statistics.median(r['wall_ms'] for r in steady(payload))
    union_values = [row['attention_union_ns'] / 1e6 for row in analysis['passes']]
    union_median_ms = statistics.median(union_values)
    union_aggregate_ms = sum(union_values) / len(union_values)
    calibration = analysis['calibration']
    log(f'[r218-ratio] union_median_ms={union_median_ms} union_aggregate_ms={union_aggregate_ms} host_median_wall_ms={median_wall_ms} device_host_ratio={calibration["device_host_ratio"]} tick_size_ns={calibration["tick_size_ns"]} device_coverage_aggregate={analysis["device_coverage_aggregate"]}')
    if union_median_ms > 70:
        raise StopGate('DOUBLE_COUNT', f'union_median_ms={union_median_ms} > 70')
    if union_median_ms < 24.103:
        status = 'EXCESS_CONTRADICTED'
        share_budget = False
    else:
        status = 'CREDIBLE'
        share_budget = True
    coarse = bool(analysis.get('clock_coarse', False))
    log(f'[r218-ratio-read] status={status} share_budget={str(share_budget).lower()} clock_coarse={str(coarse).lower()} phase_split_status={analysis["phase_split_status"]}')
    return {
        'status': status, 'share_budget': share_budget,
        'union_median_ms': union_median_ms, 'union_aggregate_ms': union_aggregate_ms,
        'host_median_wall_ms': median_wall_ms,
        'device_coverage_aggregate': analysis['device_coverage_aggregate'],
        'clock_tick_lower_bound_ns': analysis['clock_tick_lower_bound_ns'],
        'clock_coarse': coarse, 'calibration': calibration,
        'phase_split_status': analysis['phase_split_status'],
        'speed_claim': 'NOT_MEASURED_WITH_INSTRUMENT_ON',
    }


def phase_read(analysis):
    spans = {}
    for phase in range(PHASE_COUNT):
        values = [row['phase_spans_ns'][str(phase)] / 1e6 for row in analysis['passes']]
        spans[phase] = statistics.median(values)
    ranked = sorted(spans.items(), key=lambda item: item[1], reverse=True)
    largest_phase, largest_ms = ranked[0]
    second_phase, second_ms = ranked[1]
    unresolved = [{'phase': phase, 'median_ms': value} for phase, value in ranked if value < 3.4]
    publishable = analysis.get('phase_split_status') == 'PHASE_SUM_PASS'
    if largest_ms >= 10.0:
        route_status = 'FIX_CANDIDATE_NAMED'
        fix_candidate = f'phase_{largest_phase}'
    else:
        route_status = 'ATTENTION_ROUTE_CLOSED'
        fix_candidate = 'NONE'
    follow_on_verdict = 'NO_VERDICT_BELOW_FLOOR' if second_ms < 3.4 else 'BANKED_FOR_STACKING'
    decision = {
        'phase_split_status': 'PUBLISHED' if publishable else 'NOT_PUBLISHED',
        'phase_split_published': publishable,
        'candidate_threshold_ms': 10.0, 'unresolvable_threshold_ms': 3.4,
        'largest_phase': largest_phase, 'largest_median_ms': largest_ms,
        'second_largest_phase': second_phase, 'second_largest_median_ms': second_ms,
        'unresolvable_phases': unresolved, 'route_status': route_status,
        'fix_candidate': fix_candidate, 'follow_on': f'phase_{second_phase}',
        'follow_on_verdict': follow_on_verdict, 'follow_on_parallel': False,
        'phase_median_ms': {str(phase): value for phase, value in spans.items()},
        'speed_claim': 'NOT_MEASURED_WITH_INSTRUMENT_ON',
    }
    log(f'[r218-phase-read] status={decision["phase_split_status"]} route={route_status} fix_candidate={fix_candidate} largest_phase={largest_phase} largest_median_ms={largest_ms} second_phase={second_phase} second_median_ms={second_ms}')
    return decision


def write_analysis(payload):
    (ROOT / 'results/analysis.json').write_text(json.dumps(payload, indent=2, sort_keys=True) + '\n')


def write_session(status, gate, reason):
    done_iso = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    (ROOT / 'session.env').write_text(
        f'start_iso={START_ISO}\ndone_iso={done_iso}\nelapsed_s={elapsed():.3f}\n'
        f'status={status}\ngate={gate}\nreason={reason}\nmodel_runs_completed={RUNS}/3\n'
        f'floor_completed={int(FLOOR_COMPLETE)}\nwheel_md5={WHEEL_MD5}\nsource_head={SOURCE_HEAD}\n'
        f'card_hard_stop_s={CARD_LIMIT_S}\ndecode=FROZEN\npr=UNCHANGED\nanchor=UNCHANGED\n')
    log(f'[r218-session] status={status} gate={gate} reason={reason} elapsed_s={elapsed():.3f} model_runs={RUNS}/3 floor_completed={int(FLOOR_COMPLETE)}')


def main():
    if ROOT.exists():
        raise SystemExit(f'R218-ABORT prior session output present: {ROOT}')
    for directory in ('logs', 'results', 'raw'):
        (ROOT / directory).mkdir(parents=True, exist_ok=True)
    analysis_payload = {
        'wall_claim': False, 'speed_claim': 'NOT_MEASURED_WITH_INSTRUMENT_ON',
        'decode': 'FROZEN', 'pr': 'UNCHANGED', 'anchor': 'UNCHANGED',
    }
    try:
        floor_final = run_floor()
        analysis_payload['floor'] = floor_final
        control_log, control = run_arm('control', False)
        candidate_log, candidate = run_arm('candidate', True)
        candidate_final = check_candidate_clock(candidate_log)
        check_capacity(candidate_final, 'candidate')
        check_output(control, candidate)
        candidate_analysis = analyze(candidate, candidate_log)
        analysis_payload['candidate'] = candidate_analysis
        check_phase_sum(candidate_analysis)
        check_inflation(control, candidate)
        check_wall_ceiling(candidate_analysis)
        check_tick_coarseness(candidate_analysis)
        second_log, second = run_arm('candidate2', True)
        second_final = check_candidate_clock(second_log)
        check_capacity(second_final, 'candidate2')
        second_analysis = analyze(second, second_log)
        analysis_payload['candidate2'] = second_analysis
        check_phase_sum(second_analysis)
        check_tick_coarseness(second_analysis)
        crosscheck(candidate_final, second_final, candidate_analysis, second_analysis)
        decision = ratio_read(second_analysis, second)
        phase_decision = phase_read(second_analysis)
        analysis_payload['ratio_read'] = decision
        analysis_payload['phase_read'] = phase_decision
        write_analysis(analysis_payload)
        write_session('COMPLETE', 'PHASE_READ', phase_decision['route_status'])
    except StopGate as stop:
        write_analysis(analysis_payload)
        write_session('GATE_FAIL', stop.gate, stop.reason)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())

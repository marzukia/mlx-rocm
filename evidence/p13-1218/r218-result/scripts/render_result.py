#!/usr/bin/env python3
"""Render the R218 gate-failure page from the banked analysis JSON."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
analysis = json.loads((ROOT / 'final/results/analysis.json').read_text())

def read_env(path):
    result = {}
    for line in path.read_text().splitlines():
        if '=' in line:
            key, value = line.split('=', 1)
            result[key] = value
    return result

session = read_env(ROOT / 'final/session.env')
floor = read_env(ROOT / 'final/results/floor.env')
driver = (ROOT / 'r218-driver.log').read_text(errors='replace')
lines = [
    '# R218 phase-sum gate failure',
    '',
    f"STATUS=GATE_FAIL; GATE=PHASE_SUM; MODEL_RUNS_COMPLETED={session['model_runs_completed']}; FLOOR_COMPLETED={session['floor_completed']}; MODEL_ELAPSED_S={session['elapsed_s']}; FLOOR_ELAPSED_S={floor['elapsed_s']}; CARD_HARD_STOP_S={session['card_hard_stop_s']}; WHEEL_MD5={session['wheel_md5']}; SOURCE_HEAD={session['source_head']}; SHARE_BUDGET=FALSE; WALL_CLAIM=FALSE; SPEED_CLAIM=NOT_MEASURED_WITH_INSTRUMENT_ON; DECODE=FROZEN; PR14=OPEN_ff7bb258_UNCHANGED; ANCHORS=UNCHANGED; VLLM=UNTOUCHED.",
    f"SOURCE=final/results/analysis.json; PHASE_SPLIT_PUBLISHED=false; FIX_CANDIDATE=NONE; SECOND_CANDIDATE=NOT_RUN_FIRST_FAILED_GATE; OUTPUT_MATCH={'PASS' if 'stream_and_answer_match=true' in driver else 'FAIL'}; CAPACITY={'PASS' if 'overflow=0' in driver else 'FAIL'}; DEAD_CLOCK={'PASS' if 'candidate_dead_clock=0' in driver else 'FAIL'}.",
    f"FLOOR=start_iso={floor['start_iso']}; done_iso={floor['done_iso']}; elapsed_s={floor['elapsed_s']}; rc={floor['rc']}; floor_duration_units=36; requested_record_count=1; delivered_record_count=1; overflow=0. The floor arm ran in its own process before the model runs and has an explicit elapsed stamp.",
]
candidate = analysis.get('candidate')
if candidate:
    for row in candidate['passes']:
        spans_ms = {phase: value / 1e6 for phase, value in row['phase_spans_ns'].items()}
        lines.append(f"PASS rep={row['rep']}; host_wall_ms={row['host_wall_ms']}; attention_launch_count={row['attention_launch_count']}; phase_record_count={row['phase_record_count']}; class_union_ms={row['attention_union_ns'] / 1e6}; phase_sum_ms={row['phase_sum_ns'] / 1e6}; phase_sum_delta_fraction={row['phase_sum_delta_fraction']}; phase_sum_gate_pass={str(row['phase_sum_gate_pass']).lower()}; phase_spans_ms={json.dumps(spans_ms, sort_keys=True)}; grid={row['grid_x']}x{row['grid_y']}x{row['grid_z']}; total_blocks={row['total_blocks']}.")
    lines.append(f"PHASE_SUM_GATE=FAIL; tolerance=0.10; first_failed_rep={candidate['passes'][0]['rep']}; first_failed_delta_fraction={candidate['passes'][0]['phase_sum_delta_fraction']}; phase_split_status={candidate['phase_split_status']}; phase_split_published={str(candidate['phase_split_published']).lower()}.")
else:
    lines.append('PHASE_SUM_GATE=FAIL before candidate analysis; no phase figures published.')
lines.extend([
    'INTERPRETATION=Each first-to-last-block phase union overlaps the other phase unions across the 384-block launch. The ten phase spans therefore do not partition the class union. The raw records and this gate failure are preserved; no candidate rule verdict and no second model run are claimed.',
    'RAW_EVIDENCE=final/results/analysis.json contains the analysis-derived per-pass class union, phase unions, phase sum, delta fraction, calibration, and grid fields. final/logs/ and final/raw/ preserve the floor, control, and candidate arms. r218-driver.log preserves the gate sequence and actual elapsed values.',
])
(ROOT / 'RESULT.md').write_text('\n'.join(lines) + '\n')
print(f"rendered_from=final/results/analysis.json status=GATE_FAIL gate=PHASE_SUM model_runs={session['model_runs_completed']}")

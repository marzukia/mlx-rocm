#!/usr/bin/env python3
"""Render the R219c result page from the banked analysis JSON."""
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
reconciliation = analysis['reconciliation']
lines = [
    '# R219c reconciled regression result',
    '',
    f"STATUS={session['status']}; GATE={session['gate']}; REASON={session['reason']}; PAIRED_RUNS_COMPLETED={session['paired_runs_completed']}; SCREEN_COMPLETED={session['screen_completed']}; ELAPSED_S={session['elapsed_s']}; WHEEL_MD5={session['wheel_md5']}; SOURCE_HEAD={session['source_head']}; INSTRUMENT=OFF; DECODE=FROZEN; PR14=OPEN_ff7bb258_UNCHANGED; ANCHORS=UNCHANGED; VLLM=UNTOUCHED.",
    f"SOURCE=final/results/analysis.json; RECONCILIATION_STATUS={reconciliation['status']}; ACCEPTANCE_STATUS={session['acceptance_status']}; SPEED_CLAIM={analysis['speed_claim']}; GRADED_BOARD_80_PERCENT_CLAIM=NOT_MEASURED_HERE.",
    f"RECONCILIATION=run_form={reconciliation['run_form']}; library_config={json.dumps(reconciliation['library_config'], sort_keys=True)}; actual_logits_sha256={reconciliation['actual_logits_sha256']}; reference_logits_sha256={reconciliation['reference_logits_sha256']}; elapsed_s={reconciliation['elapsed_s']}; median_ms={reconciliation['median_ms']}; checks={json.dumps(reconciliation['checks'], sort_keys=True)}.",
]
for run in analysis['runs']:
    gate = run.get('output_gate', {})
    lines.append(f"RUN label={run['label']}; kind={run['kind']}; local_score={run['local_score']}; elapsed_s={run['elapsed_s']}; median_ms={run.get('median_ms')}; run_form={run.get('job_form')}; actual_logits_sha256={gate.get('logits_sha256')}; reference_logits_sha256={gate.get('reference_logits_sha256')}; layout={json.dumps(run.get('layout_lines', []))}; library_config={json.dumps(run.get('library_config', {}), sort_keys=True)}.")
for round_data in analysis['rounds']:
    control = round_data['control']
    candidate = round_data['candidate']
    lines.append(f"ROUND round={round_data['round']}; order={json.dumps(round_data['order'])}; control_median_ms={control['median_ms']}; candidate_median_ms={candidate['median_ms']}; paired_saving_ms={round_data['paired_saving_ms']}; control_spread_ms={control['spread_ms']}; candidate_spread_ms={candidate['spread_ms']}; control_layout={json.dumps(control['layout_lines'])}; candidate_layout={json.dumps(candidate['layout_lines'])}.")
lines.extend([
    f"HARNESS_NOTE={analysis['harness_note']}",
    'DISPOSITION=REGRESSION stopped the lane before round 2 under the pre-registered negative rule. Reconciliation and control-relative acceptance both passed, but no candidate speed claim, second round, or graded-board percentage is published.',
    'RAW_EVIDENCE=final/results/analysis.json contains reconciliation, acceptance inputs, per-run walls and spreads, configuration, and footprint fields. final/results/reconciliation.json preserves the separate reconciliation gate. final/logs/ and final/raw/ preserve all screen and paired arms. r219c-driver.log preserves actual elapsed and gate lines.',
])
(ROOT / 'RESULT.md').write_text('\n'.join(lines) + '\n')
print(f"rendered_from=final/results/analysis.json status={session['status']} gate={session['gate']} paired_runs={session['paired_runs_completed']}")

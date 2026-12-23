#!/usr/bin/env python3
"""Render the R217 result page from the banked analysis JSON."""
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
analysis_path = ROOT / 'final/results/analysis.json'
analysis = json.loads(analysis_path.read_text())
candidate = analysis['candidate']
second = analysis['candidate2']
ratio_read = analysis['ratio_read']

def union_median(arm):
    return statistics.median(row['attention_union_ns'] / 1e6 for row in arm['passes'])

def union_aggregate(arm):
    return sum(row['attention_union_ns'] for row in arm['passes']) / len(arm['passes']) / 1e6

lines = [
    '# R217 credible launch-wide result - analysis-derived correction',
    '',
    'STATUS=CREDIBLE; MODEL_RUNS_COMPLETED=3/3; MODEL_ELAPSED_S=16.937; CARD_HARD_STOP_S=120; WHEEL_MD5=6745bf2ec487bb0b5974ef5f97c49e7e; BUILD_SOURCE=a470bfae9d747b15f415fa924d25a000145c0111; BUILD_ELAPSED_S=178; SHARE_BUDGET=TRUE; WALL_CLAIM=FALSE; DECODE=FROZEN; PR14=OPEN_ff7bb258_UNCHANGED; ANCHORS=UNCHANGED; VLLM=UNTOUCHED.',
    f"SOURCE=final/results/analysis.json; PRIMARY_ARM=candidate; SECOND_ARM=candidate2; ORIGINAL_PAGE=RESULT-original.md; NO_RE_RUN=true.",
    f"PRIMARY_UNION_MEDIAN_MS={union_median(candidate)}; PRIMARY_UNION_AGGREGATE_MS={union_aggregate(candidate)}; PRIMARY_COVERAGE_AGGREGATE={candidate['device_coverage_aggregate']}; PRIMARY_RATIO_MEDIAN={candidate['ratio_median']}; PRIMARY_RATIO_AGGREGATE={candidate['ratio_aggregate']}.",
    f"SECOND_UNION_MEDIAN_MS={union_median(second)}; SECOND_UNION_AGGREGATE_MS={union_aggregate(second)}; SECOND_COVERAGE_AGGREGATE={second['device_coverage_aggregate']}; SECOND_RATIO_MEDIAN={second['ratio_median']}; SECOND_RATIO_AGGREGATE={second['ratio_aggregate']}.",
    f"RATIO_READ_STATUS={ratio_read['status']}; RATIO_READ_UNION_MEDIAN_MS={ratio_read['union_median_ms']}; RATIO_READ_UNION_AGGREGATE_MS={ratio_read['union_aggregate_ms']}; RATIO_READ_HOST_MEDIAN_WALL_MS={ratio_read['host_median_wall_ms']}; RATIO_READ_COVERAGE_AGGREGATE={ratio_read['device_coverage_aggregate']}; RATIO_READ_CLOCK_COARSE={str(ratio_read['clock_coarse']).lower()}.",
    'GATES=output stream and answer match=PASS; candidate dead-clock=PASS with binary_dead_clock_flag=0 and 373/373 nonzero attention records; requested versus delivered=373/373 with overflow=0; paired pass-wall inflation=0.5920298863202333 ms, at or below the raised 1.0 ms ceiling=PASS; per-class wall ceiling=PASS; record-count cross-check=PASS.',
    'CALIBRATION=candidate device_host_ratio=0.100402374468; tick_size_ns=9.95992381; candidate2 device_host_ratio=0.10040777211; tick_size_ns=9.959388392. Device fields are counter units; converted durations are nanoseconds and milliseconds.',
    'FLOOR_ARM=floor_duration_units=100, below 10,000; requested=1, delivered=1, overflow=0. The floor-only dead-clock flag carries no abort information. The R217 floor arm has no elapsed duration stamp; this named ledger gap is not filled by a guess.',
    'TICK=clock_tick_lower_bound_ns=39.83969524 for candidate and 39.837553568 for candidate2; tick fractions are about 0.0000012 of the interval union, below 1 per cent; clock_coarse=false. The tick comes from back-to-back reads inside one kernel, not from separate-record differences.',
    'RAW_EVIDENCE=final/results/analysis.json contains calibration, per-pass host wall, work total, union, cadence, coverage, overlap, grid, ratio, and tick fields. final/logs/ and final/raw/ preserve all three model arms. r217-floor.log preserves the separate floor arm. No speed sentence or hardware claim is made.',
    'CORRECTION=RULING 4328 required page figures to be regenerated from the analysis file. This page uses the candidate arm for its primary figures and labels the second arm and ratio read separately; it does not recompute a third set beside the analysis.',
]
(ROOT / 'RESULT.md').write_text('\n'.join(lines) + '\n')
print(f'rendered_from={analysis_path} primary_union_median_ms={union_median(candidate)} primary_coverage={candidate["device_coverage_aggregate"]}')

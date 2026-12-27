# R255 candidate-state result

Status: VOID_AS_EXECUTED. Recomputed evaluation: VOID_AS_EXECUTED. Selftest: {'known_good': 'PASS', 'planted_bad': 'PASS'}. Cause: UNNAMED.
Session start=2026-12-23T13:10:44Z done=2026-12-23T13:10:46Z.

## Arm terminal

- S6-HEAD: rc=1 median_ms=None spread_ms=None status=GATE_FAIL identity=NOT_APPLICABLE_REFERENCE error=FileNotFoundError: [Errno 2] No such file or directory: '/var/tmp/r255-reference-cwd'
- S1-1: NOT_RUN
- S1-2: NOT_RUN
- S1-3: NOT_RUN
- S1-4: NOT_RUN
- S2: NOT_RUN
- S3-1: NOT_RUN
- S3-2: NOT_RUN
- S3-3: NOT_RUN
- S3-4: NOT_RUN
- S4-1: NOT_RUN
- S4-2: NOT_RUN
- S5-ON: NOT_RUN
- S5-OFF: NOT_RUN
- S6-TAIL: NOT_RUN

## Disjunctive reads

- a: {"condition_met": false, "outcome": "VOID_AS_EXECUTED"}
- b: {"condition_met": false, "outcome": "VOID_AS_EXECUTED"}
- c: {"condition_met": false, "outcome": "VOID_AS_EXECUTED"}
- d: {"condition_met": false, "outcome": "VOID_AS_EXECUTED"}
- e: {"condition_met": false, "outcome": "VOID_AS_EXECUTED"}
- f: {"condition_met": false, "outcome": "VOID_AS_EXECUTED"}
- g: {"condition_met": true, "invalid_arms": ["S6-HEAD", "S1-1", "S1-2", "S1-3", "S1-4", "S2", "S3-1", "S3-2", "S3-3", "S3-4", "S4-1", "S4-2", "S5-ON", "S5-OFF", "S6-TAIL"], "outcome": "ARMS_EXCLUDED"}

## Provenance

- Recomputed artifact: analysis-recomputed.json. Stored analysis: analysis.json.
- Decode: FROZEN. Anchors: UNCHANGED. vLLM: UNTOUCHED. PR: UNCHANGED. No percentage is published from this round.


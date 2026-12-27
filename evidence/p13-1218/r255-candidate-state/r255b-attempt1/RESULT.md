# R255b candidate-state result

Status: VOID_AS_EXECUTED. Recomputed evaluation: VOID_AS_EXECUTED. Selftest: {'known_good': 'PASS', 'planted_bad': 'PASS', 's3_counter': 'PASS', 'reference_absent': 'PASS'}. Cause: UNNAMED.
Session start=2026-12-23T13:22:55Z done=2026-12-23T13:33:44Z.

## Arm terminal

- S1-1: rc=0 median_ms=127.70013604313135 spread_ms=14.809847809374332 status=COMPLETE identity=MATCH error=None
- S1-2: rc=0 median_ms=127.85952794365585 spread_ms=14.46468592621386 status=COMPLETE identity=MATCH error=None
- S1-3: rc=0 median_ms=127.53032497130334 spread_ms=10.007580043748021 status=COMPLETE identity=MATCH error=None
- S1-4: rc=0 median_ms=127.73326109163463 spread_ms=14.428640715777874 status=COMPLETE identity=MATCH error=None
- S2: rc=0 median_ms=130.18008205108345 spread_ms=14.730456052348018 status=COMPLETE identity=MATCH error=None
- S3-1: rc=0 median_ms=128.7018449511379 spread_ms=14.288896694779396 status=NULL identity=MATCH error=R255_S3_COUNTER_GATE
- S3-2: rc=0 median_ms=128.51188401691616 spread_ms=9.999637957662344 status=NULL identity=MATCH error=R255_S3_COUNTER_GATE
- S3-3: rc=0 median_ms=128.4858260769397 spread_ms=14.750321861356497 status=NULL identity=MATCH error=R255_S3_COUNTER_GATE
- S3-4: rc=0 median_ms=128.08991502970457 spread_ms=10.370972799137235 status=NULL identity=MATCH error=R255_S3_COUNTER_GATE
- S4-1: rc=0 median_ms=137.30841595679522 spread_ms=3.005199134349823 status=GATE_FAIL identity=OUTPUT_MOVE error=R255_IDENTITY_OR_CLOSURE_GATE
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
- g: {"condition_met": true, "invalid_arms": ["S4-1", "S4-2", "S5-ON", "S5-OFF", "S6-TAIL"], "outcome": "ARMS_EXCLUDED"}
- h: {"condition_met": false, "outcome": "VOID_AS_EXECUTED"}
- i: {"condition_met": false, "outcome": "VOID_AS_EXECUTED"}

## Provenance

- Recomputed artifact: analysis-recomputed.json. Stored analysis: analysis.json.
- Decode: FROZEN. Anchors: UNCHANGED. vLLM: UNTOUCHED. PR: UNCHANGED. No percentage is published from this round.


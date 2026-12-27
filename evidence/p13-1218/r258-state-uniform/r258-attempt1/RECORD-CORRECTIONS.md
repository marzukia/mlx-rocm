# RULING-4380 record corrections

Status: BANKED. No card or re-run was performed for this correction. Original analyzer cells remain visible in analysis-recomputed.json.

## R258a

- Original cells: {"a_median_ms": 128.95023392047733, "b_median_ms": 128.72354045975953, "d_ms": 0.22669346071779728, "outcome": "NONSTATIONARY", "protocol_conclusion": "WITHHELD_NONSTATIONARY"}
- Corrected cells: A stat 129.130468 ms, B stat 129.096315 ms, D +0.034153 ms; read (i)=PROTOCOL_UNIFORM; protocol_conclusion=WITHHELD_NONSTATIONARY.
- The all-12 figure is labelled CONTEXT_ONLY_CONTAINS_PREFILL_REPETITION and is not the graded partner.

## R258b

- Original cells: {"e_ms": -0.04711444489657879, "outcome": "CROSS_SESSION_CONTEXT", "rotation_flip_ms": 2.1595777943730354, "round_differences_ms": [-1.1251089163124561, 1.0344688780605793], "underlying_read_outcome": "NULL_CAP_OVERRIDE_FAILED"}
- Corrected cells: round differences -1.125109 and +1.034469 ms; median -0.045320 ms; order flip 2.159578 ms; outcome NO_DETECTABLE_CAP_EFFECT_WITHIN_ORDER_TERM.
- Sizing closes as CLOSED_BOUNDED_NEGATIVE_BUYS_NO_TIME; no stronger causal label is permitted.
- Satisfiable witness: cap=6272581632, steady hits=125, evictions=0, resident_entries=125, resident_bytes=6272581632; effective_cap is unpopulated on the env-override path.

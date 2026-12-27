# R259 result

Status: COMPLETE. Recomputed evaluation: EVALUATED. Recomputation match: true. Verification: PASS.
Session start=2026-12-23T14:47:16Z done=2026-12-23T15:05:56Z.

## Reads

- R259: {"all_pairs_same_sign": true, "context_46ms": false, "label": "CACHE_STATE_BUNDLE", "median_pair_difference_ms": 50.5527809727937, "order_term": "ROTATED_PAIR_ORDER", "outcome": "RANGE_WITH_ORDER_TERM", "pair_difference_spread_ms": 3.885361133143306, "pair_differences": [{"base": "R259-BASE-1", "max": "R259-MAX-1", "max_minus_base_ms": 51.15783307701349, "pair": "R259-1", "sign": 1}, {"base": "R259-BASE-2", "max": "R259-MAX-2", "max_minus_base_ms": 50.95946788787842, "pair": "R259-2", "sign": 1}, {"base": "R259-BASE-3", "max": "R259-MAX-3", "max_minus_base_ms": 50.287562888115644, "pair": "R259-3", "sign": 1}, {"base": "R259-BASE-4", "max": "R259-MAX-4", "max_minus_base_ms": 50.5527809727937, "pair": "R259-4", "sign": 1}, {"base": "R259-BASE-5", "max": "R259-MAX-5", "max_minus_base_ms": 47.27247194387019, "pair": "R259-5", "sign": 1}], "pair_set_complete": true, "point_allowed": false, "publication": "RANGE_WITH_ORDER_TERM", "range_ms": [47.27247194387019, 51.15783307701349], "sign_count": {"negative": 0, "positive": 5, "zero": 0}, "uncertainty_ms": null, "valid_pair_count": 5, "void_pairs": []}
- R259B: {"baseline_median_ms": 128.62605205737054, "cache_state_bundle": true, "e_ms": -1.3991279993206263, "fixed_median_ms": 127.22692405804992, "fixed_steady_evictions": [0, 0, 0, 0, 0, 0, 0, 0, 0], "fixed_steady_hits": [125, 125, 125, 125, 125, 125, 125, 125, 125], "identity_void_arms": [], "null_baseline_arms": [], "null_cap_arms": ["R259B-FIXED"], "outcome": "NULL_CAP_OVERRIDE_FAILED", "pair": "R259B", "per_repetition_effective_cap": [0, 0, 0, 0, 0, 0, 0, 0, 0, 0], "read_a": {"condition_met": false, "outcome": "NOT_MET"}, "read_b": {"condition_met": false, "label": "CAP_SIZE_PLUS_POLICY", "outcome": "NOT_MET"}, "read_c": {"condition_met": false, "outcome": "NOT_MET"}, "read_d": {"condition_met": false, "outcome": "NOT_MET"}, "read_e": {"condition_met": true, "outcome": "NULL_CAP_OVERRIDE_FAILED", "rerun": "NO"}, "read_f": {"condition_met": false, "outcome": "NOT_MET", "speed_sentence": "NOT_APPLICABLE"}, "sizing_question_status": "UNJUDGED", "speed_sentence": "WITHHELD", "void_pairs": [{"pair": "R259B", "reason": "IDENTITY_OR_COUNTER_GATE"}]}

## Provenance

- Recomputed artifact: analysis-recomputed.json. Stored analysis: /srv/fleetwork/work/r253-count/evidence/p13-1218/r258-state-uniform/r259-rotated-bundle/r259-attempt2/analysis.json.
- Decode: FROZEN. Anchors: UNCHANGED. vLLM: UNTOUCHED. PR: UNCHANGED.
- Reconciliation: payload_files=69 manifest_lines=69 match=true.

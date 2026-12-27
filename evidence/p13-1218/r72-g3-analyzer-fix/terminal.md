# G3 analyzer fix terminal

STATUS: ANALYZER_FIX_VERIFIED. No GPU run was made for this fix.

- Null dry case: the prior mistral process-2 payloads produce `NO_BOARD_BASELINE`, `pair_skipped=true`, and `gate_fired=false`; dry rc=3.
- Value-mismatch dry case: the round-5 phi4 board and candidate values produce `FAIL_G1_EXTENDED` with real `identity_mismatch_*` errors; dry rc=1.
- Synthetic full-battery test: dead board process-2 pairs are skipped after complete pairs exist. The analyzer reports no identity mismatches for those pairs and reaches `PACKED_READ_CLASS_DELETE` when the required board deaths are present.
- Runner: complete-pair counts are tracked per face. A dead-arm pair is skipped only after at least one complete pair for that face; otherwise the session stops with `NO_BASELINE`.
- Next action: run the fresh full G3 battery with the fixed analyzer and runner. The prior G3 bank is unchanged.

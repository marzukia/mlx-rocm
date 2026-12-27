# R167 inherited-measurement sweep

STATUS: BANKED_FOR_CLOUDY_REVIEW; LABEL=OUT_OF_CONTRACT_INHERITED; COUNT=120
STEADY_INHERITED_MEASUREMENT_COUNT=114; ROUTE_UNVERIFIED_COUNT=0; NOT_INHERITED_COUNT=111
QUOTED_GATE_CHANGELOG_ROW_COUNT=40; CONTRACT_REFERENCE_ROW_COUNT=5

The count is deduplicated per-arm measurements, not raw/results copies. A measurement is included only when its provenance matches the source contract and its own log or session evidence shows the R159 route or the 16,384-byte allocation. Route-unverified records are preserved separately.

Pointers: analysis.json, unverified.json, GATE-CHANGELOG-ROWS.md, out-of-contract-commits.txt. Existing raw banks are unchanged.

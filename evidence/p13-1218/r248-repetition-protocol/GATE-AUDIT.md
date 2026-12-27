# Digest gate audit

- Brief digest-count gate: NONE.
- Attempt 2 observed log: expected_from_observed_log=4; captured_count=13; pass=false.
- Attempt 2 did not serialize the captured list. `capture-audit.json` names all 13 source positions; indices 0-3 contain preserved digests and indices 4-12 are marked NOT_SERIALIZED rather than invented.
- Corrected gate: expected_from_observed_log=4; captured_count=4; pass=true.
- Planted bad case: expected_from_observed_log=4; captured_count=3; pass=false; resolved_commands=5.

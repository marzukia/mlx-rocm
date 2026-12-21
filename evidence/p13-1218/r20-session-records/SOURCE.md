# R20 session-record provenance

Source box inspection at 2026-12-21T10:05:38Z and recheck during this record bank. Remote paths are represented with <HOME>.

- <HOME>/r20-build-attempt1/build.env is banked at r20-build-attempt1/build.env.
- <HOME>/r20-admission-attempt1/session.env is banked at r20-admission-attempt1/session.env.
- <HOME>/r20-contingency-attempt1 contains control.log only and has no session.env.
- <HOME>/r20-contingency-attempt2 contains arm logs, JSON, and last_logits.npy files and has no session.env.

The missing contingency records remain UNSOURCED_FOR_SESSION_TIME. No timestamps were inferred from modification times. Cloudy’s modification-time inspection gives a 3 min 52 s upper bound, not a measurement. The ledger uses only records with start_epoch and elapsed_s. The R20b run writes its own session.env and phase records separately.

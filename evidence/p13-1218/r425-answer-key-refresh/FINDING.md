# R425 answer-key refresh

- Tokenization gate PASS: unwrapped 996 tokens / 13dfa6fb; chat-wrapped 1005 tokens / c0bbac32. The PR board artifact proves chat-wrapped is graded.
- Reference and PR-build first eight tokens match: [90700, 8340, 25, 271, 16, 13, 220, 2972]. Both generated 512 tokens.
- The full reference and PR-build streams first differ at token index 20; their score checksums are fd030a3c69446bc277db5aa59ede25ca02ae1e97e41e75e2b4558b446c48ef87 and 05add9c36cec79f8c7e62c7d23e300174eb85a2a0d472dcd368e1c69c4f20c8a.
- answer-key-new.json uses the PR-build stream. answer-key-old.json and reference-answer-key.json preserve the old and reference regimes.
- Phi4 invariance PASS: logits db90f0326f0b0c001bde9c943805ac8646ecc875015cd7b23486d16c145c2fc4 and stream adc48af7fc0a03dc.
- Anti-8-ms comparison PASS on every axis. Old prefill 240.37451948970556 ms; new prefill 242.6429664483294 ms; residual 2.2684469586238265 ms is labelled session state.
- Frozen anchor RATE table unchanged; no percentage moved.

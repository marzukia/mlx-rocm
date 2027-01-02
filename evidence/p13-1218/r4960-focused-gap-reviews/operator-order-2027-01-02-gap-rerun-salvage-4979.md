# Operator order — run 4979 salvage continuation

Source: piboy fleet message `17472` relaying operator msgId `1588756267428745278`. Verbatim: “remove the token budget now and let you finish”.

Corroboration: operator channel msgId `1588756648669749281`: “Run with no token limit this is absurd”.

Scope: self-dispatch one continuation from `fleetwork-salvage/4979` at `3f2942585e9a52c9eb98e1ff871f6b468b773dcf` with `limits.token_budget=null`, `wall_timeout=null`, and `memory_max=12G`; preserve the existing branch and card work. Do not wait for another operator decision. This does not change anchors, gates, answer key, merge, deploy, database, remote history, or vLLM.

Related: run 4979 and RULING-4979.

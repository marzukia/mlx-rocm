# COPE-4652 addendum

RULING-4644 voids RULING-4642 as a gate closure. The raw battery measurements remain banked data.

- All 42 result JSONs have `valid=true` and `stream_bank_match=false`. The `42/42 rc=0` statement does not clear the required score gate.
- The universal paired-3-SE claim is false. `llama32-3b` has paired delta `+1.469568349 ms` against `1.393507277 ms` 3-SE. `mistral-7b` has `+8.514428822 ms` against `8.246617150 ms` 3-SE.
- The three-arm gemma attribution remains supported: floor-revert minus floor-current is `-24682.228560 ms` with `147.757235 ms` 3-SE; floor-revert minus candidate is `+9.994949 ms` with `58.925834 ms` 3-SE.
- The 80% floor remains unmet on five of seven faces. The n/10 manifest check is structural provenance validation, not a decode-floor pass.
- No gate, anchor, answer-key, merge, deploy, or vLLM change is made by this addendum.

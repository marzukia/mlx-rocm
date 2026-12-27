# R291 qwen35 attribution

STATUS=COMPLETE. The card ran eight processes in one holder session: six qwen35-4b processes, three on each wheel, plus two phi4-mini wheel-identity controls. Actual active card elapsed was 97 seconds. There were zero deaths and zero allocator-counter failures.

The pull-request wheel and candidate wheel both produced qwen35-4b digest `692de18e769cf3184c407587afd1dc60b7fbf6038d25d58418edb78f1966d373`. The stored pin digest was `eed7f4d0a40320b6510af287af01b906c4c7133ce9e672c8c969f794f66ea5df`. Fixed read (a) therefore fired: `PIN_STALE_CHANGE_EXONERATED`. The phi4-mini control digest matched `adc48af7fc0a03dc61fd2322b23ee53bd6b0a3f47bb8be235a6fc271d7e83c15` on both wheels.

The yardstick medians were 90.3655 ms at start and 90.947 ms at end. Offsets from the named noon pair were -0.9015 ms and -0.446 ms; the wall column remained comparable. No percentage or gate verdict is computed in this report.

The first finalizer returned `INSTRUMENT_FINDING` because it compared the launcher release string with an integer. The raw card and all process results were unchanged. The finalizer was corrected and rerun without another card; the original finalizer outputs are preserved with `finalizer-attempt1` names. The corrected finalizer returned `COMPLETE` and the bank checksum verification passed.

Raw bank: `evidence/p13-1218/r291-qwen35-attribution/attempt1/`. Persistent copy: `<JIMMY_HOME>/reports/r291-attempt1-20261224/`.

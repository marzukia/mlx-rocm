# Gate 9 pre-registration

- Source order: `evidence/p13-1218/r454-g8b/BRIEF-GATE-9.md` and Cloudy RULING-4522. Diagnostic work only; no operator tap is requested.
- Frozen row: phi4-mini, `gen_n=512`, `eval_ms=4584.753`, printed rate `111.7 tok/s`, build `b1-f10ff3b`, GGUF `Phi-4-mini-instruct.Q8_0.gguf`, GGUF MD5 `638ab78d9a60d636c768b0f0dbf9dcf7`, prompt SHA `d28eebdebd0506d676e1eda51a4d2638e4ec5769f18eb9fac5ac7199a1a0dbbc`.
- Reference engine: `<HOME>/llama.cpp/build-rocm/bin/llama-cli`, version banner `1.1.1-dev (build 1, commit f10ff3b)`. The exact anchor-form command is the CLI with `-m <GGUF> -p <identity prompt> -n 512 --temp 0 -ngl 99 -t 8 -v`; the prompt file SHA is checked before the first timed start.
- Start 1 reproduces the anchor row. The pre-registered kill condition is an achieved decode rate outside 2.0 per cent of `111.7 tok/s`; a failure publishes `PROBE_NOT_MATCHED`, draws no comparability conclusion, and stops.
- Start 2 runs only after a start-1 match and captures the tool's prompt and evaluation timing split verbatim. Start 3 runs only if the reference build offers a decode-timing variant that skips or isolates token sampling; otherwise it records `NO_SAMPLING_SPLIT_AVAILABLE` and stops.
- Cost bound: three starts, one face, expected inside two minutes, one GPU holder, no build. The anchor table and every board row remain unchanged.
- Pre-flight passed: GGUF MD5 matches, prompt SHA matches, model size `4084611040` bytes, and the `f10ff3b` version banner is present.

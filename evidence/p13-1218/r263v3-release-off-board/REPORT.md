# R263v3 release-off board result

Tracked head `b71709fd4bfff6c891ef1d4033e3f59394a7f1a7`; attempt 2; `MLX_ROCM_PREFILL_CACHE_RELEASE=0`; `gen_tokens=0`. Wheel MD5 `7f741814096164ab1883328c11882965`; installed generator MD5 `b6d0fc6763a7cabedff830e8ea7ab1e7`; installed cache MD5 `b42ec192015b9ec61f8645eed49922f7`. Terminal result: `BOARD PASS_FACES=5/7 run_rc=1`; no anchor percentage is computed here.

## Face results

- `phi4-mini`: PASS; median `132.926 ms`; spread `52.376 ms`; evictions `0`; `cache_peak=6,272,581,632 B`; `rc=0`.
- `gemma-4-e4b`: PASS; median `163.731 ms`; spread `4.174 ms`; evictions `0`; `cache_peak=0`; `rc=0`.
- `llama31-8b`: DIFFERENT_STATE; steady median `259.631 ms`; spread `3.197 ms`; evictions `219` per repetition; `cache_peak=8,707,375,104 B`; `rc=2`; `valid=False`.
- `nemotron-e4b`: PASS; median `164.549 ms`; spread `4.883 ms`; evictions `0`; `cache_peak=0`; `rc=0`.
- `qwen35-4b`: PASS; median `245.952 ms`; spread `5.206 ms`; evictions `0`; `cache_peak=0`; `rc=0`.
- `llama32-3b`: PASS; median `115.855 ms`; spread `3.929 ms`; evictions `0`; `cache_peak=5,448,400,896 B`; `rc=0`.
- `mistral-7b`: DIFFERENT_STATE; steady median `291.168 ms`; spread `20.855 ms`; evictions `219` per repetition; `cache_peak=8,707,375,104 B`; `rc=2`; `valid=False`.

## RULING-4394 decision input

- The two over-cap faces remain in a different allocation state with the extra release disabled. Each records `219` evictions per repetition and `cache_peak=8,707,375,104 B`, with `rc=2`.
- Therefore deletion is not the whole fix under RULING-4394 item 3. The extra call becomes conditional per face, with the failing byte count `8,707,375,104 B`, pending Cloudy's ruling.
- The five passing faces have zero evictions. Their results remain subject to Cloudy's anchor grading; this bank does not assign percentages.

## Provenance and controls

- The P7 patch remains installed after the board. The resolved generator still contains the P7 marker and has MD5 `b6d0fc6763a7cabedff830e8ea7ab1e7`; every face explicitly resolved `release=0`. No revert was performed.
- Only scrubbed top-level outputs were copied; the raw directory was excluded. All 17 copied files match the remote manifest digests. The manifest's comment and provenance lines are not digest entries.
- The copied files have zero persona-scan hits. This bank records the board result and does not change an anchor, decode setting, vLLM, or PR #14.

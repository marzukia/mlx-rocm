# Inline mlx-rocm PR #23 decode terminal - llama31-8b

VERDICT: MEASURED / CLEAN PROBE TERMINAL; NOT A GATE PASS. PR #23 REMAINS HOLD.

## Provenance

- Operator order: 1587104274922602497. Exact PR head: `1aea7c32ca6caf222461c09082c18c3a3a0e1d02`.
- Neon worktree: `/var/tmp/jimmy-inline-1aea`; verified head matches the PR head. Final worktree is clean and `git diff --check` returned `0`.
- Built `libmlx.so` MD5: `f0a1fd2032a2e91aee45008b51fe141e`.
- Probe: `/var/tmp/r453c-4645/r452_decode_probe.py`; raw JSON: `/home/jimmy/reports/mlx-rocm-inline-1aea7c32-llama31-8b-unprofiled.json` (MD5 `81675c066c9d8977fbdc5cb64bcfe12b`); raw log: `/home/jimmy/reports/mlx-rocm-inline-1aea7c32-llama31-8b-probe.log` (MD5 `33e05123b0dc01fd33558dd980605752`).

## Measured result

- Probe terminal: `rc=0`; `valid=true`; `complete=true`; `stream_stable=true`; `counter_layout_valid=true`; instrument provenance `PROVEN`.
- Three repetitions were requested. The cold repetition measured `100.993632 tok/s` and is context only. The two steady repetitions measured `86.871499` and `86.883520 tok/s`.
- Steady median: `86.877509 tok/s`; median decode wall: `5317.832029 ms`; spread: `0.735864 ms`.
- Post speed: `86.877509 tok/s` = `83.616467%` of the frozen llama31-8b anchor `103.9 tok/s`.
- Pre context only, from the prior bank and not a new pre measurement: `86.762464 tok/s` = `83.505740%` of the same anchor.
- Full-stream result: `stream_stable=true` across all three repetitions; observed stream SHA `356dd8d92938eef9`. `stream_bank_match=false`; this probe has no banked stream SHA for llama31-8b.
- Output gate: `count=8`; logits SHA-256 `aaead43446e7136bde695ef086745f90b04fed124f5a899d232c8e3ff5fa733f`; last-logits shape `[1, 128256]`; dtype `float32`. No new reference-logits comparison was run. The exactness gate remains unchanged and C13 remains blocked.

## Scope

No anchor, exactness-gate, answer-key, board-row, merge, deploy, database, history-rewrite, pool-dispatch, hall-monitor, or vLLM change. PR #23 remains **HOLD**.

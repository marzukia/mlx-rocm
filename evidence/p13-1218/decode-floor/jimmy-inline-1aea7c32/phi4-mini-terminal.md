# Inline mlx-rocm PR #23 decode terminal - phi4-mini

VERDICT: MEASURED / CLEAN PROBE TERMINAL; NOT A GATE PASS. PR #23 REMAINS HOLD.

## Provenance

- Operator orders: 1587094292248141907 and 1587095952760774697. Exact PR head: `1aea7c32ca6caf222461c09082c18c3a3a0e1d02`.
- Neon worktree: `/var/tmp/jimmy-inline-1aea`; verified head matches the PR head. Final worktree is clean and `git diff --check` returned `0`.
- Successful ROCm build used `MLX_BUILD_ROCM=ON`, `CMAKE_HIP_ARCHITECTURES=gfx1201`, `rocwmma_DIR=/opt/rocm/lib/cmake/rocwmma`, and `CMAKE_PREFIX_PATH=/opt/rocm`; build script returned `0`.
- Built `libmlx.so` MD5: `f0a1fd2032a2e91aee45008b51fe141e`.
- Probe: `/var/tmp/r453c-4645/r452_decode_probe.py`; raw JSON: `/home/jimmy/reports/mlx-rocm-inline-1aea7c32-phi4-mini-unprofiled.json` (MD5 `d95cdd56c04f0b0bff533737618ea36b`); raw log: `/home/jimmy/reports/mlx-rocm-inline-1aea7c32-phi4-mini-probe.log` (MD5 `4915b17ae4056f078f381af93b6fed2c`).

## Measured result

- Probe terminal: `rc=0`; `valid=true`; `complete=true`; `stream_stable=true`; `counter_layout_valid=true`; instrument provenance `PROVEN`.
- Three repetitions were requested. The cold repetition measured `99.848737 tok/s` and is context only. The two steady repetitions measured `89.408767` and `89.594598 tok/s`.
- Steady median: `89.501586 tok/s`; median decode wall: `5709.396021 ms`; spread: `11.854362 ms`.
- Post speed: `89.501586 tok/s` = `80.126756%` of the frozen phi4-mini anchor `111.7 tok/s`.
- Pre context only, from the prior bank and not a new pre measurement: `74.098668 tok/s` = `66.337214%` of the same anchor.
- Full-stream result: `stream_stable=true` across all three repetitions. `stream_bank_match=false` against the frozen banked stream SHA `3cb65cad26f0a517`; observed stream SHA is `58e53916347f3df2`.
- Output gate: `count=8`; logits SHA-256 `84b883eeb91365d5908537f3fb0bf49005ecb425af8da4e51089ecb0154f7a60`; last-logits shape `[1, 200064]`; dtype `float32`. No new reference-logits comparison was run. The exactness gate remains unchanged and C13 remains blocked.

## Scope

No anchor, exactness-gate, answer-key, board-row, merge, deploy, database, history-rewrite, pool-dispatch, hall-monitor, or vLLM change. PR #23 remains **HOLD**.

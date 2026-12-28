# Inline RULING-4744 record-branch decode terminal

VERDICT: MEASURED / CLEAN PROBE TERMINAL; NOT A GATE PASS. PR #23 REMAINS HOLD.

## Provenance and protocol

- Operator and ruling scope: RULING-4744 and orders 1587094292248141907, 1587095952760774697, and 1587104274922602497.
- Record-contained head: `266a2c795a6860804bf8c704f20d959e5523b700`; named base: `49898b4e1a185f6b8d4cb999577532cb79140dc1`.
- Neon head worktree: `/var/tmp/jimmy-record-head`; base worktree: `/var/tmp/jimmy-record-base`. Both heads were verified, both worktrees were clean, and `git diff --check` returned `0`.
- Head wheel MD5: `345db62691af5653df653d84b1d12b2f`; base wheel MD5: `867b1ce4ce18ccfef7fa6ffff855f750`.
- Counter-tolerant probe: `/var/tmp/jimmy-record-probe.py`, MD5 `2ec83adeaf5ef9efb356f46915bebdb6`.
- Measurement completed with `fail=0` at `2026-12-28T21:18:35Z`. All 20 expected per-arm probe JSONs are present.
- Raw evidence directory: `/home/jimmy/reports/mlx-rocm-record-inline-1798490986`; analysis: `analysis.json` in that directory.

## Measured results

- phi4-mini base leg: median `23.293426 tok/s` = `20.853560%` of the frozen `111.7 tok/s` anchor; spread `0.025903 tok/s`.
- phi4-mini head leg: median `89.370580 tok/s` = **80.009472%** of the frozen `111.7 tok/s` anchor; spread `0.276935 tok/s`.
- phi4-mini paired head-minus-base median: `66.061039 tok/s`; spread `0.279287 tok/s`.
- llama31-8b base leg: median `24.069176 tok/s` = `23.165713%` of the frozen `103.9 tok/s` anchor; spread `0.038753 tok/s`.
- llama31-8b head leg: median `86.794223 tok/s` = **83.536307%** of the frozen `103.9 tok/s` anchor; spread `0.358803 tok/s`.
- llama31-8b paired head-minus-base median: `62.722354 tok/s`; spread `0.320050 tok/s`.
- Base-leg percentages are context only and are not presented as a pre-to-post delta headline.
- Each face and arm has five separate processes. Every process has five steady repetitions; all validity, completeness, stream-stability, counter-layout, repo-head, wheel, and output-gate checks passed.
- Full token streams match across base and head for all five pairs on both faces. `stream_bank_match=false` for every arm. Logits comparisons fail across arms on both faces; no exactness-gate change was made.
- phi4-mini logits SHA-256: base `685cc7e158729029d15838638f040c3d3d33ffcd7387f5a779ab6dac3a02b393`; head `84b883eeb91365d5908537f3fb0bf49005ecb425af8da4e51089ecb0154f7a60`.
- llama31-8b logits SHA-256: base `e4ec44f2bba7b828eecbf3504255bce8e6521afe4bc2818544d755ec6d5720bd`; head `aaead43446e7136bde695ef086745f90b04fed124f5a899d232c8e3ff5fa733f`.

## Scope

No anchor, exactness-gate, answer-key, board-row, merge, deploy, database, history-rewrite, pool-dispatch, hall-monitor, or vLLM change. PR #23 remains **HOLD**.

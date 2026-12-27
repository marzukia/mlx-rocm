# Partial post-F3 structural screen

## Status

`PARTIAL_NOT_A_TERMINAL`. This bank preserves the stopped attempt; it is not a full battery or a gate pass.

## Protocol and provenance

- Screen started `2026-12-27T21:24:07Z` and was stopped at `2026-12-27T21:36:47Z` to run the required RULING-4644 GATE0b pair.
- Candidate wheel `258678eab6483d3b2f47af7492474aee`; revert wheel `b011fbe526268b7ae72b0bd0d8fc4e51`; probe `88b4a080791dde684dd0b4af1a1fc522`.
- Planned faces: `gemma-4-e4b` and `phi4-mini`; three rotated pairs and five route arms. Only four gemma pair-0 result JSONs completed. No phi4-mini arm completed.
- The two no-warp attempts produced no result JSON: one returned `rc=124`, and the other was interrupted at handoff. Their probe logs are retained.

## Completed arms

Rates are lane tok/s from the probe; percentages use the printed gemma anchor `107.8 tok/s`.

- Candidate: `60.7199494752 tok/s` = `56.3265%` of anchor.
- Revert on: `60.5981944915 tok/s` = `56.2135%` of anchor.
- Revert off (`MLX_QMV_NO_WIDE=1`): `46.2815311583 tok/s` = `42.9328%` of anchor.
- Revert off, no tiled: `46.2422189793 tok/s` = `42.8963%` of anchor.

## Paired reads from the single completed pair

- Revert on minus candidate: median `+15.855022 ms`, 3-SE `31.203796 ms`; inside noise.
- Revert off minus revert on: median `+2608.526838 ms`, 3-SE `4.763764 ms`; the wide-route effect exceeds 3-SE.
- Revert off, no tiled minus revert off: median `+9.910309 ms`, 3-SE `11.043042 ms`; inside noise.
- These are five steady reps from one pair, not the full three-pair board protocol. No universal seven-face claim is made.

## Output gates and artifacts

- All four completed JSONs have `valid=true` and `stream_stable=true`; all have `stream_bank_match=false` under the original probe's full-stream versus first-token key comparison. No score-gate clearance is claimed for this partial bank.
- `structural-screen-analysis.json` and `analyze.py` recompute the arm summaries and paired reads.
- Raw result JSONs, all six probe logs, `session.log`, and `scrub-manifest.json` are banked. `LOG-MANIFEST.json` records post-scrub MD5s and sizes.
- No gate, anchor, answer-key, merge, deploy, or vLLM change is made.

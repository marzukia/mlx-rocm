# R449 attempt 3 - stopped at Mistral op coverage

- Start: `2026-12-25T04:59:19Z`.
- Done: `2026-12-25T04:59:52Z`.
- Elapsed: 33 s; this stopped attempt counts as machine time spent.
- Result: stopped at the first failed gate; rc=1; per-run JSON files=6 of the requested 10.
- Phi4: five repetitions returned rc=0 and wrote five JSON files. The later battery-reproduction read found the steady median outside its own repeat spread; see `GATE-ANALYSIS.json`.
- Mistral: rep00 returned rc=2 with `op_coverage` failure; op coverage was 1.2323049001814883, cap nodes=551, launch equivalent=20370, and the streams were bit-identical.
- Floor-corrected partition coverage was 0.9619510069574634; the failed op-coverage gate prevented publication of a complete two-face partition. The derived battery-reproduction gate also failed for Phi4 and was not evaluable for Mistral because no steady repetition survived the cold exclusion.
- Process note: the amendment arrived at `2026-12-25T04:59:54Z`, after this attempt had finished. No attempt 4 was started.
- Evidence: `SESSION.log`, both face directories, logs, dot traces, and JSON files are preserved in this directory.

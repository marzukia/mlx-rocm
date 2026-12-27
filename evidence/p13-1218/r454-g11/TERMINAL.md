# R454 Gate 11 cause card

- OVERALL VERDICT: NEAR_TIE_REFUTED. Cause: Path-specific floating-point routes; the pre-registered run-to-run spread test does not confirm a near-tie argmax cause.
- SESSION: START 2026-12-26T07:53:29Z; DONE 2026-12-26T07:56:04Z; elapsed 155 s; bound 300 s; driver rc=0; four probe processes; four result files; stop=0.
- PRE-FLIGHT: all four fixed digests matched `PROVENANCE.json` and the Gate 5b control; packed word output OFF; recipe index zero; no build.
- COUNT: four OS probe processes, two full-window repeats of each of two paths per face, 16 path passes and 16 top-2 observations; no `NO_LOGITS_ACCESS`.

## Per-face verdicts

- gemma-4-e4b: NEAR_TIE_REFUTED (top2_pair_mismatch+margin_not_below_own_spread); index 110 of 512; prompt SHA-256 313a3374c999c3fb203ce7e6d6a58f60c876ab0413263a938a7ec18e6d97f6d3; Gate 10 stream match=true; current stream match=false; graded median margin=0.07897377014160156, spread=0.0; fast median margin=0.00289154052734375, spread=0.0.
- nemotron-e4b: NEAR_TIE_REFUTED (margin_not_below_own_spread); index 11 of 512; prompt SHA-256 313a3374c999c3fb203ce7e6d6a58f60c876ab0413263a938a7ec18e6d97f6d3; Gate 10 stream match=true; current stream match=false; graded median margin=0.12421798706054688, spread=0.0; fast median margin=0.30710792541503906, spread=0.0.
- qwen35-4b: NEAR_TIE_REFUTED (margin_not_below_own_spread); index 20 of 512; prompt SHA-256 c0bbac325506688509b86c553196904cb3710fd24dab9a9e64e575fe4160cde6; Gate 10 stream match=true; current stream match=false; graded median margin=0.03768730163574219, spread=0.0; fast median margin=0.0024471282958984375, spread=0.0.
- llama32-3b: NEAR_TIE_REFUTED (margin_not_below_own_spread); index 384 of 475; prompt SHA-256 913107d2dce66be9d38cb22edce4168530140319d50dfd447c401b300de1ff18; Gate 10 stream match=true; current stream match=false; graded median margin=0.003749847412109375, spread=0.0; fast median margin=0.0059490203857421875, spread=0.0.

## Raw top-2 observations

| face | path | repeat | step | top-2 token ids | raw float32 scores | margin | chosen token |
|---|---|---:|---:|---|---|---:|---:|
| gemma-4-e4b | graded | 0 | 110 | [3756, 5663] | [24.75214385986328, 24.67317008972168] | 0.07897377014160156 | 3756 |
| gemma-4-e4b | fast | 0 | 110 | [5663, 12167] | [24.52324104309082, 24.520349502563477] | 0.00289154052734375 | 5663 |
| gemma-4-e4b | graded | 1 | 110 | [3756, 5663] | [24.75214385986328, 24.67317008972168] | 0.07897377014160156 | 3756 |
| gemma-4-e4b | fast | 1 | 110 | [5663, 12167] | [24.52324104309082, 24.520349502563477] | 0.00289154052734375 | 5663 |
| nemotron-e4b | graded | 0 | 11 | [1816, 2864] | [22.857812881469727, 22.73359489440918] | 0.12421798706054688 | 1816 |
| nemotron-e4b | fast | 0 | 11 | [2864, 1816] | [22.850257873535156, 22.543149948120117] | 0.30710792541503906 | 2864 |
| nemotron-e4b | graded | 1 | 11 | [1816, 2864] | [22.857812881469727, 22.73359489440918] | 0.12421798706054688 | 1816 |
| nemotron-e4b | fast | 1 | 11 | [2864, 1816] | [22.850257873535156, 22.543149948120117] | 0.30710792541503906 | 2864 |
| qwen35-4b | graded | 0 | 20 | [6365, 2716] | [21.05453872680664, 21.0168514251709] | 0.03768730163574219 | 6365 |
| qwen35-4b | fast | 0 | 20 | [2716, 6365] | [21.07256507873535, 21.070117950439453] | 0.0024471282958984375 | 2716 |
| qwen35-4b | graded | 1 | 20 | [6365, 2716] | [21.05453872680664, 21.0168514251709] | 0.03768730163574219 | 6365 |
| qwen35-4b | fast | 1 | 20 | [2716, 6365] | [21.07256507873535, 21.070117950439453] | 0.0024471282958984375 | 2716 |
| llama32-3b | graded | 0 | 384 | [279, 264] | [22.213207244873047, 22.209457397460938] | 0.003749847412109375 | 279 |
| llama32-3b | fast | 0 | 384 | [264, 279] | [22.2105770111084, 22.204627990722656] | 0.0059490203857421875 | 264 |
| llama32-3b | graded | 1 | 384 | [279, 264] | [22.213207244873047, 22.209457397460938] | 0.003749847412109375 | 279 |
| llama32-3b | fast | 1 | 384 | [264, 279] | [22.2105770111084, 22.204627990722656] | 0.0059490203857421875 | 264 |

## Scope and delivery

- CAUSE ONLY: `candidate-table.json` has zero rows; all four faces remain ineligible until a separate measurement round.
- No anchor, board row, answer key, chart, PR, merge, or vLLM change is claimed. The fixed engine tree and wheel were not rebuilt.
- Raw originals remain on Neon under `/var/tmp/r454-g11-output`; this bank contains scrubbed copies. Hosted and mirror publication are verified separately after the record commit.

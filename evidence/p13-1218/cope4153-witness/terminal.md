# R52 / COPE 4153 BF16-representable witness

- VERDICT: DTYPE_STORY_DEAD. The pre-registered read stays in the 0.05-0.07 class; no f16-dequant card is supported by representability and the defect is elsewhere in the phi3 path.
- CPU-only phi4 419 prefill pair: exact mean_abs=0.05660729498283299, max_abs=0.563380903217876; pipe mean_abs=0.06546096856297538, max_abs=0.5803753795362354.
- Original f64, implicit-BF16 and explicit-BF16 references all have MD5 298a21642bc50d6e0190e69598ae6b6b. Every array comparison has max_abs=0, mean_abs=0 and different_values=0.
- Model file size is 4076012395 bytes; hidden-state MD5 is 326003060f435c162b7ec695fa12066a. The instrumented wheel MD5 is c23b6b484fece64dff1b337cc622a796 and the probe repo head is 94b019324f478b47f08fdb0d8a55c2675e7672c5.
- The float16 cache-format build hard gate is NOT_RUN. No cache_bytes_peak or before/after model-size equality is claimed without the build arms.
- Source logits: the exact and pipe probe records both have max_tokens=0 and token_count=0; their logits SHA-256 values match the witness accuracy records. Source paths are recorded in provenance.json.
- Scope: no engine change, GPU run, board, PR, or merge. Scopes 0.

Scope (Cloudy R53 acceptance): every error-versus-f64 number in this wave has a BF16-weight reference. MLX float64 dequantize returns values already rounded to the scale dtype; the witness is not true arithmetic. The accuracy ladder compares arithmetic paths, not distance from exact math. This scope applies to the 0.0566/0.0655 ladder and the 9.7–12.7x normalized contrast.

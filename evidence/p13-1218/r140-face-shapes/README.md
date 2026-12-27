# R140 face-shape evidence

`shapes.txt` contains one line per gauntlet face. `shapes.json` preserves the config values and the independent GGUF-header cross-check.

The table uses the explicit text-config `head_dim` when present. The GGUF cross-check separately reports `hidden_div_query`; it does not replace an explicit config head width. Layer counts absent from GGUF metadata are derived from the highest `blk.N` tensor index. Tied embeddings are determined from the config first, then weight/tensor presence as a fallback.

Graded prompt token counts come from `harness/pins/llama-anchors-9070xt-1209.json`; they are not inferred from the model files.

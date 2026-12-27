# R421 flag-read proof

- Source: `afaa0bfcf6fa43de405dd3f2386e86bfc5ae5eff` on `candidate/r418-v-double-buffer`; build completed in 178 s with rc 0 and config, symbol, and import gates PASS. Wheel MD5 is `3506ad2ea1166a84c2813ffe5f663fdf`.
- OFF produced 94 `[wmma-flag] MLX_FA_V_DOUBLE_BUFFER=0` lines; ON produced 94 `[wmma-flag] MLX_FA_V_DOUBLE_BUFFER=1` lines. Both arms exited 0 in 10 s.
- `OUTPUT-GATE.txt` records two PASS comparisons against the shipped control with logits SHA256 `db90f0326f0b0c001bde9c943805ac8646ecc875015cd7b23486d16c145c2fc4` and stream SHA `adc48af7fc0a03dc`.
- The `counter-arm` JSON is a counter-check artifact with `counter_block_status=UNRESOLVED`, `counter_layout_valid=false`, `valid=false`, and exit 2. The bank copy has no `output_gate` key; the raw JSON had `output_gate.status=DISABLED`, and the structural removal is recorded in `scrub-manifest.json`. It is not counted as an invariance comparison.
- See `VENUE-DEVIATION.md` for the pooled-worktree to record-worktree move and `RAW-FILE-LIST.json` for raw provenance.

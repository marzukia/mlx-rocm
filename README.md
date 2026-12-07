# mlx-rocm

ROCm backend for [MLX](https://github.com/mlx-project/mlx) — run MLX-format quantized models on AMD GPUs at native speed.

## Goals

1. **Correctness first.** A deterministic test harness gates every change:
   - validity — output is real, not rubbish (no NaN, no degenerate confidence, no token loops, and a pinned token stream every run must match byte-for-byte);
   - speed — prefill and decode measured separately, with a regression band against the pinned baseline;
   - answers — a 10-scenario gauntlet the model must answer correctly.
2. **Parity with llama.cpp.** The same gauntlet runs on llama.cpp (GGUF) and lands in the same report. The parity column is the end-state yardstick, proven not assumed.

## Layout

- `harness/` — deterministic test harness (gates, runner, manifest, reports)
- `harness/battery/` — pinned prompts, scenarios, needle filler (version-controlled; never regenerated)
- `harness/pins/` — pinned token streams + model hashes (set once, operator-approved)
- `harness/gauntlet.json` — the 10-model benchmark list (MLX + GGUF pairs)
- `scripts/` — build + PR evidence
- `reports/` — generated evidence (gitignored)

## Running the gauntlet

```sh
# one model (engine = the built MLX+ROCm stack)
python3 harness/run.py --model <hf-slug-or-dir> --out reports/<run>

# the full 10-model gauntlet, posts evidence to the current PR
scripts/pr_evidence.sh
```

Every run writes `run-manifest.json` (commit, library MD5s, model MD5, environment) and `report.md` (verdicts, numbers, scenario table). A PR without a fresh green evidence run is not merge-ready.

## Rules

- Greedy decoding only. Same tree + same pinned model = same tokens, always.
- No number without its manifest.
- MIT licensed.

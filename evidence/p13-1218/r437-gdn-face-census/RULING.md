# R437 acceptance

R437 ACCEPTED, verified by me at the artifact. `CENSUS.json` MD5 `4f10d7c762368fdd36d97e36488c3430` was read by me from `git show` at `6ea68a3b`. My own MD5 of record-branch `lane/qwen3_5.py.wired` is `af0ae3b9ec1d6efab05edaabd22ef1cb`, equal to the installed and dependency copies reported by the doer.

## Findings banked

- Exactly one of the seven graded faces carries gated-delta layers: `qwen3_5-4b` has 24 recurrent layers and 8 full-attention layers of 32.
- `gemma-4-e4b` and Nemotron-3.5-Bolt-E4B are the same model type: 42 layers, 7 full-attention layers and 35 sliding-window layers, with 0 gated-delta layers. The board note calling them the hybrid pair is SUPERSEDED as unmeasured. The four plain faces are unchanged.

## Dependency finding

The fused path is reached only through a patch to the model-reading library. The installed dispatch file MD5 `9a4481882df52bab06b7d2140723018c` equals `lane/gated_delta.py.wired`; the unpatched copy MD5 is `bbe8bf851dabf5815f56583ec8c90c6f`. That patch is NOT in the pull request, so on merge alone the new kernel is unreachable. The qwen35 gain was bought by engine plus patched dependency together.

## Name note

The kernel name is the shared core operation name: `mlx/backend/metal/gated_delta_update.cpp`, the CUDA primitives, and `python/src/fast.cpp` all use it. It is not a lane choice. The file header states the honest scope: shape-generic in head counts and dtypes, while the 64 KB local-storage limit pins it to key/value width 128.

## R438-R440 ruling row

R438/R439 ACCEPTED at `ef9e3dbd`; the bank's `MD5SUMS` returned 5 OK / 0 FAILED on a git-archive extraction. `lane/GDN-DEPENDENCY-PATCH.md` MD5 `ae20a24402cbf86cc73759eb54ccdf04` matches its manifest, and `lane/qwen3_5.py.orig` MD5 `d7b03b6ccfcb25458eed7a5884f04761` matches. The PR body carries the gated-delta dependency line.

The wired `qwen3_5` model file carries a second unshipped change: it replaces four 4-bit projection multiplies with one merged multiply on a dequantized bf16 copy built lazily at first call. The file states 4.93 ms/layer at about 13 TFLOP/s with N = 12352, and states that the merged path is NOT bit-exact because the tiling differs. For `qwen35-4b`, both board facts — speed and changed answers — were bought by unshipped library changes; the engine alone does not carry them. Existing verdict lines, percentages, gates, and anchors remain unchanged.

# R242b asset resolution

Status: RESOLVED on the card box. No build, vehicle substitution, or model substitution occurred.

## Interpreter and wheel provenance

Both banked wheels used `<HOME>/.venvs/mlx-rocm-p13/bin/python`. The path is a symlink to `/usr/bin/python3.14`; the resolved interpreter md5 is `2f792fd7c3a352b94162e8ceb943a0df`.

- Control wheel `637ff91e27b1ed966bec41335bd6e674`: `evidence/p13-1218/r236-seven-face-board/attempt1/session.log:4` prints the interpreter, control `PYTHONPATH`, and wheel md5 for `control-phi4-mini`; `control-phi4-mini.log:5` prints the same wheel md5 in the executed arm's `R70-ENV`. The control source is `<HOME>/r72-pr-control-20261222` at `ff7bb2589018cc079e375d65d5d44e89dc19fffc`, and `<HOME>/r72-pr-target-20261221/mlx/lib/libmlx.so` has the required md5.
- Candidate wheel `2c9dfd4e5611b5defd39e3d745d4c95d`: `evidence/p13-1218/r240-fp16-price/attempt1/session.log:3` prints the interpreter, candidate `PYTHONPATH`, and wheel md5; `warmup-pin-on-llama31.log:4` prints the same wheel md5 in the executed arm's `R70-ENV`. The R236 candidate arms independently confirm it at `evidence/p13-1218/r236-seven-face-board/attempt1/session.log:3` and `candidate-phi4-mini.log:5`. The candidate library is `/var/tmp/r230-lane/python/mlx/lib/libmlx.so` with md5 `2c9dfd4e5611b5defd39e3d745d4c95d`.

The wheels did not use different interpreter executables. They did use different source trees and `PYTHONPATH` values: the control uses `<HOME>/r72-pr-target-20261221`, while the candidate uses `/var/tmp/r230-lane/python`. R242 phase O uses the control environment, not the candidate environment.

## Bounded vehicle search

The search ran on the card box, not hydrogen. Every root was searched with `MAX_DEPTH=12`: `<HOME>`, `/home/cloudy`, `/home/frank`, `/home/jimmy`, `/var/tmp`, and `/tmp`. The sibling home roots were absent on the card box. The complete raw records are `asset-search-neon.txt` and `asset-search-neon-all.txt`; the latter md5-checks every GGUF and exact `llama-server` binary found in `<HOME>`, `/var/tmp`, and `/tmp`.

Required hits:

- Server md5 `3c1f5c632b780f3ec521526ed8a96f6b`: `<HOME>/llama.cpp/build-rocm/bin/llama-server`.
- GGUF md5 `638ab78d9a60d636c768b0f0dbf9dcf7`: `<HOME>/.cache/huggingface/hub/models--unsloth--Phi-4-mini-instruct-GGUF/snapshots/78eb92a46fc37e6b524df991ed9aca9bc6aa7b80/Phi-4-mini-instruct.Q8_0.gguf`.

Every server-binary candidate hit with its md5 is recorded in `asset-search-neon-all.txt`: `f2c9e6551df067d2053c665bbd730d04` at `<HOME>/llama.cpp/build/bin/llama-server`, `051d6fd11def855b329fa84ac4820b24` at `<HOME>/llama.cpp/build-rocm-p11b/bin/llama-server`, `2ce781e4ce56be56c8bb7c9539676599` at `<HOME>/llama.cpp/build-rocm-perf3/bin/llama-server`, `1be671467d9404f9a392f042ea506ff8` at `<HOME>/llama.cpp/build-rocm-perf2/bin/llama-server`, `3c1f5c632b780f3ec521526ed8a96f6b` at `<HOME>/llama.cpp/build-rocm/bin/llama-server`, and `53d2993d2b8664dce73939033c501d6a` at `<HOME>/llama.cpp/build-rocm-perf/bin/llama-server`. No other GGUF in the bounded all-GGUF search has the required md5.

## Command and resolved inputs

The bounded searches were executed through the card-box SSH target with `find ... -maxdepth 12` and `md5sum` on each candidate. The scrubbed search records preserve the roots, depth, paths, and hashes. The resolved R242 inputs are the exact paths above, `<HOME>/.venvs/mlx-rocm-p13/bin/python`, `<HOME>/r72-pr-control-20261222`, `<HOME>/r72-pr-target-20261221`, and `<HOME>/models/Phi-4-mini-instruct-q8full`.

Preflight result: all required inputs exist; the server and GGUF md5s match; the control source head and control library md5 match. R242 may continue without substituting a vehicle.

# Contributing to mlx-rocm

`mlx-rocm` is a ROCm port of MLX: the ROCm back end, the quantized matmul kernels, and the battery that measures them. The repository is maintained by one human operator with AI worker lanes, so the workflow described in [AGENTS.md](AGENTS.md) (operator orders, one lane per subject, evidence before claims, the board as the scoreboard) is what a contribution has to fit.

This file replaces the upstream MLX contributor guide text this repository inherited. The upstream guide addressed a large public community; the parts of it that are still true for this repository are kept below, and the parts that were inherited by accident (community meetups, the multi-maintainer review queue, "CI needs a maintainer approval to run") are gone.

## Build and install

`scripts/build.sh` is the one build path. It creates a uv-managed virtual environment, builds the ROCm package into it with the box toolchain, applies the prefill cache-release overlay, and smoke-imports `mlx.core` at the end.

- `MLX_ROCM_ARCH` sets the GPU architecture (default `gfx1201`)
- `JOBS` sets the parallel build level (default `nproc`)
- `VENV` sets the virtual environment path (default `~/.venvs/mlx-rocm`)
- `UV` names the uv binary used to create the environment

The resolved CMake flags of the build are written to `.build-flags.txt` next to the checkout, because the build configuration is part of a measurement's identity and is never assumed.

## Code style

Format before opening a pull request:

```shell
pip install pre-commit
pre-commit install
pre-commit run --all
```

The hooks pin clang-format for `.h` and `.cpp`, and black plus isort for python. The lane gates additionally require `ruff check` and `ruff format --check` to be clean on every python file a branch touches, so a branch that is black-clean and ruff-dirty is still a finding.

Comments follow the rules in [AGENTS.md](AGENTS.md): short, plain English, explaining the reason rather than the mechanic.

## Tests

`python3 python/tests/run.py` runs the upstream suite against the built package. It needs the build above; it does not run against a source-only checkout.

A branch reports the tests it actually ran, with exit codes, and names the tests it did not run. Repo tooling (the scripts in `scripts/`) is tested by running it against a known-good case and a deliberately bad case: a check that has never been seen to fail is not a check.

## Pull requests

- One open pull request in this repository at a time. A lane that has a second subject takes it in a second branch later, after the first is settled.
- The body follows [.github/pull_request_template.md](.github/pull_request_template.md): the order it answers, the change, the gate lines with exit codes, the evidence, and the attribution.
- Review is evidence-first. The reader must be able to re-derive every number in the body from a banked artifact without asking the author a question.
- Perf claims are stated as a percentage of the frozen anchor for the same model, card and configuration, with the binary digest named. A relative before-to-after delta is not a result.
- The board manifest is the scoreboard: `evidence/BOARD-MANIFEST.json` on the record branch, checked by `scripts/board_manifest_check.py`. A pull request that changes what the board reports has to keep that check green, and a row is corrected by measuring again rather than by editing the row.
- CI on this repository runs on the pull request; the checks reported in the body are re-read from GitHub at review time, not taken from the summary.

### Pull request evidence (mandatory)

Every PR that changes the gate, the engine, or the battery carries an evidence index in its body, one entry per gate run, with a device line per table. The reader must not have to trust a bare number.

1. **Per-gate full outcome.** Each run: PASS/FAIL, the per-face gate counts (gate1 pin identity, gate2 speed, gate3 sanity), and the run report reference.
2. **Reference table with provenance.** Speed numbers are reported as a percentage of the banked reference, never as a pre-to-post relative delta. The reference line carries the build and device identity (box SHA, lib md5, wheel tag, device, reference build, quantization, prompt_sha) so every number traces to a byte-identical run.
3. **Artifact links.** The full run reports (report.md, per-face slices, per-model run manifests) are webdropped and linked in the body; raw report text is not pasted into the body.
4. **Determinism.** Kernel-class changes (anything that changes the token stream) close with a full-stream re-run byte-identical to the banked pins (all GATE1 [pin: match]) before the PR is terminal.
5. **Negatives named.** Per-face regressions are reported in the body with the same-box control that rules out clock drift, not hidden.

### Squash-commit provenance (mandatory)

This repository merges with a squash, so the branch commits and their messages do not survive the merge. Every squash-commit message body therefore carries the three facts that let a later reader tie the merged tree to a measured result, on named lines:

```text
board-manifest: <manifest sha256 or the short hash the board stamped>
binary: <wheel or libmlx digest the board rows name>
pull-request: <https://github.com/.../pull/<n>>
```

If the change carries no measurement, the binary line still names the build that was checked and the board-manifest line says `none`. A merged commit whose body lacks these lines has to be re-stamped, because the provenance of a squash merge lives in the commit itself and in no other place.

## Code of conduct

The upstream project's conduct rules apply: [ml-explore Code of Conduct](https://github.com/ml-explore/.github/blob/main/CODE_OF_CONDUCT.md). In practice here that means the numbers are argued with and the person is not.

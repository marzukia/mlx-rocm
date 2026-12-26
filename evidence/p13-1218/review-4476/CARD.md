# Adversarial review card - pull request #22 (run 4476)

Reviewed: https://github.com/marzukia/mlx-rocm/pull/22
Head: `e239a710aa06a360c32c018896dc074a95eea5d2` on branch `cleanup/alpha-1226`
Base: `main` at `5708a0027ab31b2afe987d608d0153f8447451f5`
Shape: 9 files, +588/-105 (4 engine files touched in comment text only, 3 policy files rewritten, 2 scripts added)
Reviewer: a fresh zero-context session at the pushed head, dispatched separately from the writing lane; every number below was re-run here, nothing was taken from the pull-request body.
Scope held: read-only apart from this card; no GPU, no measurement, no engine build beyond the dry path, no board row, anchor pin or answer-key change.

## VERDICT: FAIL with findings (all six are mechanical; the merge-critical machinery passes)

The five things this branch is for all re-derive at the pushed head: the dead build call is dead at `main` and alive at the head, the restored instrument is byte-identical, the engine diff is comment text only (code byte-identical after comment stripping, proven with an independent instrument), both new board gates fire on planted bad cases and on the historical defect they were written for, and the CI format contract is clean on the changed files. What fails the brief is the policy text (check 5: one in-force rule is not stated, three sentences are not accurate about the repo they describe) and hygiene (check 7: the branch is absent from the lane mirror). Smallest total rework: four document lines, one `.gitignore` entry, one `git push`.

The fact that decides the merge, stated before the findings: merging this pull request turns the board gate RED. `python3 scripts/board_manifest_check.py evidence/p13-1218/BOARD-MANIFEST.json` exits 3 with exactly three named faults (the three MTP rows whose prompt leg carries the older build) on the current 10/10 manifest, because the manifest declares no current wheel. No board row was edited to dodge that, and the declaration is the operator's edit. The board gate is not wired into CI, so nothing will turn red on GitHub when this merges.

## 1. One-PR rule - PASS (count = 1)

| command | result |
| --- | --- |
| `curl -s https://api.github.com/repos/marzukia/mlx-rocm/pulls?state=open&per_page=100` counted through a one-line parser | `OPEN_COUNT 1` - `22 cleanup/alpha-1226 e239a710a main 2026-12-26T01:37:08Z`, exit 0 |
| `gh pr list --repo marzukia/mlx-rocm --state open --json number,headRefName` | `[{"headRefName":"cleanup/alpha-1226","number":22}]`, exit 0 |

Exactly one open pull request in the repository: #22 itself.

## 2. Clean-checkout build - PASS (defect reproduced at main, cleared at the head)

Extractions: `git archive origin/pr-22 | tar -x -C /tmp/rev4476/arch_tip` exit 0 and the same for `origin/main`, so both sides were read from a git archive of the exact commits, not from a lane worktree.

| command | exit |
| --- | --- |
| `bash -n <arch_main>/scripts/build.sh` | 0 |
| `bash -n <arch_tip>/scripts/build.sh` | 0 |
| `test -f <arch_main>/scripts/p7_overlay.py` | 1 (the missing helper) |
| `test -f <arch_tip>/scripts/p7_overlay.py` | 0 (restored) |
| `test -f <arch_main>/scripts/board_manifest_check.py` | 1 |
| `test -f <arch_tip>/scripts/board_manifest_check.py` | 0 |
| dry no-work path in `<arch_main>` (Appendix A harness) | 2 - `/usr/bin/python3: can't open file '<arch_main>/scripts/p7_overlay.py': [Errno 2] No such file or directory`, the build stops at `scripts/build.sh:40` |
| dry no-work path in `<arch_tip>`, run 1 | 0 - `P7-OVERLAY-IMPORT-OS added`, `GENMD5-BEFORE 1e946dbc5e925a412ef39beedf2b9a44`, `GENMD5-AFTER 3d2cc361ca0f3e3014ca3f1838395ee7`, `P7-OVERLAY-SYNTAX-OK`, `P7-OVERLAY-PATCHED`, `P7-OVERLAY-DONE` |
| dry no-work path in `<arch_tip>`, run 2 | 0 - `P7-OVERLAY-ALREADY-PATCHED` (the marker guard is idempotent) |

The resolved command lines the dry path emitted, in order (`uv` stubbed, the venv python stubbed only for the engine smoke heredoc, `scripts/p7_overlay.py` run by the real interpreter):

```text
uv venv --python 3.14 --clear /tmp/rev4476/dry/venv
uv pip install --python /tmp/rev4476/dry/venv/bin/python --quiet setuptools>=80 cmake>=3.25 typing_extensions huggingface_hub
uv pip install --python /tmp/rev4476/dry/venv/bin/python --quiet mlx-lm==0.32.2
uv pip install --python /tmp/rev4476/dry/venv/bin/python --no-build-isolation --quiet /tmp/rev4476/arch_tip2
python /tmp/rev4476/arch_tip2/scripts/p7_overlay.py /tmp/rev4476/dry/venv/bin/python
python - <<PYEOF   (the engine smoke heredoc; the stub answers DRY: engine smoke import skipped and exits 0 - no wheel built, no GPU)
```

Byte-identity of the restored instrument (the branch the order named, `candidate/r432-p7-overlay`, contains `9ac9530b` - confirmed with `git branch -a --contains`):

| command | result |
| --- | --- |
| `git show 9ac9530b:scripts/p7_overlay.py \| md5sum` | `745e050b2a07dff029fee5ff31c57ece` |
| `git show origin/pr-22:scripts/p7_overlay.py \| md5sum` | `745e050b2a07dff029fee5ff31c57ece` |
| `git ls-tree` mode and blob, both sides | `100644 blob ba4016c49cd941997fadf80045cf0cdb03e3a259` |
| `git show 9ac9530b:scripts/p7_overlay.py \| cmp - <arch_tip>/scripts/p7_overlay.py` | 0 (byte-identical against the archive extraction too) |

No engine file changed as a side effect: `diff -rq <pristine>/mlx <after-two-dry-runs>/mlx` exit 0, and the only difference in the whole tree after two dry runs is one extra untracked `.build-flags.txt` at the checkout root (`diff -r --brief` exit 1, one line). That file is finding 2.

## 3. Engine scrub substance - PASS

Diff line census (`git diff origin/main...origin/pr-22 -- <file>`, changed-line pairs / added lines that are not comment text):

| file | changed pairs | non-comment added lines |
| --- | --- | --- |
| `mlx/backend/rocm/allocator.cpp` | 3 | 0 |
| `mlx/backend/rocm/event.hip` | 1 | 0 |
| `mlx/backend/rocm/flash_attention_wmma.hip` | 1 | 0 |
| `mlx/backend/rocm/quantized/qmm.hip` | 5 | 0 |

Every changed line in the whole `mlx/` diff starts with a comment marker: `git diff origin/main...origin/pr-22 -- mlx/ | grep '^[+-][^+-]' | grep -vE '^[+-][[:space:]]*(//|\*|/\*)'` exits 1 (no match). Ten changed pairs carry the eight named-identifier occurrences; the two extra pairs are the same comment text re-wrapped once the shorter wording freed the line, which is consistent with the body's count of eight.

Substance proof, my own instrument (Appendix B, not the author's): comments stripped with string and character literals tracked, then the remaining code compared byte for byte between the two revisions.

```text
CODE-IDENTICAL mlx/backend/rocm/allocator.cpp
CODE-IDENTICAL mlx/backend/rocm/event.hip
CODE-IDENTICAL mlx/backend/rocm/flash_attention_wmma.hip
CODE-IDENTICAL mlx/backend/rocm/quantized/qmm.hip
instrument exit=0 - the compilable text of all four files is byte-identical across the two revisions.
```

So no condition, literal, constant, signature or template instantiation changed anywhere in the four files. Nothing blocks here.

Identifier scan (the record-branch instrument, one copy on both sides, `md5 50d20399eb7f8fd7e7e36a80a3709e6f`, run in git worktrees at each tip because the instrument reads `git ls-files`):

| command | scope hit counts |
| --- | --- |
| `python3 <instrument> <worktree at 5708a002>` exit 0 | engine tree `mlx/`+`python/`: 8 hit lines / 8 occurrences (4 files). Whole tree: 341 / 606. Verdict FAIL (the residue is in the lane register and harness, not in the engine) |
| `python3 <instrument> <worktree at e239a710> --base 5708a0027ab...` exit 0 | engine tree: 0 / 0. Whole tree: 334 / 599. Added lines of the diff: 1 / 1, in `scripts/p7_overlay.py` (the byte-frozen restored instrument). Engine diff added lines: 0 / 0 |

Counts only, per the identifier rule; the pattern list stays out of this card.

Authorship and file names: one commit `e239a710` whose single parent is `5708a002` (`git merge-base --is-ancestor origin/main origin/pr-22` exit 0), `git rev-list --count` 8 on `main` and 9 on the head, so `main`'s history is untouched and nothing was re-authored or rebased. `git diff --name-status -M origin/main...origin/pr-22` contains zero `R` entries, so no file was renamed. The diff touches no `evidence/`, `harness/pins/` or `lane/` path (`git diff --name-only origin/main...origin/pr-22 -- evidence/ harness/pins/ lane/` prints nothing), so no board row, no anchor pin and no answer-key file moved.

## 4. Board-gate fixes - PASS

The manifest and the banks live on the record branch (there is no `evidence/` at `main`, so the checker in this pull request can only be exercised from a record tree). The record branch moved under the review while it ran (`f04e10f4` then `f23a717c` then `2cca7f0f`); the manifest digest did not move at any of those heads: `md5 63cf6258f4a37b2dece416e4c9415d9e`.

| case | command | exit and named faults |
| --- | --- | --- |
| (a) the current 10/10 board manifest, record head `2cca7f0f` | `python3 <head checker> evidence/p13-1218/BOARD-MANIFEST.json` from the record tree root | 3 - three `BOARD FAULT` lines, one per MTP row (`k=1`, `k=2`, `k=3`), each naming the off-board prompt wheel and the reason ("the row names it, but the manifest declares no current wheel, so the comparison is derived from the rows"). `BANK INTEGRITY \| banks=309 entries=9035 digested-but-untracked=0 unparsed-rows=0` |
| (a control) the same manifest with the record tree's own pre-pull-request checker | same command, the 6-gate copy | 0 - `PASS (10/10 rows ...)`. That is exactly the hole gate 7 closes: the old checker never looked at wheel currency |
| (b) planted bad, gate 7: one row's generation binary set to a digest its own `wheel` field does not name, board declaring a current wheel | `python3 <head checker> <planted manifest>` | 3 - one `BOARD FAULT`: `phi4-mini: generation_wheel wheel deadbeefcafe1234 is not the board's current wheel 7561f76800808802 (the row does not name that wheel)` |
| (b control) board declares `current_wheel`, rows untouched | same | 0 - `PASS`, the ten off-board legs become `note:` lines instead of faults |
| (c) planted bad, gate 8: one digest line appended to a tracked bank `MD5SUMS` naming a file that is not in `git ls-files` | same | 3 - one `BANK FAULT`: `... planted-not-a-tracked-file.log is digested but is not in git ls-files (an ignore rule swallowed it - git add -f it or drop the digest)`, `entries=9011 digested-but-untracked=1` |
| (c historical) the tree where the defect really happened, `65f95d64` | same, from that tree | 3 - exactly three `BANK FAULT` lines, the three `r454-g5/build/` artifacts, `banks=303 entries=8871 digested-but-untracked=3` - the body's numbers re-derive exactly |
| (d) the head's own tree, where `evidence/` does not exist | `python3 scripts/board_manifest_check.py <the record manifest>` from the head tree | 3 - `banks=0 entries=0` and 17 `cites a path that is not in the tree` faults. Honest but inert: the checker is only meaningful from the record tree, and its docstring says so |

Both planted faults print as named, machine-readable lines with the offending face, leg, digest and the reason. Neither gate is vacuous. The head's copy is the only carrier of gates 7 and 8: the record branch still holds the 6-gate copy (`md5 8bc2e23d09ba8cf3611064b2fe3c95c3` against the head's `a62133303b60c138fad4059c5b9b3bc2`), so after the merge the record tree should take the merged checker rather than keep two gates with the same name (observation 3).

## 5. Policy text - FAIL (two content defects, two accuracy defects)

Lane-internal identifiers, counted with the same instrument's pattern table over the file contents (counts only): `AGENTS.md` 0 hits / 0 occurrences, `CONTRIBUTING.md` 0 / 0, `.github/pull_request_template.md` 0 / 0 - at `main` and at the head. Clean.

`python3 scripts/line_wrap_check.py AGENTS.md CONTRIBUTING.md .github/pull_request_template.md` exit 0, and the checker is not vacuous (a planted hard-wrapped two-line paragraph exits 1 naming the line).

In-force rules: one open pull request at a time is stated at `AGENTS.md:19`, `CONTRIBUTING.md:40` and `pull_request_template.md:1`, and the measured open count is 1, so the sentence matches the repository. The operator merges: `AGENTS.md:11` ("A merge is the operator's act, never a worker's"), true of the current practice. The board manifest plus its checker as the authoritative scoreboard: `AGENTS.md:34-35`, `CONTRIBUTING.md:44` - the rule is stated, but the path in both places is wrong (finding 1). The frozen-data rule at `AGENTS.md:14` names the board, the frozen anchors and the pins but not the answer key (finding 4).

Process claims checked against the tree, not assumed: `CONTRIBUTING.md:9` says `scripts/build.sh` is the one build path and applies the prefill cache-release overlay - true at the head (re-derived in check 2; at `main` that sentence would have been false, which is the defect this branch fixes). `CONTRIBUTING.md:28` says the hooks pin clang-format for `.h` and `.cpp` and black plus isort for python - matches `.pre-commit-config.yaml` (clang-format `v21.1.8` with `files: \.(h|cpp)$`, black `26.1.0`, isort `7.0.0` with `--profile=black`), and it correctly frames ruff as a lane gate rather than a hook, because the config carries no ruff hook. `CONTRIBUTING.md:34` names `python/tests/run.py`, which exists. `CONTRIBUTING.md:45` says CI runs on the pull request - `build_and_test.yml` triggers on `pull_request` and nine check runs exist on this head. The evidence-index block (`CONTRIBUTING.md:49-55`) is inherited text, present at `main` (the same numbered items sit at `CONTRIBUTING.md:83-86` there), and the tooling it describes is in the tree (`scripts/pr_evidence.sh` runs `harness/run.py --gauntlet` and attaches the report to the open pull request, `scripts/line_wrap_check.py` is the delivery-path checker). No sentence claims a process this repository does not run.

Findings 1-4 sit in this check; each fix is one line of prose.

## 6. Repo format contract - PASS, with one scope warning

What CI runs, read from `.github/workflows`: the only formatting job reachable from a pull request is `check_lint` in `build_and_test.yml` (`actions/checkout@v7` then `pre-commit/action@v3.0.1`, i.e. the hooks in `.pre-commit-config.yaml` over all tracked files). Re-running that contract on the files this pull request changes:

| command | exit |
| --- | --- |
| `uvx --from black==26.1.0 black --check --diff scripts/board_manifest_check.py scripts/p7_overlay.py` | 0 - "2 files would be left unchanged" |
| `uvx --from isort==7.0.0 isort --check-only --profile=black scripts/board_manifest_check.py scripts/p7_overlay.py` | 0 |
| `uvx --from clang-format==21.1.8 clang-format --dry-run -Werror --style=file mlx/backend/rocm/allocator.cpp` | 0 (box `clang-format 20.1.8` also 0) |
| changed `.yaml` files, changed cmake files | none, so `check-yaml` and `cmake-format` had nothing to check |
| `clang-format --dry-run -Werror --style=file` on the three `.hip` files, both versions, both revisions | 1 at `main` and 1 at the head with identical violation counts (249 / 470 / 4730 warning lines) - pre-existing drift, zero new drift from this branch. The hook pattern `\.(h\|cpp)$` excludes `.hip`, so CI never sees them |
| lane gates, reported because the template asks for them: `ruff 0.17.8 check scripts/board_manifest_check.py` / `ruff format --check` / `ruff check scripts/p7_overlay.py` / `ruff format --check scripts/p7_overlay.py` / `python3 -m py_compile` both | 0 / 0 / 1 (11 findings: 8 percent-format, 2 open-without-context-manager, 1 shebang-not-executable, all inherited from the byte-frozen restore the order mandated) / 0 / 0 |

Check-run conclusions on the head as read at review time: `Check Lint` completed success; `Linux Sanitizer Tests (ASAN)` and `Linux Sanitizer Tests (UBSAN)` completed success; `Linux Fedora (x86_64)` and `Linux Fedora (aarch64)` completed success; `Test macOS`, the macOS matrix job, `Build Documentation` and the `${{ matrix.os }}` matrix job completed skipped; the combined status rollup reports pending. So CI is green at the head.

The scope warning: nothing that CI runs on a pull request compiles the ROCm backend. `build_rocm.yml` triggers on `push` to `rocm-support` and `workflow_dispatch` only, and it is the one file under `.github/` at the head that mentions `MLX_BUILD_ROCM`, HIP or a gfx target (`grep -rniE 'MLX_BUILD_ROCM|rocm|hip|gfx' .github/workflows .github/scripts .github/actions` returns nothing outside it, exit 0). The two workflows reachable from `pull_request` are `build_and_test.yml` and `update_bypass_list.yml`; within the first, the Fedora C++ job configures `-DMLX_BUILD_METAL=OFF` with no ROCm flag, the sanitizer script does the same, and the macOS and documentation matrix jobs were skipped as not applicable to this repository. A green `Check Lint` therefore does not mean the four engine files still compile - for that the load-bearing evidence is the comment-strip proof in check 3 plus the identical clang-format counts at both revisions. Given the diff is comment text only, that is enough, but the reviewer must not read CI as engine coverage.

## 7. Hygiene - FAIL (branch missing from the lane mirror)

| command | result |
| --- | --- |
| `git diff --name-only origin/main...origin/pr-22 \| grep -E '\.(patch\|diff\|log\|out\|json\|txt)$\|\.fleetwork\|tmp\|scratch'` | exit 1 - no patch, log, report or scratch file in the diff |
| `git diff --summary origin/main...origin/pr-22` | two lines only: `create mode 100755 scripts/board_manifest_check.py`, `create mode 100644 scripts/p7_overlay.py` |
| `git ls-remote origin refs/heads/cleanup/alpha-1226` | `e239a710aa06a360c32c018896dc074a95eea5d2` - present on hosted |
| `git ls-remote box refs/heads/cleanup/alpha-1226` | exit 0, empty output - absent from the lane mirror (finding 5) |

The mirror lag is lane-wide, not specific to this branch: its `main` sits at `b5251cb7`, one commit behind hosted `main` and an ancestor of it; its record branch sits at `efe2bbe1`, 88 commits behind hosted; and the two most recent lane branches (`candidate/r72-pruned-v3-pr`, `candidate/r432-p7-overlay`) are on hosted and absent there too. Nothing untracked was committed, and this review added no file to the reviewed tree - its scratch lived in three throwaway worktrees and four archives under a temporary directory, removed at exit, and the lane worktree printed nothing from `git status --short` before and after.

## Findings

1. `AGENTS.md:34` and `CONTRIBUTING.md:44` - the authoritative-scoreboard sentence names the manifest as `evidence/BOARD-MANIFEST.json`; no such path exists. The file is `evidence/p13-1218/BOARD-MANIFEST.json` (the checker's own default at `scripts/board_manifest_check.py:26` says so). Not a process claim the repo does not run, but the one path a fresh reader would `cat` is wrong. Smallest fix: write the real path in those two lines.
2. `CONTRIBUTING.md:16` - "written to `.build-flags.txt` next to the checkout" is wrong about where the build puts it: `scripts/build.sh:29` writes `$ROOT/.build-flags.txt`, inside the checkout, and `.gitignore` carries no entry for it (measured twice at the head: the dry path left exactly one new untracked `.build-flags.txt` in an otherwise pristine extraction, and touching the file then running `git check-ignore -v .build-flags.txt` exits 1 with `git status --short` printing `?? .build-flags.txt`). That collides with `AGENTS.md:22`, which requires no untracked files at lane exit for any lane that builds. Smallest fix: reword to "in the checkout root" and add `.build-flags.txt` to `.gitignore`.
3. `AGENTS.md:35` - the gate summary says the checker "requires every row to cite a source that exists" and "requires the board to declare its current binary". Neither is what the code does: `scripts/board_manifest_check.py:260-273` accepts a provenance label in place of a path, and `:82-93` derives the current wheel from the rows when nothing is declared. The in-force rule read from this sentence is stricter than the gate, so a lane that satisfies the sentence has not necessarily satisfied the checker's intent, and a reader of the merged tree will over-trust it. Smallest fix: one line matching the gate text already in the script docstring (`:11`).
4. `AGENTS.md:14` - the frozen-data sentence names the board, the frozen anchors and the pins but not the answer key, which is in force as operator-owned data (the record branch carries `answer-key-pin.json` and per-run `answer_check.py` files, and an answer-key re-pin is an operator act). The brief's list of rules that must be stated truthfully includes it. Smallest fix: add "the answer key" to that one line.
5. Branch not mirrored - `cleanup/alpha-1226` exists on hosted at `e239a710` and not on the lane mirror, which the standing hygiene rule requires for a branch under review. Smallest fix: `git push box cleanup/alpha-1226` (a plain create, no force), plus a separate mirror refresh for `main` and the record branch as housekeeping.
6. Disclosure gap (body-level, not a code defect) - the body says the change "changes no engine behaviour", which is true of `libmlx` and of the four comment lines, but the restored step in `scripts/build.sh:40` mutates an installed file that the run-provenance convention digests: the measured `mlx_lm/generate.py` md5 moves `1e946dbc5e925a412ef39beedf2b9a44` to `3d2cc361ca0f3e3014ca3f1838395ee7`, and the injected block prints one line per prefill inside the timed region even with `MLX_ROCM_PREFILL_CACHE_RELEASE` at its default `0`. Every build from the merged tree therefore carries a different generate.py digest than a build where the overlay never ran, which matters the next time a row is compared across builds. Smallest fix: one line in the body scoping the no-behaviour claim to the compiled engine and naming the generate.py md5 move.

## Observations (no action asked of this branch)

1. The whole-tree identifier count stays at 334 hit lines at the head; the instrument's own tree verdict is FAIL at both revisions. The body discloses this and the scrub-or-allowlist decision is still open, so it is not a regression - but nobody should describe the tree as clean after this merge.
2. `scripts/leak_count_detector.py` is still not in `main` and is deliberately not carried here, so the identifier scan that `AGENTS.md:42-43` and `pull_request_template.md:13` require cannot be run from a fresh clone of the merge result. Promoting it to a tree file is the separate checklist line the body names; the operator should order it, because today the scan only exists on the record branch.
3. Two copies of the board checker will exist after the merge (the record branch holds the 6-gate copy, this branch the 8-gate copy). One gate, one file: after the merge, take the merged checker into the record tree or drop the record copy.
4. The body attributes the `.hip` clang-format drift to the box running an older clang-format than the hook pins. Measured with both pinned `21.1.8` and box `20.1.8` at both revisions, the violation counts are identical, so the drift is pre-existing but not version-caused. A precision nit in prose, nothing in the tree.
5. The record branch moved three times during this review (banking from the live worker run), and gate 8 cleared every new bank at every head (307 then 308 then 309 banks, 8982 then 9010 then 9035 digested paths, 0 untracked). That is the gate behaving as designed, not drift in this branch.

## Appendix A - the dry-path harness (so a reader can re-derive check 2)

The script that was actually run is banked next to this card as `dry_path_harness.sh` (byte-identical to the copy that produced every exit code above; run it, then run `UV=$D/uv VENV=$D/venv PYTHONPATH=$SP bash scripts/build.sh; echo exit=$?` inside an archive of the revision under test, where `D=/tmp/rev4476/dry` and `SP=$D/venv/lib/python3.14/site-packages`).

```bash
D=/tmp/rev4476/dry; rm -rf "$D/uv" "$D/venv"; mkdir -p "$D/log" "$D/venv/bin"
SP="$D/venv/lib/python3.14/site-packages"; mkdir -p "$SP/mlx_lm" "$SP/mlx-0.29.0.dist-info"
printf 'Metadata-Version: 2.1\nName: mlx\nVersion: 0.29.0\n' > "$SP/mlx-0.29.0.dist-info/METADATA"
printf 'uv %s\n' "$*" >> "$D/log/cmds.txt"; exit 0            # the uv stub: records, does no work
# the venv python stub: records the resolved command line, runs the real interpreter for a
# script argument (so a missing helper fails exactly as a real venv python fails), and
# no-ops only the engine smoke heredoc (no wheel built, no GPU):
if [ "${1:-}" = "-" ]; then echo "DRY: engine smoke import skipped"; exit 0; fi
exec /usr/bin/python3 "$@"
# the fake generate.py carries the overlay anchor (the prefill loop _model_call with
# input_tokens=processed[None]) and the import block, so the restored instrument runs for real
cd <the archive of the revision under test> && \
UV=$D/uv VENV=$D/venv PYTHONPATH=$SP bash scripts/build.sh; echo "exit=$?"
```

## Appendix B - the engine comment-strip instrument (the proof behind check 3)

A standalone script banked with this card as `engine_comment_proof.py`: walks both revisions of each changed engine file character by character, tracking line comments, block comments, string and character literals, drops every comment, right-strips each line, then compares the remaining text. Exit 0 means the compilable content of all four files is byte-identical across the two revisions, which is the only form of proof that a comment-only claim survives contact with a diff of 588 added lines.

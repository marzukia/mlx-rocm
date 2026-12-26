# Adversarial review - PR #22 (cleanup/alpha-1226) - ticket 4480

PR: https://github.com/marzukia/mlx-rocm/pull/22
Head under review: `e239a710aa06a360c32c018896dc074a95eea5d2` (branch `cleanup/alpha-1226`)
Base: `main` = `5708a0027ab31b2afe987d608d0153f8447451f5`

## Control 0 - remotes resolved before anything else

`git ls-remote origin refs/heads/main refs/heads/candidate/r242-repeat-control` (exit 0)

```
816f5e4671eca3d3aa643d6907e832cc4d0c1102  refs/heads/candidate/r242-repeat-control   (record branch tip)
5708a0027ab31b2afe987d608d0153f8447451f5  refs/heads/main
```

Both match the brief. No local remote-tracking ref was used anywhere in this run; every
ref was resolved from `origin` (or from a ref I fetched into `refs/srp/*` for this run).

Method (control 1): the PR head, main and the record tip were each extracted with
`git archive <ref> | tar -x -C <dir>` (exit 0 each) into `/tmp/pr22-4480/{head,main,record}`.
No worktree copy was used for any check. The record branch tree (17,661 files, 2.3 GB)
was rebuilt as an index tree (`git read-tree` + `git checkout-index` of the manifest, the two
anchor pin tables and all 310 `MD5SUMS` banks) because gates 4 and 8 read `git ls-files`;
`git status` in that scratch tree was never treated as a lane state.

## Verdict

**FAIL** - mergeable after fixes. The three substantive legs re-derive clean (the build restore, the comment-only engine scrub, both new board gates), and nothing in the engine code changed. It fails on the documentation it ships (a path that does not exist, a gate summary the code does not implement, a build-artifact location stated wrong) and on one hygiene gate (the branch is missing from the lane mirror). No blocking-class finding: no changed condition, literal, signature or template instantiation.

## Check A - one-PR rule: PASS

`gh pr list --repo marzukia/mlx-rocm --state open --limit 100 --json number` exit 0 ->
`open_count 1`, `[22]`. The single open PR is #22 (`cleanup/alpha-1226` @ `e239a710`),
consistent with `AGENTS.md:19`.

## Check B - build path: PASS (the dead call is real at main; the restore fixes it)

- `scripts/build.sh:40` at the head reads
  `"$VENV/bin/python" "$ROOT/scripts/p7_overlay.py" "$VENV/bin/python"`.
- `build.sh` is **unchanged by this PR**: `git diff refs/srp/main:scripts/build.sh
  refs/srp/pr22:scripts/build.sh` exit 0, empty. So the PR only restores the helper.
- Helper at head: `test -f /tmp/pr22-4480/head/scripts/p7_overlay.py` exit 0;
  `md5sum` = `745e050b2a07dff029fee5ff31c57ece`; `git ls-tree` blob
  `ba4016c49cd941997fadf80045cf0cdb03e3a259`.
- Same path at `9ac9530b` on `candidate/r432-p7-overlay`: md5
  `745e050b2a07dff029fee5ff31c57ece`, same blob `ba4016c4...`;
  `git diff <head blob> <r432 blob>` exit 0 and empty -> byte-identical (blob identity is
  stronger than the md5 the brief asked for).
- At main the file is absent: `git ls-tree --name-only refs/srp/main scripts/` lists only
  `build.sh line_wrap_check.py pr_evidence.sh`; `test -f .../build-main/scripts/p7_overlay.py` exit 1.

Dry/no-work run of the build entry point, done in fresh archive copies
(`UV=<stub uv>`, `VENV=<dry venv>`, `PATH=<stub dir>:$PATH`; the stub `uv` logs the
resolved command line and does no work; the dry venv is a real `uv venv --python 3.14`
holding a fake `mlx` 0.29.0 dist-info, a stub `mlx.core`, and the pristine
`srv/fleetwork/refs/mlx-lm/mlx_lm/generate.py`, which carries the overlay's anchor):

| # | command | exit | result |
|---|---|---|---|
| 1 | `bash -n build-main/scripts/build.sh` | 0 | syntax clean |
| 2 | `bash -n build-head/scripts/build.sh` | 0 | syntax clean |
| 3 | `test -f build-main/scripts/p7_overlay.py` | 1 | the dead call at main |
| 4 | `test -f build-head/scripts/p7_overlay.py` | 0 | restored |
| 5 | `cd build-main && bash scripts/build.sh` | **2** | `can't open file '/tmp/pr22-4480/build-main/scripts/p7_overlay.py': [Errno 2] No such file or directory` |
| 6 | `cd build-head && bash scripts/build.sh` | **0** | `P7-OVERLAY-IMPORT-OS added`, `P7-OVERLAY-SYNTAX-OK`, `P7-OVERLAY-PATCHED`; smoke import prints `mlx 0.29.0 \| default device: gpu`, `kernel ok, sum: 0` |
| 7 | `cd build-head && bash scripts/build.sh` (repeat) | 0 | `P7-OVERLAY-ALREADY-PATCHED ... the md5 stands` (the marker guard holds) |

Resolved command lines from run 5-7 (verbatim from the stub log):

```
uv venv --python 3.14 --clear <venv>
uv pip install --python <venv>/bin/python --quiet setuptools>=80 cmake>=3.25 typing_extensions huggingface_hub
uv pip install --python <venv>/bin/python --quiet mlx-lm==0.32.2
uv pip install --python <venv>/bin/python --no-build-isolation --quiet <tree>
<venv>/bin/python <tree>/scripts/p7_overlay.py <venv>/bin/python
<venv>/bin/python -
```

Overlay paths exercised beyond the brief (all exit 0 unless stated): fresh patch
(`bce3d8745ba7126aa9bdf7876691d57f` -> `44f194b4270469a0a150fa8cabcdbcff`), idempotent
re-run, and the UPGRADE path (`OLD_INJECT` -> `INJECT`, `P7-OVERLAY-UPGRADED`, same
ending md5 `44f194b4270469a0a150fa8cabcdbcff`). Both start states converge on one patched
`generate.py`, which is what the wheel-provenance rule needs.
Observation: with no `mlx` metadata in the interpreter, the overlay dies with an unhandled
`importlib.metadata.PackageNotFoundError` (exit 1) instead of a printed
`P7-OVERLAY-ABORT`; pre-existing (byte-frozen file), and `build.sh:17` installs `mlx-lm`
before line 40, so it is not reachable from the build path.

## Check C - engine diff substance: PASS (comment text only, proved)

Changed lines, all four files, printed in full by
`git diff refs/srp/main...refs/srp/pr22 -- mlx/backend/rocm/{allocator.cpp,event.hip,flash_attention_wmma.hip,quantized/qmm.hip}`:
10 removed / 10 added. Classification of every changed line
(`git diff -U0` + first-non-blank token test): 20/20 are `COMMENT`,
`NON_COMMENT_CHANGES 0`. The edits replace a persona name with a lane/finding wording in
`allocator.cpp:446-448`, `event.hip:99`, `flash_attention_wmma.hip:44`,
`qmm.hip:902-904`, `qmm.hip:3863`, `qmm.hip:3990`.

Independent code-identity proof (my own instrument, `/tmp/pr22-4480/stripc.py`, a
string/raw-string aware C/C++ comment stripper, not the worker's):

```
allocator.cpp           raw 356e48309bb9 -> d8dd67c1a9e1   stripped 7e5bb9d0d70b == 7e5bb9d0d70b  IDENTICAL_CODE
event.hip               raw a22dbd478ab3 -> c76e4d822c1e   stripped b12fe3dc178d == b12fe3dc178d  IDENTICAL_CODE
flash_attention_wmma    raw eb28e957e454 -> 7ee6eadf4262   stripped b1860b37e734 == b1860b37e734  IDENTICAL_CODE
qmm.hip                 raw 19e18fbd59a8 -> ab6e26ddba23   stripped cb7204f85bc5 == cb7204f85bc5  IDENTICAL_CODE
```

Instrument validated both ways before I trusted it:
- faithfulness: every string literal in the raw source survives the strip; the 4 apparent
  misses (`event.hip:126`, `event.hip:392`, `flash_attention_wmma.hip:316`, `qmm.hip:1684`)
  each sit on a line whose first token is `//`, so they are comment text, not dropped code;
- sensitivity: a numeric-literal change, a string-literal change and an identifier change each move the stripped digest (DETECTED), a comment-word change does not (INVISIBLE_OK).

Identifier scan (one instrument on both sides: the record-branch copy,
md5 `50d20399eb7f8fd7e7e36a80a3709e6f`, run from throwaway repos built out of the archive
extractions because the instrument reads `git ls-files` / `rev-parse` / `diff`).
**Counts only, per `AGENTS.md:42`:**

| scope | main `5708a002` | head `e239a710` |
|---|---|---|
| tree | 341 hit lines / 606 occurrences | 334 / 599 |
| engine tree (`mlx/`, `python/`) | 8 / 8 | 0 / 0 |
| diff (added lines) | n/a | 1 / 1 |
| engine diff (added lines) | n/a | 0 / 0 |

Both scans exit 0; the whole-tree verdict is FAIL on both sides (pre-existing 341 at main, not caused by this branch). The single diff hit is inside the byte-frozen restored instrument - the public surface gains exactly one persona line, and the order forbade editing it.

Renames: none. `git diff --name-status -M main...head` shows only `M` and `A`;
`git diff --summary -M` prints only the two `create mode` lines.
Authorship: `git merge-base refs/srp/main refs/srp/pr22` = `5708a002` and
`git merge-base --is-ancestor` exit 0, so main's history is untouched and the branch is
one new commit. Blame at the head attributes exactly 10 lines to `e239a710` across the four
engine files (3 + 1 + 1 + 5), and every one of them is a `//` line; every code line still
blames to its pre-PR commit. No authorship rewrite.

## Check D - untouched surfaces: PASS

`git diff --name-only refs/srp/main...refs/srp/pr22` -> 9 files (three policy/markdown,
four engine comments, two scripts).
- `grep -E '^harness/pins/'` on that list: exit 1 (none). 20 pin files at main and at the
  head, and `diff <(git ls-tree -r main | grep harness/pins) <(git ls-tree -r head | ...)`
  on the mode/sha/path triples is empty -> `PINS_TREE_IDENTICAL`.
- `grep -i expected_pins`: exit 1 (no such file exists at either tip).
- `grep -E 'BOARD-MANIFEST.json$'`: exit 1; the manifest exists only on the record branch
  (0 matches in both tip trees).
- Whole-tree delta vs main is exactly two added paths (`scripts/board_manifest_check.py`,
  `scripts/p7_overlay.py`) - no deletions, no collateral edits, no board row, no anchor,
  no pin, no answer key.

## Check E - the checker fixes: PASS, and both gates close real defects

`git diff refs/srp/record:scripts/board_manifest_check.py refs/srp/pr22:...` reviewed in
full: gates 1-6 are reformat plus dead-code removal (`seen` set, the `f` shadowing the file
handle) - no changed predicate, and the exit-code mapping is equivalent
(`3 if not any(...)` -> `2 if row_set else 3`). Gates 7 and 8 are new.

All runs from a record-tip index tree; the manifest there is
`evidence/p13-1218/BOARD-MANIFEST.json`, md5 `63cf6258f4a37b2dece416e4c9415d9e` (unchanged).

| case | command | exit | result |
|---|---|---|---|
| a-1 baseline | record checker `8bc2e23d...` vs the record-tip manifest | **0** | PASS 10/10 (this is today's state) |
| a-2 | the PR checker `a62133303b60c138fad4059c5b9b3bc2` vs the same manifest | **3** | FAIL 3 faults: the three MTP rows' `prompt_wheel` `12-14 board build`; current wheel **derived** (`the manifest declares no current wheel`); `BANK INTEGRITY \| banks=310 entries=9044 digested-but-untracked=0 unparsed-rows=0` |
| b | planted row whose wheel is off-board and not named by the row (`gemma-4-e4b: prompt_wheel=aabbccdd`) | **3** | FAIL 4 faults, the new one reads `gemma-4-e4b: prompt_wheel wheel aabbccdd is not the board's current wheel 30e46526 (the row does not name that wheel)` |
| c | planted `MD5SUMS` row for a path absent from `git ls-files` | **3** | `entries=9045 digested-but-untracked=1`, `BANK FAULT: bank .../cleanup-alpha-1226/MD5SUMS: .../PLANTED-c2-never-committed.log is digested but is not in git ls-files` |
| c' | the same plant written repo-rooted instead of bank-relative | 3 | still caught, but the fault prints the path twice-prefixed |
| d | historical case for gate 8: tree `65f95d64` (`cope/4469`) | **3** | `banks=303 entries=8871 digested-but-untracked=3`, naming `evidence/p13-1218/r454-g5/build/{r454-g5-build-session.env, r454-g5-build.log, r454-g5-symbol-scan.txt}` |
| d-old | the checker that actually shipped at `65f95d64` on the same tree | **0** | PASS 10/10 - so the swallowed-artifact defect was real and escaped the shipped gate |
| e | the PR checker from the merged tip (no `evidence/` in that tree) | 3 | FAIL 17 faults, 14 of them `cites a path that is not in the tree`, `banks=0` |
| f | the PR checker from the merged tip, default manifest path | 1 | unhandled `FileNotFoundError: evidence/p13-1218/BOARD-MANIFEST.json` |
| g | PR checker + one top-level `current_wheel` declared (scratch copy only) | **0** | PASS, both legs print `(declared)`, the off-board rows become notes |

Every planted artifact was reverted: the bank restored byte-identical
(`BANK_RESTORED_BYTE_IDENTICAL`), the manifest md5 back to
`63cf6258f4a37b2dece416e4c9415d9e`, no edit landed on the record branch.

### Consequence - what merges do to board rendering (measured, not asserted)

The renderer is `scripts/gauntlet_board_chart.py` on the **record branch only**
(main has no such script: `git ls-tree refs/srp/main scripts/` =
`build.sh line_wrap_check.py pr_evidence.sh`). At lines 15-18 it runs
`scripts/board_manifest_check.py` from its own tree with no argument and, on a non-zero
return, prints `BOARD CHART REFUSED: the manifest gate did not pass (exit N)` and exits
before writing any SVG. Measured in the same tree with the same manifest:

- record checker (`8bc2e23d...`): `exit_render=0`, `svg written ... H = 1064`,
  a 16,676-byte SVG.
- the PR checker (`a62133...`): `exit_render=1`, `BOARD CHART REFUSED ... (exit 3)`,
  **no SVG written**.

So after the merge:
- **On main:** nothing changes for rendering and nothing turns red on GitHub. No workflow
  references the board gate (`grep -rn 'board_manifest_check' .github/` hits only
  `pull_request_template.md`), `main` carries no manifest, and running the shipped checker
  on main's own tree fails (case e/f). The gate is documentation-grade on main, not a
  CI gate.
- **On the record branch:** rendering keeps working **only because that branch keeps its own looser checker**. The two trees will disagree: on the same manifest, main's copy says `FAIL (3 faults)` exit 3 and the record copy says `PASS (10/10)` exit 0. The first lane that adopts main's checker (a copy, a cherry-pick, or a rebase of the record branch onto merged main) loses board rendering immediately, and the only fix is the operator's declaration of a current wheel in the manifest (case g: one top-level `current_wheel` clears all three faults and rendering returns). Board rows were not edited here, and that declaration is the operator's edit, not a worker's.

## Check F - format contract: PASS

CI on a PR: `build_and_test.yml` (`on: pull_request`) with `check_lint` running
`pre-commit/action@v3.0.1` - i.e. the hooks in `.pre-commit-config.yaml`.
`build_rocm.yml` triggers only on push to `rocm-support`, so no ROCm compile is
PR-reachable (confirmed by the check-run list below).

`pre-commit run --files <the 9 changed files>` inside the head-tree repo (the pinned revs:
mirrors-clang-format v21.1.8, black 26.1.0, isort 7.0.0), per hook:

```
check yaml......(no files to check) Skipped        (no yaml changed)
clang-format....Passed                              (covers allocator.cpp only: files: \.(h|cpp)$)
black...........Passed                              (board_manifest_check.py, p7_overlay.py)
isort...........Passed
cmake-format....(no files to check) Skipped
overall exit 0
```

The box's own `clang-format 20.1.8` is older than the pinned v21.1.8, so the pinned hook
run above is the one that counts.

Check runs on `e239a710` (`gh api .../commits/e239a710.../check-runs`, exit 0):
`Check Lint = success`; `Linux Sanitizer Tests (ASAN) = success`,
`(UBSAN) = success`; `Linux Fedora (x86_64) = success`, `(aarch64) = success`;
`${{ matrix.os }} (...)`, `macOS (...)`, `Test macOS (...)`, `Build Documentation` =
skipped. No ROCm job in the list. Green CI is not engine coverage here.

The PR body's own claimed numbers, re-run: `ruff check scripts/board_manifest_check.py`
exit 0; `ruff format --check` same file exit 0; `ruff check scripts/p7_overlay.py` exit 1
with 11 findings (reported, not fixed, because the order froze that file byte-for-byte);
`ruff format --check scripts/p7_overlay.py` exit 0; `python3 -m py_compile` on both exit 0;
`python3 scripts/line_wrap_check.py AGENTS.md CONTRIBUTING.md
.github/pull_request_template.md` exit 0. All reproduce. (Ruff is not what CI runs; black
and isort are, and they pass.)

## Check G - hygiene: 1 finding

- No `.patch` files: `git diff --name-only ... | grep -i '\.patch$'` exit 1; the same grep
  over the whole head tree (also for `*.orig`, `*.rej`, `__pycache__`,
  `.build-flags.txt`, `.DS_Store`) exit 1.
- No scratch committed: the complete tree delta against main is the two added scripts.
- Branch on GitHub: yes - `git ls-remote origin` lists
  `e239a710aa06a360c32c018896dc074a95eea5d2 refs/heads/cleanup/alpha-1226`.
- Branch on the lane mirror: **no** - `timeout 90 git ls-remote box 'refs/heads/*'` lists
  37 heads and `grep cleanup/alpha-1226` exit 1. `box` also lags lane-wide (its
  `refs/heads/main = b5251cb7736bb3e554ecbe60f8df6ca7377ef0d1`, its record branch
  `efe2bbe1e8b4bdbd8e942357655a403e72b552ab`), so this is not unique to this lane, but the
  branch under review still has to be on the mirror before a hygiene gate clears.
  Smallest fix: `git push box cleanup/alpha-1226`.
- Worktree cleanliness at exit (this run): `git status --short | wc -l` = 0 at the start and
  at the end; the card was written with `hash-object`/`read-tree`/`write-tree`/
  `commit-tree`, so no checkout and no scratch file was created inside the checkout.

## Findings

1. **Policy text names a manifest path that does not exist.** `AGENTS.md:34` and
   `CONTRIBUTING.md:44` both say `evidence/BOARD-MANIFEST.json`; `git ls-tree
   refs/srp/record evidence/BOARD-MANIFEST.json` prints nothing, while the file is
   `evidence/p13-1218/BOARD-MANIFEST.json` (blob `1370abd6ecf305c1154bcdfc2ed1e14ccef7a69c`)
   - and the script this PR ships defaults to that deeper path
   (`scripts/board_manifest_check.py:24`). Smallest fix: write the real path in both lines.
2. **`AGENTS.md:35` states a requirement the code does not enforce.** It says the gate "requires the board to declare its current binary"; case a-2 shows the checker *derives* the current wheel from the rows when nothing is declared and passes a board whose rows share one wheel - the declaration is only needed to excuse an off-board row. Smallest fix: "a row measured on another binary must name that wheel, and the board must declare its current wheel for that to read as a labelled older measurement".
3. **`CONTRIBUTING.md:16` states the build-artifact location wrongly, and the tree does
   not ignore it.** `scripts/build.sh:29` writes `$ROOT/.build-flags.txt`, inside the
   checkout root, not "next to the checkout"; `git show refs/srp/pr22:.gitignore |
   grep build-flags` exit 1 (no entry at main or at the head), so the documented build
   path leaves an untracked file in the checkout - which the same PR's `AGENTS.md:22`
   forbids ("The worktree is clean when the lane finishes: no untracked files").
   Smallest fix: say "at the root of the checkout" and add one `.build-flags.txt` line to
   `.gitignore`.
4. **The rendering consequence of gate 7 is not in the body.** The body reports the exit-3
   on the current manifest, but not that the record branch's renderer refuses to emit a
   chart whenever its checker exits non-zero (`gauntlet_board_chart.py:15-18`, measured:
   refused, exit 1, no SVG) - so the day the record branch takes main's checker, the board
   stops rendering until the operator declares `current_wheel` (case g). Smallest fix: one
   line in the body stating that, plus the one-field remedy.
5. **The answer key is not named as frozen.** The policy text names "the frozen anchors and
   the pins" (`AGENTS.md:14`, `AGENTS.md:35`, `CONTRIBUTING.md:43`) but never names the
   identity answer-key files (`harness/pins/*.id128.json`, `harness/pins/*.idfull.json`,
   20 pin files at main) as frozen and not to be edited; the pins themselves carry an
   `op_approval` field, and only `GATE-CHANGELOG.md` uses the phrase. Smallest fix: one
   bullet under "The board" or "The operator" naming the `id128`/`idfull` key files.
6. **Branch missing from the lane mirror** - finding under Check G, fix
   `git push box cleanup/alpha-1226`.
7. **Non-blocking observations** (no action asked): (a) `scripts/board_manifest_check.py`
   with no argument on a tree that has no `evidence/` ends in an unhandled
   `FileNotFoundError` (exit 1) instead of a one-line verdict; (b) gate 8 prints a
   twice-prefixed path when a bank digest line is written repo-rooted rather than
   bank-relative (all 310 real banks are bank-relative - `grep` for repo-rooted entries
   returned 0 files - so nothing misprints today); (c) the commit author address on this
   branch is on a personal domain that the PR's own `AGENTS.md:41` bans on the public
   surface; main's history already does this (3 commits there use the same domain), and the
   operator squash-merges, so it is pre-existing - the squash body just must not repeat it.

## Lines the scrub leaves behind (for the record, counts only)

Engine tree persona hits 8 -> 0; whole tree 341 -> 334; diff 1 hit inside the frozen
restored instrument; engine diff 0. Line-wrap in the checker's declared scope (documents)
improves: `AGENTS.md` 2 -> 0, `CONTRIBUTING.md` 3 -> 0, whole-tree document scan
152 -> 145; the changed engine `.hip` files are unchanged at 2 and 15 hits on both tips
(pre-existing, outside the tool's declared scope).

## Run incident (disclosed)

While preparing the dry-run venv, a `>` redirect followed the venv's `bin/python -> python3.14` symlink chain into `~/.local/bin/python3.14` and truncated the box's uv-managed CPython 3.14.3 binary to 124 bytes. Repaired the same wake with `uv python install --reinstall 3.14` (exit 0): the binary is 30,011,672 bytes again and `python3.14 -c ...` prints `3.14.3`. Nothing else on the box was touched; every other check used `/usr/bin/python3` (3.13.12). The dry-run harness now copies the interpreter into the venv instead of redirecting through the link.

## Scope kept

No merge, no anchor/pin/answer-key/board-row change (mine or the branch's), no GPU, no measurement card, no engine build beyond the dry path, no vLLM. No anchor moved.

branch: review/pr22-4480 | head: e239a710aa06a360c32c018896dc074a95eea5d2 | PR: https://github.com/marzukia/mlx-rocm/pull/22

## Addendum - the change merged while this review ran (banked after the push)

The refs moved mid-run and I re-resolved them from the host rather than trusting my own fetch:

```
git ls-remote origin refs/heads/main refs/heads/cleanup/alpha-1226 refs/heads/candidate/r242-repeat-control   exit 0
a68409628a769bb6d9ee3f14f82cfd6a63b69f55  refs/heads/main                              (was 5708a002 at control 0)
e239a710aa06a360c32c018896dc074a95eea5d2  refs/heads/cleanup/alpha-1226                (unchanged)
e7a419b4734aa4a57c3e21435410c6032a83f1b8  refs/heads/candidate/r242-repeat-control      (was 816f5e46 at control 0)
```

`gh pr view 22 --json state,mergedAt,mergeCommit` (exit 0): `state=MERGED`,
`mergedAt=2026-12-26T03:00:05Z`, `mergeCommit=a6840962...`. `gh pr list --state open` now
returns `[]`. Check A was satisfied when it was measured (exactly one open PR, #22) and is
satisfied now (zero). The merge was the operator's act; this run merged nothing.

`git diff --stat refs/srp/pr22 origin/main` exit 0 and empty: **the merged tree at main is byte-identical to the head reviewed above**, so every result in this card applies to `main` as it stands. The build-path fix is landed (`scripts/p7_overlay.py` is at main, so `build.sh:40` resolves), and so are the documentation defects (findings 1, 2, 3) and finding 5. The main-versus-record checker disagreement described under Check E is no longer hypothetical: main now carries the strict checker, the record branch still carries `8bc2e23d...`, and the record branch has moved on to `e7a419b4` without adopting main's copy.

8. **New finding after the merge: the squash commit carries no provenance body.**
   `git log -1 --format='%B' origin/main` prints only the subject line - no `board-manifest:`,
   no `binary:`, no `pull-request:` line - while the rule this very branch added says every
   squash-commit body carries those three named lines and that "a merged commit whose body
   lacks these lines has to be re-stamped" (`CONTRIBUTING.md:57-67`, lines 59, 62-64, 67).
   Smallest fix: the operator re-stamps `a6840962` with the trio the PR body already supplies
   (manifest md5 `63cf6258f4a37b2dece416e4c9415d9e` read at record head, binary: none shipped,
   PR link). Not a worker action: no amend, no force push from this lane.

Self-check on this card before banking: `python3 scripts/line_wrap_check.py` on the markdown
exit 0, and the lane bank scanner `scripts/evidence_path_scan.py` on the file exit 0, verdict
PASS, 0 occurrences. The PR body itself was also swept for a dangling-sentence defect and
came out clean (`AGENTS.md` and `CONTRIBUTING.md` each had one at main; this branch removes
both).

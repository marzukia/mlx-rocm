# Instructions for mlx-rocm

## How this repo works

This repository is a ROCm port of MLX. One human operator owns it and makes every merge decision; the coding and the measuring are done by AI worker lanes, one subject per lane, each lane on its own branch.

The text below replaces the upstream MLX agent policy this repo inherited. That policy assumed a public community project with many outside contributors; this is a single-owner lane workspace that publishes to GitHub, so the assumptions about who writes what do not hold here.

### The operator

- The operator sets the work, states the bar, and decides every merge. A merge is the operator's act, never a worker's.
- A worker acts on an explicit order. An order such as "sort these out and create a PR" authorises the branch, the push and the PR body. Without such an order a worker does not push, does not open a PR, and does not reply to reviewers on the operator's behalf.
- When an order is vague, or names code the worker cannot see, the worker says so and asks. A guess is not a plan, and a fix written for a bug nobody understands is a liability.
- The operator's data is the board, the frozen anchors and the pins. A worker that disagrees with one of them reports the disagreement with the measurement behind it; it does not edit it.

### Worker lanes

- One lane, one branch, one subject. A lane that needs a second subject takes it in a second branch, not in a second pull request.
- At most one open pull request in this repository at a time. A second open pull request is a process fault: close or merge the first before opening the next.
- A branch carries only the files its order names. A convenience edit to a neighbouring file is scope creep and gets the branch questioned.
- No git history rewriting: no force push, no amend of a pushed commit, no change of authorship on someone else's commit.
- Scratch work lives outside the repository (a temporary directory or a scratch worktree). The worktree is clean when the lane finishes: no untracked files.

### Evidence first

- A claim is a claim until the artifact that produced it is banked in the repository and the command that produced it is recorded with its exit code. An executed command is the unit of proof; "it should build" and "expected to pass" are not results.
- The evidence bank is a directory per run under `evidence/` on the record branch: the raw logs, the per-run manifest, the digests, and a `MD5SUMS` index. Every path a bank digests must be a tracked file at the pushed head. A digested file that an ignore rule swallowed is not evidence.
- The device line (card, GPU, driver) and the build identity (the wheel digest, the compiler flags) are part of every measurement, not an afterthought. Two runs on two binaries are two results.
- Speed is reported as a percentage of the frozen anchor (the reference rate for the same model, card and configuration), never as a before-to-after relative delta.
- A negative is named in the report with the control that rules out drift, not left in the log.

### The board

- The board manifest `evidence/BOARD-MANIFEST.json` on the record branch is the authoritative scoreboard. It is a machine-read file, not prose: the ten gate rows are the seven model faces plus the three multi-token-prediction legs.
- `scripts/board_manifest_check.py` is the gate that defends it. It refuses a short scoreboard, recomputes every percentage from tok/s over the anchor, checks each anchor against the frozen pin table, requires every row to cite a source that exists and to name the binary it came from, requires the board to declare its current binary, and requires every bank digest to be a tracked file.
- A red board gate is a red board gate. A defect that a check exposes is fixed in the checker or in the data; the check is not weakened to clear the board, and board rows are not edited to dodge the check.
- Anything the chart cannot recompute from the manifest did not happen.

### Identifier hygiene

- The public surface (pull request bodies and comments, commit messages, shipped source, shipped documentation) carries no fleet-internal identifiers: no host names, no private-network addresses, no personal names, no personal domains, no personal e-mail addresses, no worker persona names.
- An identifier scan reported in the public surface gives the hit COUNT only. A body that enumerates the patterns is itself a leak, even when the tree it scanned is clean.
- The pattern list lives in the scan script and in the private briefs. It does not move into public text.

## Code standards

- Keep code comments concise (usually 1-2 lines)
- Avoid redundant or excessive inline commentary
- Use ASD-STE100 Simplified Technical English, simple wordings
- Comment the reason, not the mechanic: the reader can see what the code does
- Prose in documentation is one paragraph per line; do not hard-wrap a sentence across lines

### Examples

```c++
  // Good (no comment)

  std::string module_name =
    fmt::format("{}_{:x}", name_, std::hash<std::string>{}(source_));

  // Bad (excessive comment for explicit code)

  // The module cache is keyed on this name, so it has to include the source:
  // two kernels sharing a name but not a body would otherwise both run
  // whichever was compiled first. Same fix as 3833 on the Metal side.
```

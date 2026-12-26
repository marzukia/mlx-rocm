<!-- One open pull request in this repository at a time. If this is not the only one open, stop: close or merge the first. -->

**Order.** The operator order, dispatch or issue this change answers, quoted or cited by id. A change nobody ordered is a branch item, not a pull request.

**Change.** What changed and why, and which files. One line per file group is enough. If a premise in the order turned out to be wrong in the current tree, say so here rather than working around it silently.

**Gates.** One line per gate, with the command and its exit code. A gate with no executed command did not run.

- `ruff check` on the changed python files: exit code
- `ruff format --check` on the changed python files: exit code
- targeted tests: which tests, exit code
- board manifest gate (`python3 scripts/board_manifest_check.py <manifest>`): verdict, fault count
- identifier scan on the diff and on the tree: hit COUNT only, never the pattern list
- prose wrap scan (`python3 scripts/line_wrap_check.py <files>`): verdict
- worktree clean at exit (`git status --short` prints nothing)

**Evidence.** For every number in the body: the binary digest (the wheel), the device line, the measurement window, the bank path holding the raw artifact, and the command that produced it with its exit code. Speed is a percentage of the frozen anchor, and the anchor is named. Regressions and negatives are listed here, not hidden in a log.

**Measurement scope.** What this change does NOT claim. A build, packaging or documentation change carries no speed claim; state that in one line so the reader does not have to infer it.

**Provenance.** The board manifest hash, the binary digest and this pull request link go into the squash-commit body at merge (see `CONTRIBUTING.md`).

**Attribution.** The lane that wrote it, and the fresh session that audited it after the last edit. An unreviewed branch does not reach the operator.

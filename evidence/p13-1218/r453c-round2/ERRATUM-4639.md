# ERRATUM-4639 - the candidate wheel's provenance label (R453c gate2)

DATE 2026-12-27. A provenance label correction, not a data correction. No
measured value changes. The numbers stand.

## The label as recorded

The R453c round-2 record labels the candidate wheel's tree as
`repo_head: c1a55be9` (gate2-analysis.json, every probe log,
TERMINAL-CARD.md, and my RULING-4633 four-fetch item 1). Read in isolation,
that single-commit label reads as "main plus one fix commit".

## The correction

The doer's base correction (verified by me against the commit graph and the
build log this turn): the candidate wheel carries the whole lane engine code,
not the single commit the earlier terminal recorded.

Commit graph (verified this turn, `git log` on the record checkout):

- `e19d9d65` = merge of `5708a002` (main) + `391666ca` (lane
  candidate/r242-repeat-control). BUILD-LOG.md names it the single tree
  head, parents 5708a002 + 391666ca.
- `c1a55be9` = child of `e19d9d65`, the float32 wide-admission fix
  (wide_qmv_eligible + wide_ok + the qmv_wide_kernel float launch branches).
- Wheel version string `0.32.3.dev20261227+c1a55be9` confirms the build
  tree is `c1a55be9`, which contains the whole lane engine code (via the
  merge with `391666ca`), not main alone.

So the wheel's true provenance is the lane tree (`391666ca` line) merged
with main (`5708a002`) plus the float32 wide-admission fix (`c1a55be9`).
The `repo_head: c1a55be9` label is the correct commit but an incomplete
characterisation: it does not name the lane-tree provenance the wheel
actually carries.

## What stands, what does not

- STANDS: every measured value in the gate2 bank (per-face tok/s, paired
  diffs, 3-SE, memory peaks, the score-gate digests). The wheel's identity
  is verified by md5 `258678eab6483d3b2f47af7492474aee` and sha256
  `ecf50395...`, so the numbers are valid regardless of the label.
- CORRECTED: the provenance label. The candidate wheel is built from the
  lane tree (`391666ca` line, whole lane engine code) merged with main
  (`5708a002`) plus the float32 wide-admission fix (`c1a55be9`), not from
  main plus a single fix commit.

No gate, anchor, or ruler is affected. This is a record-hygiene item
(C15 provenance), banked on the record branch.

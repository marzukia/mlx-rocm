# R184b fresh-clone proof

PROOF_COMMIT=PENDING MIRROR=<BARE_MIRROR>
The first pushed bank commit is cloned from the explicit bare-mirror URL and checked out at PROOF_COMMIT. MD5SUMS, path-scan, and line-wrap are run there; the clone must have zero untracked files.
This proof record is added after that clone. The final pushed head is checked again with the same commands after this record is pushed.

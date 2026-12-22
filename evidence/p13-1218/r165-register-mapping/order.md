# R165 order record
SOURCE: Cloudy fleet message id=13843 at 2026-12-22T08:15:19.988Z; R161b/R163 ruling published at b8d5125cd958f4654767b9482907b60369ccccc3.
R165: no card and no GPU. Read the restored register-rescale block at file:line around lines 414-424; answer whether the lane/element mapping is tile-width dependent and whether a correct 64-wide build could reproduce the reference words; quote the lines and give one discriminating prediction.
R166: immediately after R165, leave the kernel at its default width and raise the host allocation to match it; one applied line on a branch off the restore commit, then rebuild and run the paired PR session.
GATES: one result file per run, MANIFEST.md, MD5SUMS, START and DONE in every log including aborts, build phase stamped from its own lines for R166, clean wrap detector on every doc, no percentage or verdict word in terminal.md, no PR, no merge, no vLLM, decode=FROZEN.
SCOPE: R165 has no card, no build, no product change, and no speed statement; R164 remains after the ordered R165/R166 work.
